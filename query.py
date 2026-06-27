import re
import sys
from functools import lru_cache
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from pypdf import PdfReader

try:
    from ollama import generate as ollama_generate
except ImportError:  # pragma: no cover - optional dependency
    ollama_generate = None

ROOT = Path(__file__).resolve().parent


def load_source_text() -> str:
    pdf_path = ROOT / "data" / "Tarun_AIML_Architect.pdf"
    if pdf_path.exists():
        reader = PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(page for page in pages if page).strip()
        if text:
            return text

    statement_path = ROOT / "statement.txt"
    if statement_path.exists():
        return statement_path.read_text(encoding="utf-8").strip()

    raise FileNotFoundError("No source document found for retrieval.")


@lru_cache(maxsize=1)
def get_retriever():
    source_text = load_source_text()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_text(source_text)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    return chunks, vectorstore


def keyword_score(question: str, chunk: str) -> int:
    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    chunk_tokens = set(re.findall(r"[a-z0-9]+", chunk.lower()))
    if not question_tokens:
        return 0
    return len(question_tokens & chunk_tokens)


def split_sentences(text: str):
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [s.strip() for s in sentences if s.strip()]


def sentence_score(question: str, sentence: str) -> int:
    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    sentence_tokens = set(re.findall(r"[a-z0-9]+", sentence.lower()))
    if not question_tokens:
        return 0
    return len(question_tokens & sentence_tokens)


def answer_question(question: str, top_k: int = 4) -> str:
    if not question.strip():
        return "Please ask a question about the document."

    chunks, vectorstore = get_retriever()
    semantic_docs = vectorstore.similarity_search(question, k=top_k)
    semantic_texts = [doc.page_content for doc in semantic_docs]

    scored_chunks = []
    for chunk in chunks:
        score = keyword_score(question, chunk)
        if chunk in semantic_texts:
            score += 2
        if score > 0:
            scored_chunks.append((score, chunk))

    if not scored_chunks:
        scored_chunks = [(0, chunk) for chunk in chunks[:top_k]]

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    selected_chunks = [chunk for _, chunk in scored_chunks[:top_k]]

    context = "\n\n".join(selected_chunks[:2])

    if ollama_generate is not None:
        try:
            response = ollama_generate(
                model="llama3.2",
                prompt=(
                    f"Answer the question using only the provided context.\n"
                    f"Question: {question}\n\nContext:\n{context}"
                ),
            )
            if isinstance(response, dict):
                response_text = response.get("response") or response.get("message", "")
            else:
                response_text = getattr(response, "response", "") or ""
            if response_text and response_text.strip():
                return response_text.strip()
        except Exception:
            pass

    sentence_candidates = []
    for chunk in selected_chunks:
        for sentence in split_sentences(chunk):
            score = sentence_score(question, sentence)
            if score > 0:
                sentence_candidates.append((score, sentence))

    if sentence_candidates:
        sentence_candidates.sort(key=lambda item: item[0], reverse=True)
        return sentence_candidates[0][1]

    if selected_chunks:
        return selected_chunks[0][:700]

    return "I could not find a relevant answer in the document."


def main() -> None:
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(answer_question(question))
        return

    print("Ask a question about the document. Type 'exit' to quit.")
    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        print(answer_question(question))


if __name__ == "__main__":
    main()
