import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END
from pypdf import PdfReader

try:
    from ollama import generate as ollama_generate
except ImportError:
    ollama_generate = None

ROOT = Path(__file__).resolve().parent


class AgentState(TypedDict):
    """State for the agent-based RAG workflow."""
    question: str
    retrieved_context: str
    answer: str
    search_performed: bool
    relevance_score: float


def load_source_text() -> str:
    """Load source text from PDF or fallback to statement.txt."""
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
    """Get the retriever with cached chunks and vectorstore."""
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
    """Calculate keyword overlap score between question and chunk."""
    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    chunk_tokens = set(re.findall(r"[a-z0-9]+", chunk.lower()))
    if not question_tokens:
        return 0
    return len(question_tokens & chunk_tokens)


def split_sentences(text: str):
    """Split text into sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [s.strip() for s in sentences if s.strip()]


def sentence_score(question: str, sentence: str) -> int:
    """Calculate keyword overlap score for a sentence."""
    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    sentence_tokens = set(re.findall(r"[a-z0-9]+", sentence.lower()))
    if not question_tokens:
        return 0
    return len(question_tokens & sentence_tokens)


def route_question(state: AgentState) -> AgentState:
    """
    Route node: Decide whether to retrieve context or answer directly.
    Always retrieves for this implementation.
    """
    state["search_performed"] = True
    return state


def retrieve_context(state: AgentState) -> AgentState:
    """Retrieve node: Search the vector store for relevant context."""
    question = state["question"]
    chunks, vectorstore = get_retriever()

    semantic_docs = vectorstore.similarity_search(question, k=4)
    semantic_texts = [doc.page_content for doc in semantic_docs]

    scored_chunks = []
    for chunk in chunks:
        score = keyword_score(question, chunk)
        if chunk in semantic_texts:
            score += 2
        if score > 0:
            scored_chunks.append((score, chunk))

    if not scored_chunks:
        scored_chunks = [(0, chunk) for chunk in chunks[:4]]

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    selected_chunks = [chunk for _, chunk in scored_chunks[:4]]

    context = "\n\n".join(selected_chunks[:2])
    max_score = max([score for score, _ in scored_chunks], default=0)
    relevance = max_score / 10.0 if max_score > 0 else 0.0

    state["retrieved_context"] = context
    state["relevance_score"] = relevance

    return state


def generate_answer(state: AgentState) -> AgentState:
    """Generate node: Use LLM to produce an answer from context."""
    question = state["question"]
    context = state["retrieved_context"]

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
                state["answer"] = response_text.strip()
                return state
        except Exception:
            pass

    return fallback_answer(state)


def fallback_answer(state: AgentState) -> AgentState:
    """Fallback node: Return best matching sentence if LLM unavailable."""
    question = state["question"]
    context = state["retrieved_context"]

    sentence_candidates = []
    for sentence in split_sentences(context):
        score = sentence_score(question, sentence)
        if score > 0:
            sentence_candidates.append((score, sentence))

    if sentence_candidates:
        sentence_candidates.sort(key=lambda item: item[0], reverse=True)
        state["answer"] = sentence_candidates[0][1]
    elif context:
        state["answer"] = context[:700]
    else:
        state["answer"] = "I could not find a relevant answer in the document."

    return state


def build_graph():
    """Build the LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("route", route_question)
    graph.add_node("retrieve", retrieve_context)
    graph.add_node("generate", generate_answer)

    graph.add_edge(START, "route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def visualize_graph():
    """Print the workflow diagram."""
    app = build_graph()
    try:
        diagram = app.get_graph().draw_mermaid_png()
        print("\n=== Workflow Diagram (Mermaid) ===")
        print(app.get_graph().draw_mermaid())
    except Exception:
        print("\n=== Workflow Structure ===")
        print("START -> route -> retrieve -> generate -> END")
    print()


def answer_question(question: str) -> str:
    """Execute the agent workflow to answer a question."""
    if not question.strip():
        return "Please ask a question about the document."

    app = build_graph()
    initial_state = {
        "question": question,
        "retrieved_context": "",
        "answer": "",
        "search_performed": False,
        "relevance_score": 0.0,
    }

    final_state = app.invoke(initial_state)
    return final_state["answer"]


def main() -> None:
    """Main entry point for interactive or CLI mode."""
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(answer_question(question))
        return

    visualize_graph()
    print("Ask a question about the document. Type 'exit' to quit.")
    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        print(answer_question(question))


if __name__ == "__main__":
    main()
