from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

from ingest import extract_text_from_pdf

embeddings = HuggingFaceEmbeddings()

string_data = extract_text_from_pdf("data/Tarun_AIML_Architect.pdf")
print(string_data)

converted_data = embeddings.embed_documents([string_data])

store = FAISS.from_texts([string_data], embeddings)

store.save_local("faiss_index")

print("the converted data to embeddings is", converted_data)
print("the store is", store)
