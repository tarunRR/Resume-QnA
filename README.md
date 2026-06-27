# Resume-QnA

A lightweight Retrieval-Augmented Generation (RAG) project that answers questions from a resume PDF using embeddings, vector search, and an optional LLM layer.

## What this project does
- Loads a resume PDF from the data folder
- Extracts text from the PDF
- Splits the content into chunks
- Creates embeddings and builds a FAISS index
- Retrieves the most relevant context for a user question
- Uses an LLM (when available) to generate a concise natural-language answer

## Project structure
- embeddings.py: creates embeddings and builds the FAISS index
- query.py: accepts a question and returns the best answer from the indexed resume content
- data/: contains the resume PDF used for retrieval
- requirements.txt: Python dependencies for the project

## Setup
1. Create and activate a virtual environment
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the embedding step:
   ```bash
   python embeddings.py
   ```
4. Ask a question:
   ```bash
   python query.py "what is the interview format"
   ```

## Notes
- The project uses FAISS for vector search.
- It works with local embeddings and can optionally use an LLM such as Ollama for answer generation.
- If an LLM is not available, the script falls back to the most relevant retrieved sentence.
