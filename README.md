# RAG Project

This project implements a simple Retrieval-Augmented Generation (RAG) workflow for answering questions from a PDF document.

## What it does

- Reads a PDF file from the Documents folder
- Splits the PDF content into smaller chunks
- Converts those chunks into vector embeddings
- Stores the embeddings in a Qdrant vector database
- Retrieves the most relevant chunks for a user question
- Sends those chunks to a Groq LLM to generate a response

## Project files

- upload.py: Loads the PDF, splits it into chunks, creates embeddings, and uploads them to Qdrant.
- retriver.py: Accepts a user question, retrieves similar chunks from Qdrant, and uses Groq to generate an answer.

## Requirements

Install the required Python packages:

```bash
pip install pypdf langchain-text-splitters langchain-qdrant langchain-core langchain-huggingface groq
```

## Setup

1. Make sure your PDF file exists and update the path in upload.py if needed.
2. Ensure the Qdrant connection details and Groq API key are available.
3. The current scripts use hardcoded values, so it is recommended to move them into environment variables for security.

## How to run

### 1) Upload and index the PDF

```bash
python upload.py
```

This step reads the PDF, creates document chunks, and stores them in the Qdrant collection named research_papers_v2.

### 2) Ask a question

```bash
python retriver.py
```

You will be prompted to enter a question. The script will retrieve relevant chunks and print the generated answer.

## Notes

- The project uses the embedding model sentence-transformers/all-MiniLM-L6-v2.
- The vector store is connected to a Qdrant cloud collection.
- The current code is a basic example and can be improved by adding:
  - environment variable support
  - better error handling
  - a web interface or CLI improvement
  - persistent configuration

## Example workflow

1. Run upload.py once to build the vector database.
2. Run retriver.py and ask a question about the uploaded PDF content.
3. Review the retrieved context and generated response.
