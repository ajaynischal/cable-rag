# Cable RAG Demo

A RAG pipeline for cable installation engineering example of the devleopment for cablebuilder software. Upload a technical spec PDF, then ask installation questions, get your answers grounded in a document plus real time physics validation. 

## Why

Engineers onsite usually need quick insights from dense spec documents. This replaces manual spec lookups with a queryable interface that also validates whether proposed installation is safe physically.

## Stack

- OpenAI `text-embedding-3-small` - embeddings
- ChromaDB - vector store
- GPT-4o-mini - generation
- FastAPI - API layer
- pdfplumber - PDF text extraction

## How it works

1. POST `/index` with a PDF: extracts text, chunks it, then embeds each chunk and stores in ChromaDB
2. POST `/query` with a question + optional installation parameters: retrieves relevant spec chunks, runs a physics validation and returns grounded answer + Valid/HIGH_RISK/INVALID result.

## Physics Validation

Optional parameters on `/query`: `push_force` (N), `distance` (m), `duct_diameter` (mm). If provided, the API validates the installation against engineering limits and appends a verdict to the answer.

## Run it

```bash
export OPENAI_API_KEY=your_key
pip install openai chromadb fastapi uvicorn pdfplumber fpdf
uvicorn app:app --reload
```

## Endpoints

POST `/index`: multipart file upload, accepts PDF  
POST `/query`: `{ "question": "...", "push_force": 850, "distance": 200, "duct_diameter": 50 }`