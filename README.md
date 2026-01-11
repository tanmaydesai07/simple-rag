# Simple RAG — Learning Repo (LangChain)

This repository is your guided learning workspace for building Retrieval-Augmented Generation (RAG) systems using LangChain. It contains hands-on notebooks, curated notes, and sample data for experimenting with document loading, text splitting, embeddings, and basic retrieval.

## Overview

- Learn the fundamentals of LangChain `Document` objects (`page_content` + `metadata`)
- Practice loading PDFs and text files into structured `Document`s
- Split text into chunks that work well for retrieval
- Create embeddings and store them in local vector databases
- Build and run simple RAG pipelines end-to-end

## Repository Structure

```
README.md
requirements.txt
data/
	pdf_files/
	text_files/
		Langchain.txt
		RAG.txt
notebook/
	document.ipynb          # Intro to Documents and basics
	pdf_loader.ipynb        # Load PDFs into LangChain Documents
notes/
	01-langchain-document-basics.md
	02-metadata-best-practices.md
	03-rag-overview.md
	04-document-loading.md
	05-text-splitting.md
	06-embeddings-vectors.md
```

## Prerequisites

- Python 3.9+ (3.10 recommended)
- Windows (tested), macOS/Linux should also work

## Setup

```powershell
# From the repo root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

If you use VS Code, select the `.venv` interpreter after activation.

## What to Learn (Suggested Order)

1. Read: `notes/01-langchain-document-basics.md`
2. Read: `notes/02-metadata-best-practices.md`
3. Read: `notes/03-rag-overview.md`
4. Practice: `notebook/document.ipynb`
5. Practice: `notebook/pdf_loader.ipynb`
6. Read: `notes/04-document-loading.md`, `05-text-splitting.md`, `06-embeddings-vectors.md`

## Using the Notebooks

Open the notebooks in VS Code or Jupyter and run cells step-by-step:

- [notebook/document.ipynb](notebook/document.ipynb): Create and inspect `Document` objects, understand `metadata`.
- [notebook/pdf_loader.ipynb](notebook/pdf_loader.ipynb): Load PDFs from `data/pdf_files` with `PyPDFLoader`, examine per-page `Document`s.

## Data Folder

- Place PDFs in `data/pdf_files`.
- Place text files in `data/text_files`.
- Sample files provided: `Langchain.txt`, `RAG.txt`.

## Common Tasks

- Add new documents: drop files into `data/text_files` or `data/pdf_files`.
- Update requirements: edit [requirements.txt](requirements.txt) and reinstall.
- Explore concepts: open files under `notes/` in order.

## Troubleshooting

- FAISS install issues on Windows: ensure you installed `faiss-cpu` (already in requirements). If import fails, try reinstalling with `pip install --force-reinstall faiss-cpu`.
- Encoding errors when loading text: set `TextLoader(file, encoding="utf-8")` or try `cp1252`.
- Empty results: verify chunk sizes and overlap; confirm the documents actually contain relevant content.

## Why This Repo Exists

This is a personal learning workspace designed to be understandable when you revisit it and useful for others exploring RAG. Each notebook demonstrates a practical step; each note explains the concept and best practices.

## Next Steps

- Add a simple end-to-end RAG chain combining retriever + LLM.
- Try OpenAI or local LLMs for generation.
- Persist a local Chroma DB (`chromadb`) and benchmark retrieval quality.

