# Document Loading Techniques

## Introduction

Document loading is the first step in building a RAG system. You need to convert various file formats into LangChain `Document` objects with proper metadata.

## Supported Document Types

LangChain supports loading from:
- 📄 PDF files
- 📝 Text files
- 🗂️ Directories
- 🌐 Web pages
- 📊 CSV/JSON files
- 📖 Books (Markdown, etc.)
- 🔗 APIs and databases

## 1. Loading Text Files

### Simple Text File

```python
from langchain.document_loaders import TextLoader

# Load a single text file
loader = TextLoader("path/to/document.txt")
documents = loader.load()

for doc in documents:
    print(f"Content: {doc.page_content[:100]}...")
    print(f"Metadata: {doc.metadata}")
```

### Multiple Text Files

```python
from langchain.document_loaders import DirectoryLoader

# Load all .txt files from a directory
loader = DirectoryLoader(
    "path/to/directory",
    glob="**/*.txt",
    loader_cls=TextLoader
)
documents = loader.load()
print(f"Loaded {len(documents)} documents")
```

## 2. Loading PDF Files

```python
from langchain.document_loaders import PyPDFLoader

# Load PDF
loader = PyPDFLoader("path/to/document.pdf")
documents = loader.load()

# Each page becomes a separate document
for doc in documents:
    print(f"Page {doc.metadata['page']}: {doc.page_content[:100]}...")
```

## 3. Loading CSV Files

```python
from langchain.document_loaders import CSVLoader

# Load CSV file
loader = CSVLoader("path/to/data.csv")
documents = loader.load()

# Each row becomes a document
for doc in documents:
    print(doc.page_content)
    print(doc.metadata)
```

## 4. Loading Web Content

```python
from langchain.document_loaders import WebBaseLoader

# Load from URL
loader = WebBaseLoader("https://example.com/article")
documents = loader.load()

for doc in documents:
    print(f"Title: {doc.metadata.get('title')}")
    print(f"Source: {doc.metadata.get('source')}")
```

## 5. Loading from Directories (Generic)

```python
from langchain.document_loaders import DirectoryLoader

# Load all supported files from directory
loader = DirectoryLoader(
    "path/to/documents",
    glob="**/*",
)
documents = loader.load()
```

## Custom Metadata During Loading

```python
from langchain.document_loaders import TextLoader
from langchain.schema import Document

# Custom loader with additional metadata
def load_with_metadata(file_path):
    loader = TextLoader(file_path)
    docs = loader.load()
    
    for doc in docs:
        # Add custom metadata
        doc.metadata["category"] = "technical"
        doc.metadata["source_file"] = file_path
        doc.metadata["date_loaded"] = "2025-01-10"
    
    return docs

documents = load_with_metadata("document.txt")
```

## Practical Example: Build a Document Database

```python
import os
from langchain.document_loaders import DirectoryLoader, TextLoader
from langchain.schema import Document

def build_document_database(data_directory):
    """Load all documents from a directory with consistent metadata"""
    
    all_documents = []
    
    # Load text files
    text_loader = DirectoryLoader(
        data_directory,
        glob="**/*.txt",
        loader_cls=TextLoader
    )
    text_docs = text_loader.load()
    
    # Add metadata
    for doc in text_docs:
        doc.metadata["file_type"] = "text"
        doc.metadata["category"] = "documents"
    
    all_documents.extend(text_docs)
    
    # Load PDF files
    pdf_loader = DirectoryLoader(
        data_directory,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )
    pdf_docs = pdf_loader.load()
    
    for doc in pdf_docs:
        doc.metadata["file_type"] = "pdf"
        doc.metadata["category"] = "documents"
    
    all_documents.extend(pdf_docs)
    
    return all_documents

# Usage
documents = build_document_database("./data")
print(f"Total documents loaded: {len(documents)}")
```

## Important Considerations

### 1. Encoding Issues
```python
# If you get encoding errors:
loader = TextLoader("file.txt", encoding="utf-8")
# Try: latin-1, cp1252, or ignore errors
```

### 2. Large Files
```python
# For large files, load in chunks:
from langchain.document_loaders import TextLoader

# LangChain automatically handles this, but you can:
documents = loader.load()  # Already memory efficient
```

### 3. Duplicate Content
```python
# Remove duplicates by page_content
unique_docs = {}
for doc in documents:
    if doc.page_content not in unique_docs:
        unique_docs[doc.page_content] = doc

documents = list(unique_docs.values())
```

### 4. Structured Data (CSV/JSON)
```python
import json
from langchain.schema import Document

# Load JSON and convert to Documents
with open("data.json") as f:
    data = json.load(f)

documents = [
    Document(
        page_content=json.dumps(item),
        metadata={"source": "data.json", "id": idx}
    )
    for idx, item in enumerate(data)
]
```

## Best Practices

✅ **Always add source metadata** - Track where docs came from  
✅ **Preserve file structure** - Include page numbers, section info  
✅ **Handle errors gracefully** - Skip bad files, log warnings  
✅ **Clean text content** - Remove extra whitespace/formatting  
✅ **Validate before storage** - Check documents before indexing  
✅ **Cache loaded documents** - Don't reload unnecessarily  

## Workflow Summary

```
1. Choose loader for file type
2. Load documents
3. Add/enrich metadata
4. Clean and validate
5. Store for later processing
```

## Next Steps

- Learn text splitting/chunking
- Understand embeddings
- Set up vector stores
- Build retrieval systems

## Key Takeaways

✅ Different file types need different loaders  
✅ Metadata is crucial - add it during loading  
✅ LangChain abstracts away file format complexity  
✅ Always validate loaded documents  
✅ Proper loading sets up success for RAG pipeline
