# LangChain Document Basics

## What is a LangChain Document?

A `Document` object in LangChain is the fundamental unit for handling text data in RAG (Retrieval-Augmented Generation) pipelines. It's a structured way to store and manage text content along with associated metadata.

## Core Components

### 1. **page_content**
- Contains the actual text/content of the document
- This is what gets processed, indexed, and searched
- Type: `str`

### 2. **metadata**
- A dictionary containing contextual information about the document
- Helps with filtering, tracking source, and enriching search results
- Type: `dict`

## Why Use Documents?

In RAG pipelines, you need to:
1. Store text content reliably
2. Track where the content came from (source tracking)
3. Maintain relationships between content and metadata
4. Search efficiently across large datasets

The `Document` class provides all of this in a unified structure.

## Basic Usage Example

```python
from langchain.schema import Document

# Create a single document
doc = Document(
    page_content="The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
    metadata={
        "source": "wikipedia",
        "page": 1,
        "author": "John Doe",
        "date": "2025-01-10"
    }
)

print(doc.page_content)
# Output: The Eiffel Tower is a wrought-iron lattice tower in Paris, France.

print(doc.metadata)
# Output: {'source': 'wikipedia', 'page': 1, 'author': 'John Doe', 'date': '2025-01-10'}
```

## Creating Multiple Documents

```python
from langchain.schema import Document

documents = [
    Document(
        page_content="Machine learning is a subset of artificial intelligence.",
        metadata={"source": "textbook", "chapter": 1}
    ),
    Document(
        page_content="Neural networks are inspired by biological neurons.",
        metadata={"source": "textbook", "chapter": 2}
    ),
    Document(
        page_content="Deep learning uses multiple layers of neural networks.",
        metadata={"source": "textbook", "chapter": 3}
    )
]

for doc in documents:
    print(f"Content: {doc.page_content[:50]}...")
    print(f"Source: {doc.metadata['source']}\n")
```

## Common Metadata Fields

| Field | Purpose | Example |
|-------|---------|---------|
| `source` | Where the document came from | "pdf", "website", "database" |
| `page` | Page number (for PDFs/books) | 1, 42, 100 |
| `chunk_index` | Chunk number if text is split | 0, 1, 2 |
| `author` | Author of content | "John Doe" |
| `date` | When content was created/updated | "2025-01-10" |
| `file_name` | Original file name | "document.pdf" |
| `url` | Web source URL | "https://example.com" |

## Key Takeaways

✅ Documents are the bridge between raw text and RAG pipelines  
✅ `page_content` holds the actual text  
✅ `metadata` provides context and filtering capabilities  
✅ Always include relevant metadata for better retrieval  
✅ Documents can be created programmatically or loaded from various sources
