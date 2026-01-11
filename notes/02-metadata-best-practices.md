# Understanding Metadata in Documents

## What is Metadata?

Metadata is "data about data" - it's contextual information that describes and enriches your actual content. In RAG systems, metadata is crucial for:

1. **Source Tracking** - Know where information came from
2. **Filtering** - Search within specific sources or date ranges
3. **Context** - Provide additional context to the LLM
4. **Attribution** - Give credit to original sources
5. **Ranking** - Prioritize results based on metadata

## Metadata Best Practices

### Essential Metadata Fields

```python
from langchain.schema import Document

doc = Document(
    page_content="Your actual text content here",
    metadata={
        # Essential
        "source": "document_title_or_url",
        "page": 1,
        
        # Recommended
        "date_created": "2025-01-10",
        "author": "Author Name",
        
        # Optional but useful
        "category": "Technology",
        "importance": "high"
    }
)
```

### Common Metadata Patterns

#### For PDF Documents
```python
Document(
    page_content="...",
    metadata={
        "source": "user_manual.pdf",
        "page": 15,
        "section": "Installation",
        "file_size": "2.5MB"
    }
)
```

#### For Web Content
```python
Document(
    page_content="...",
    metadata={
        "source": "https://example.com/article",
        "title": "Article Title",
        "author": "Writer Name",
        "date_published": "2025-01-08",
        "domain": "example.com"
    }
)
```

#### For Database Records
```python
Document(
    page_content="...",
    metadata={
        "source": "product_database",
        "record_id": "12345",
        "table": "products",
        "last_updated": "2025-01-10",
        "status": "active"
    }
)
```

## Using Metadata in Retrieval

```python
from langchain.schema import Document

documents = [
    Document(
        page_content="Python is great for data science.",
        metadata={"source": "tech_blog", "date": "2025-01-10", "rating": 5}
    ),
    Document(
        page_content="JavaScript is perfect for web development.",
        metadata={"source": "tech_blog", "date": "2025-01-05", "rating": 4}
    ),
    Document(
        page_content="Old outdated information.",
        metadata={"source": "archive", "date": "2020-01-01", "rating": 2}
    )
]

# Filter by source
recent_docs = [doc for doc in documents if doc.metadata["source"] == "tech_blog"]

# Filter by date
recent_docs = [doc for doc in documents if doc.metadata["date"] > "2025-01-01"]

# Sort by rating
sorted_docs = sorted(documents, key=lambda x: x.metadata["rating"], reverse=True)
```

## Metadata Gotchas to Avoid

❌ **Don't:** Put too much data in metadata - keep it focused  
❌ **Don't:** Use inconsistent metadata structure across documents  
❌ **Don't:** Store the same data in both page_content and metadata  
❌ **Don't:** Use metadata that changes frequently  

✅ **Do:** Use consistent key names across all documents  
✅ **Do:** Keep metadata lightweight (simple strings/numbers)  
✅ **Do:** Document your metadata schema  
✅ **Do:** Include source information always  

## Metadata Schema Example

Create a standard schema for your RAG system:

```python
METADATA_SCHEMA = {
    "source": str,           # Where it came from
    "date": str,            # When (ISO format: YYYY-MM-DD)
    "category": str,        # Classification
    "chunk_index": int,     # If document is chunked
    "confidence": float,    # 0-1 confidence score
    "tags": list           # List of tags for filtering
}
```

## Key Takeaways

✅ Metadata provides crucial context for RAG pipelines  
✅ Always include source information  
✅ Use consistent metadata structure  
✅ Keep metadata focused and lightweight  
✅ Metadata enables powerful filtering and ranking
