# Text Splitting and Chunking

## Why Split Documents?

Documents are often too large to process in one go:
- **Token limits** - LLMs have context windows (GPT-4: 8K-128K tokens)
- **Relevance** - Smaller chunks are more specific and retrievable
- **Efficiency** - Process manageable pieces
- **Accuracy** - Better semantic search with focused chunks

## Text Splitting Strategies

### 1. Character Split (Basic)

```python
from langchain.text_splitters import CharacterTextSplitter

# Split by character count
splitter = CharacterTextSplitter(
    separator="\n\n",           # Split on paragraph breaks
    chunk_size=1000,            # Max characters per chunk
    chunk_overlap=200,          # Overlap between chunks
    length_function=len,        # How to measure length
)

documents = splitter.split_documents(documents)
```

### 2. Recursive Character Split (Recommended)

```python
from langchain.text_splitters import RecursiveCharacterTextSplitter

# Tries multiple separators recursively
splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],  # Try these in order
    chunk_size=1000,
    chunk_overlap=200,
)

documents = splitter.split_documents(documents)

# This is BEST for most documents
```

### 3. Code-Aware Splitting

```python
from langchain.text_splitters import RecursiveCharacterTextSplitter

# For code files
code_splitter = RecursiveCharacterTextSplitter.from_language(
    language="python",
    chunk_size=1000,
    chunk_overlap=200,
)

# Works with: Python, JavaScript, TypeScript, Java, etc.
documents = code_splitter.split_documents(documents)
```

### 4. Document-based Splitting

```python
from langchain.text_splitters import CharacterTextSplitter

# Keep document boundaries
splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separator="\n",
)

# Split by document
split_docs = []
for doc in documents:
    splits = splitter.split_text(doc.page_content)
    for i, split in enumerate(splits):
        from langchain.schema import Document
        split_docs.append(Document(
            page_content=split,
            metadata={
                **doc.metadata,
                "chunk_index": i,
                "original_page": doc.metadata.get("page", 0)
            }
        ))
```

## Understanding Overlap

```
Text: "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

chunk_size=5, chunk_overlap=0:
"ABCDE" | "FGHIJ" | "KLMNO" | "PQRST" | "UVWXYZ"

chunk_size=5, chunk_overlap=2:
"ABCDE" | "CDEFG" | "EFGHI" | "GHIJK" | ...
```

**Why overlap?** - Ensures context isn't lost at chunk boundaries

## Practical Example: Complete Workflow

```python
from langchain.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document

def prepare_documents(directory_path):
    """Load and chunk documents for RAG"""
    
    # Step 1: Load documents
    loader = DirectoryLoader(
        directory_path,
        glob="**/*.txt",
        loader_cls=TextLoader
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")
    
    # Step 2: Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=1000,      # Adjust based on your use case
        chunk_overlap=200,
    )
    
    split_docs = splitter.split_documents(documents)
    print(f"Created {len(split_docs)} chunks")
    
    # Step 3: Add chunk metadata
    for i, doc in enumerate(split_docs):
        doc.metadata["chunk_id"] = i
        doc.metadata["chunk_size"] = len(doc.page_content)
    
    return split_docs

# Usage
chunks = prepare_documents("./data")
```

## Chunk Size Guidelines

| Use Case | Chunk Size | Overlap |
|----------|-----------|---------|
| Q&A | 1000-1500 | 200 |
| Semantic search | 500-1000 | 100 |
| Classification | 100-500 | 50 |
| Summarization | 2000-3000 | 500 |
| Dense documents | 500 | 100 |
| Sparse documents | 2000 | 300 |

## Advanced: Custom Splitting

```python
from langchain.text_splitters import TextSplitter
from langchain.schema import Document

class SectionBasedSplitter(TextSplitter):
    """Split documents by sections (###)"""
    
    def split_text(self, text: str):
        sections = text.split("###")
        return [s.strip() for s in sections if s.strip()]

# Usage
custom_splitter = SectionBasedSplitter()
chunks = custom_splitter.split_text(large_text)
```

## Common Issues and Solutions

### 1. Chunks Too Small
```python
# ❌ Problem: Too much overlap
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=80,  # 80% overlap!
)

# ✅ Solution: Reduce overlap
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,  # 20% overlap
)
```

### 2. Chunks Too Large
```python
# ❌ Problem: Chunks don't fit in context
splitter = RecursiveCharacterTextSplitter(
    chunk_size=5000,  # Too large
)

# ✅ Solution: Reduce chunk size
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
)
```

### 3. Losing Context at Boundaries
```python
# ✅ Solution: Always use overlap
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,  # Preserve context
)
```

## Preserving Metadata Through Splitting

```python
from langchain.text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

# When using split_documents, metadata is automatically preserved
# and updated with chunk information
split_docs = splitter.split_documents(documents)

# Check the metadata
for doc in split_docs[:1]:
    print("Preserved metadata:")
    for key, value in doc.metadata.items():
        print(f"  {key}: {value}")
```

## Performance Tips

✅ **Cache splits** - Don't re-split the same documents  
✅ **Adjust chunk size** - Test different sizes for your use case  
✅ **Use overlap wisely** - 15-25% overlap is usually good  
✅ **Process in batches** - Don't load everything at once  
✅ **Monitor chunk quality** - Review actual chunks  

## Quality Checklist

- [ ] Chunks fit within LLM context window
- [ ] No important information split across boundaries
- [ ] Chunk size appropriate for retrieval task
- [ ] Metadata preserved correctly
- [ ] No excessive duplication from overlap
- [ ] Chunks are complete/coherent

## Next Steps

1. Practice with your own documents
2. Experiment with different chunk sizes
3. Learn about embeddings
4. Build a vector store
5. Test retrieval quality

## Key Takeaways

✅ Chunking is essential for RAG systems  
✅ Recursive splitting works well for most documents  
✅ Overlap prevents context loss at boundaries  
✅ Chunk size depends on your use case  
✅ Always preserve metadata through splitting  
✅ Test and optimize for your specific needs
