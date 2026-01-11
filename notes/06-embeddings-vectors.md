# Embeddings and Vector Stores

## What are Embeddings?

Embeddings are numerical representations of text that capture semantic meaning. They convert text into vectors of numbers that represent the meaning of the text.

### Simple Analogy

```
Text: "The cat sat on the mat"
Embedding: [0.23, -0.15, 0.82, 0.11, -0.09, ..., 0.45]
                    (768 dimensions for most models)

Text: "The dog sat on the rug"
Embedding: [0.25, -0.14, 0.80, 0.12, -0.08, ..., 0.46]
                    (Similar to cat vector - semantically close)
```

## Why Embeddings for RAG?

- 🔍 **Semantic Search** - Find documents by meaning, not keywords
- ⚡ **Fast Retrieval** - Compare vectors quickly
- 📊 **Similarity** - Measure how similar two texts are
- 🎯 **Context** - Understand relationships between documents

## Popular Embedding Models

### 1. OpenAI Embeddings

```python
from langchain.embeddings.openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",  # Fast, cheap
    openai_api_key="your-api-key"
)

# Embed text
vector = embeddings.embed_query("What is RAG?")
print(f"Vector dimension: {len(vector)}")  # Usually 1536
```

### 2. Open Source (Local)

```python
from langchain.embeddings.huggingface import HuggingFaceEmbeddings

# Free, runs locally, no API keys needed
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"  # 384 dimensions
)

vector = embeddings.embed_query("What is RAG?")
```

### 3. Other Options

```python
# Google Generative AI
from langchain.embeddings import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001"
)

# Cohere
from langchain_community.embeddings import CohereEmbeddings

embeddings = CohereEmbeddings()

# Local: Ollama
from langchain.embeddings import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="nomic-embed-text")
```

## Vector Stores

A vector store is a database optimized for storing and searching embeddings.

### 1. FAISS (Facebook AI Similarity Search)

```python
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document

# Create documents
documents = [
    Document(
        page_content="Python is a programming language.",
        metadata={"source": "python_docs"}
    ),
    Document(
        page_content="Java is also a programming language.",
        metadata={"source": "java_docs"}
    ),
]

# Create embeddings
embeddings = OpenAIEmbeddings()

# Create vector store
vectorstore = FAISS.from_documents(documents, embeddings)

# Search
results = vectorstore.similarity_search(
    "What programming languages are there?",
    k=2  # Return top 2 results
)

for result in results:
    print(f"Content: {result.page_content}")
    print(f"Score: {result.metadata}")
```

### 2. Pinecone (Cloud)

```python
from langchain.vectorstores import Pinecone
from langchain.embeddings.openai import OpenAIEmbeddings
import pinecone

# Initialize Pinecone
pinecone.init(api_key="your-api-key", environment="us-west1-gcp")

# Create or get index
index_name = "rag-documents"

# Create vector store
vectorstore = Pinecone.from_documents(
    documents,
    embeddings,
    index_name=index_name
)

# Search
results = vectorstore.similarity_search("your query", k=3)
```

### 3. Chroma (Easy Local)

```python
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

# Local, free, simple
embeddings = HuggingFaceEmbeddings()

vectorstore = Chroma.from_documents(
    documents,
    embeddings,
    persist_directory="./chroma_db"  # Saves to disk
)

# Search
results = vectorstore.similarity_search("query", k=3)
```

### 4. Weaviate (Enterprise)

```python
from langchain.vectorstores import Weaviate
from langchain.embeddings import OpenAIEmbeddings
import weaviate

# Connect to Weaviate
client = weaviate.Client("http://localhost:8080")

vectorstore = Weaviate.from_documents(
    documents,
    embeddings,
    client=client,
    index_name="Documents"
)

results = vectorstore.similarity_search("query", k=5)
```

## Complete RAG Pipeline with Embeddings

```python
from langchain.document_loaders import TextLoader
from langchain.text_splitters import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough

# Step 1: Load and split documents
loader = TextLoader("document.txt")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(documents)

# Step 2: Create embeddings
embeddings = HuggingFaceEmbeddings()

# Step 3: Create vector store
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Step 4: Create RAG chain
llm = ChatOpenAI(model="gpt-4")

template = """Answer based on this context:
{context}

Question: {question}
Answer:"""

prompt = ChatPromptTemplate.from_template(template)

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# Step 5: Use it!
response = chain.invoke("Your question here?")
print(response.content)
```

## Retriever Options

### 1. Similarity Search

```python
# Most similar documents
results = vectorstore.similarity_search(query, k=3)
```

### 2. Similarity with Score

```python
# Get similarity scores (0-1, higher is better)
results_with_scores = vectorstore.similarity_search_with_score(query, k=3)

for doc, score in results_with_scores:
    print(f"Score: {score}")
    print(f"Content: {doc.page_content}")
```

### 3. Maximum Marginal Relevance (MMR)

```python
# Retrieve diverse results
results = vectorstore.max_marginal_relevance_search(query, k=3)
```

### 4. Custom Retriever

```python
# Get as retriever object
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

results = retriever.get_relevant_documents("query")
```

## Embedding Comparison

| Model | Dimensions | Speed | Cost | Local | Best For |
|-------|-----------|-------|------|-------|----------|
| text-embedding-3-small | 1536 | Fast | $ | No | Production |
| all-MiniLM-L6-v2 | 384 | Very Fast | Free | Yes | Local use |
| all-mpnet-base-v2 | 768 | Fast | Free | Yes | Better quality |
| text-embedding-ada-002 | 1536 | Fast | $$ | No | General use |

## Best Practices

✅ **Choose embedding model based on needs:**
   - Production: OpenAI embeddings
   - Local/Cost: HuggingFace embeddings
   - Speed: MiniLM models

✅ **Use consistent embeddings:**
   - Same model for indexing and querying
   - Don't mix different embedding models

✅ **Optimize for speed:**
   - Use smaller models for real-time apps
   - Use larger models for better quality

✅ **Monitor vector store:**
   - Track query times
   - Monitor memory usage
   - Refresh documents periodically

## Common Issues

### Issue: Slow Search
```python
# ✅ Solution: Use smaller embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

### Issue: Poor Relevance
```python
# ✅ Solution: Use larger embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)
```

### Issue: Memory Issues
```python
# ✅ Solution: Use FAISS with CPU or reduce chunk size
vectorstore = FAISS.from_documents(small_chunks, embeddings)
```

## Next Steps

1. Set up embeddings with your chosen model
2. Create a vector store with your documents
3. Test retrieval quality
4. Integrate with LLM
5. Measure and optimize

## Key Takeaways

✅ Embeddings convert text to vectors for semantic search  
✅ Vector stores enable fast retrieval  
✅ Different stores for different needs (FAISS local, Pinecone cloud)  
✅ Use consistent embeddings for indexing and querying  
✅ Test and optimize for your specific use case  
✅ Embeddings are the core of RAG retrieval
