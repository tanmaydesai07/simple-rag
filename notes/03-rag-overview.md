# RAG (Retrieval-Augmented Generation) Overview

## What is RAG?

RAG is a technique that combines:
1. **Retrieval** - Finding relevant documents/information
2. **Augmentation** - Adding that information to the prompt
3. **Generation** - Using an LLM to generate answers based on retrieved info

This allows LLMs to access external knowledge without retraining.

## Why RAG?

### Problems with Standard LLMs
- ❌ Knowledge cutoff date (can't know recent events)
- ❌ Hallucinations (making up information)
- ❌ Can't access private/internal documents
- ❌ Can't cite sources

### Solutions with RAG
- ✅ Access up-to-date information
- ✅ Reduce hallucinations with grounded knowledge
- ✅ Retrieve from private documents
- ✅ Provide citations and source tracking

## RAG Pipeline Flow

```
User Query
    ↓
Retrieve Relevant Documents (using Document objects)
    ↓
Augment Prompt with Retrieved Documents
    ↓
Send to LLM
    ↓
Generate Answer
```

## Simple RAG Example

```python
from langchain.schema import Document
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough

# Step 1: Create Documents
documents = [
    Document(
        page_content="Paris is the capital of France and known for the Eiffel Tower.",
        metadata={"source": "geography_db", "country": "France"}
    ),
    Document(
        page_content="London is the capital of England and famous for Big Ben.",
        metadata={"source": "geography_db", "country": "England"}
    ),
    Document(
        page_content="Tokyo is the capital of Japan with a population of 37 million.",
        metadata={"source": "geography_db", "country": "Japan"}
    )
]

# Step 2: Create embeddings and vector store (retriever)
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever()

# Step 3: Setup LLM
llm = ChatOpenAI(model="gpt-4")

# Step 4: Create RAG chain
template = """Answer the question based on the following context:

Context: {context}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# Step 5: Query
response = chain.invoke("What is the capital of Japan?")
print(response.content)
```

## Key Components of RAG

### 1. Document Storage
- **What:** Store your documents as `Document` objects
- **Why:** Organize and preserve metadata
- **How:** Create lists of Document objects

### 2. Embeddings
- **What:** Convert text to numerical vectors
- **Why:** Enable semantic similarity search
- **How:** Use embedding models (OpenAI, Hugging Face, etc.)

### 3. Vector Store / Retriever
- **What:** Store embeddings and retrieve similar documents
- **Why:** Find relevant information quickly
- **How:** Use FAISS, Pinecone, Weaviate, etc.

### 4. LLM
- **What:** Large Language Model
- **Why:** Generate answers based on context
- **How:** Use ChatGPT, Claude, Llama, etc.

### 5. Prompt Engineering
- **What:** Design prompts that include retrieved context
- **Why:** Guide LLM to use provided information
- **How:** Create templates with placeholders for context

## RAG vs Fine-tuning

| Aspect | RAG | Fine-tuning |
|--------|-----|-----------|
| Speed | Fast (retrieval based) | Slower (training needed) |
| Cost | Lower | Higher |
| Knowledge Updates | Easy | Requires retraining |
| Setup | Simple | Complex |
| Use Case | Q&A, Search | Domain adaptation |

## Common RAG Challenges

1. **Retrieval Quality** - Getting the right documents
2. **Context Window** - Limited tokens for context
3. **Hallucinations** - LLM still might make up info
4. **Latency** - Retrieving takes time
5. **Cost** - Embeddings and LLM calls add up

## RAG Use Cases

🔍 **Customer Support** - Search knowledge base, answer questions  
📚 **Document Analysis** - Q&A over internal documents  
📰 **News Summary** - Retrieve and summarize recent articles  
🎓 **Learning** - Search educational materials  
💼 **Research** - Find and synthesize information  
🏥 **Healthcare** - Access medical databases safely  

## Next Steps in Learning

1. Learn document loading techniques
2. Understand text chunking/splitting
3. Explore embedding strategies
4. Study vector database operations
5. Build your first RAG application

## Key Takeaways

✅ RAG combines retrieval and generation for better answers  
✅ Documents are the foundation of RAG systems  
✅ Metadata helps retrieve the right information  
✅ RAG reduces hallucinations and enables source attribution  
✅ RAG is more maintainable than fine-tuning for dynamic content
