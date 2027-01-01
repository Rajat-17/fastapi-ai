
# RAG Strategies

## 1. Overview

The strategies module defines the RAG execution strategies.

A strategy determines how document retrieval and answer generation are coordinated.

The currently implemented strategy is Standard RAG.

Future strategies may include:

- Hybrid RAG
- Graph RAG

These future strategies are not currently implemented.

## 2. Directory Structure

```text
strategies/
├── standard_rag.py
├── __init__.py
└── README.md
```

## 3. Standard RAG

### Overview

Standard RAG uses vector similarity search to retrieve relevant document chunks and passes those chunks to an LLM for answer generation.

### Execution flow

```text
User Question
    |
    v
StandardRAGStrategy
    |
    v
QueryPipeline
    |
    v
DocumentRetriever
    |
    v
FAISS Vector Search
    |
    v
RetrievalResponse
    |
    v
ResponseGenerator
    |
    v
PromptManager
    |
    v
Configured LLM
    |
    v
GeneratedResponse
    |
    v
RAGResponse
```

## 4. StandardRAGStrategy

### Constructor

The current constructor requires a document retriever and response generator.

```python
StandardRAGStrategy(
    document_retriever=document_retriever,
    response_generator=response_generator,
    top_k=5,
)
```

### Public methods

#### execute()

Executes a question-answering operation.

```python
response = standard_strategy.execute(
    question="What are the vehicle specifications?",
    top_k=5,
    include_sources=True,
)
```

Arguments:

- `question`: User question.
- `top_k`: Optional retrieval count.
- `include_sources`: Whether to include source details.

Returns a validated `RAGResponse`.

#### execute_from_request()

Executes using a validated `RAGRequest`.

```python
from src.rag.schemas import RAGRequest

request = RAGRequest(
    question="What are the vehicle specifications?",
    strategy="standard",
    top_k=5,
    include_sources=True,
)

response = standard_strategy.execute_from_request(request)
```

The current Standard RAG retriever does not support metadata filters.

Non-empty `RAGRequest.filters` values are rejected rather than silently ignored.

## 5. Initialization

### Step 1: Create and load the vector store

```python
from src.rag.retrievers.retriever_factory import RetrieverFactory

vector_store_manager = (
    RetrieverFactory.create_vector_store_manager()
)

vector_store_manager.load()
```

The FAISS index must already exist.

### Step 2: Create the document retriever

```python
document_retriever = RetrieverFactory.create_retriever(
    vector_store_manager=vector_store_manager,
    top_k=5,
)
```

### Step 3: Create the response generator

```python
from src.rag.generation.response_generator import ResponseGenerator

response_generator = ResponseGenerator()
```

The LLM is initialized lazily through `LLMFactory` when the first answer is generated.

### Step 4: Create the Standard RAG strategy

```python
from src.rag.strategies.standard_rag import StandardRAGStrategy

standard_strategy = StandardRAGStrategy(
    document_retriever=document_retriever,
    response_generator=response_generator,
    top_k=5,
)
```

## 6. Execute a Query

```python
response = standard_strategy.execute(
    question="What are the vehicle specifications?",
    include_sources=True,
)

print(response.question)
print(response.answer)
print(response.total_sources)

for source in response.sources:
    print(source.content)
    print(source.metadata)
    print(source.score)
```

### Excluding source details

```python
response = standard_strategy.execute(
    question="What are the vehicle specifications?",
    include_sources=False,
)
```

The source details are omitted, but `total_sources` continues to represent the number of retrieved sources used.

## 7. Response Structure

The strategy returns a `RAGResponse`.

Main fields:

- `question`
- `answer`
- `strategy`
- `sources`
- `total_sources`
- `model`
- `provider`
- `metadata`
- `created_at`

Each source includes:

- `document_id`
- `content`
- `metadata`
- `score`
- `rank`

## 8. Error Handling

The strategy defines:

- `RAGStrategyError`
- `RAGStrategyConfigurationError`
- `RAGStrategyExecutionError`
- `InvalidRAGQuestionError`

Query pipeline failures are wrapped in `RAGStrategyExecutionError`.

## 9. Integration with the RAG Pipeline

The strategy uses `QueryPipeline` for retrieval and generation coordination.

The unified `RAGPipeline` can also be used when the application needs both document indexing and question answering.

These are separate integration layers:

- `RAGPipeline`: Coordinates indexing and querying.
- `QueryPipeline`: Coordinates retrieval and generation.
- `StandardRAGStrategy`: Adapts query execution into the public RAG response schema.

## 10. Future Strategy Extensions

### Hybrid RAG

A future hybrid strategy may combine vector retrieval with keyword-based retrieval and reranking.

### Graph RAG

A future graph strategy may use entity relationships and graph traversal to retrieve additional context.

Neither strategy is currently implemented.

## 11. Design Principles

- Separation of concerns.
- Reusable query pipeline.
- Dependency injection.
- Structured responses.
- Explicit validation.
- Clear error handling.

## 12. Summary

Standard RAG retrieves relevant documents, generates an answer using the retrieved context, and returns a structured `RAGResponse`.

The strategy does not implement retrieval or LLM generation itself. It delegates those responsibilities to `QueryPipeline`.
