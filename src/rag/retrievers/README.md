
# RAG Retrievers Module

## 1. Overview

The retrievers module provides document retrieval and vector-store management.

Its current vector database implementation uses FAISS.

Main responsibilities:

- Create and manage the FAISS vector index.
- Persist and load the index.
- Search for relevant document chunks.
- Return retrieval results with distance scores.
- Apply optional score filtering.
- Create retrievers through a factory.

## 2. Directory Structure

```text
retrievers/
├── vector_store.py
├── document_retriever.py
├── retriever_factory.py
├── __init__.py
└── README.md
```

## 3. Architecture

```text
QueryPipeline
    |
    v
DocumentRetriever
    |
    v
VectorStoreManager
    |
    v
FAISS
    |
    v
Retrieved Documents and Scores
```

## 4. Environment Configuration

The retriever module uses the central settings object.

Example `.env`:

```env
RAG_TOP_K=5
RAG_SCORE_THRESHOLD=0.0

VECTOR_STORE_PROVIDER=faiss
VECTOR_STORE_PATH=./data/faiss
```

### RAG_TOP_K

Default number of document chunks to retrieve.

### RAG_SCORE_THRESHOLD

Optional maximum FAISS distance.

A value of `0.0` disables score filtering in the current implementation.

FAISS L2 distance is not a probability or percentage. Lower distances generally represent closer vector matches.

A positive threshold must be calibrated using actual retrieval scores from the project data.

### VECTOR_STORE_PROVIDER

Currently supported value:

```env
VECTOR_STORE_PROVIDER=faiss
```

### VECTOR_STORE_PATH

Directory used to persist the FAISS index.

```env
VECTOR_STORE_PATH=./data/faiss
```

FAISS persistence uses both an index file and a pickle file.

## 5. Vector Store Manager

### `vector_store.py`

`VectorStoreManager` manages the FAISS index.

#### Constructor

```python
from src.rag.embeddings.embedding_factory import EmbeddingFactory
from src.rag.retrievers.vector_store import VectorStoreManager

embedding_provider = EmbeddingFactory.create_provider()

vector_store_manager = VectorStoreManager(
    embedding_provider=embedding_provider,
    index_path="./data/faiss",
)
```

If `index_path` is omitted, `settings.VECTOR_STORE_PATH` is used.

#### Main methods

| Method | Responsibility |
|---|---|
| `create_from_documents(documents)` | Create a new FAISS index |
| `add_documents(documents)` | Add documents to an initialized index |
| `save()` | Persist the current index |
| `load()` | Load an existing index |
| `similarity_search(query, k)` | Retrieve documents |
| `similarity_search_with_score(query, k)` | Retrieve documents with scores |
| `get_vector_store()` | Return the initialized FAISS object |

The manager must be initialized with an index before searching.

### Important security consideration

FAISS persistence loading uses LangChain's dangerous deserialization option for the pickle file.

Only load index files from trusted sources.

## 6. Document Retriever

### `document_retriever.py`

`DocumentRetriever` provides a high-level retrieval interface.

#### RetrievalResult

Contains:

- `document`
- `score`
- `content`
- `metadata`

#### RetrievalResponse

Contains:

- `query`
- `results`
- `total_results`
- `metadata`

It also provides convenience properties:

- `documents`
- `contents`

#### Initialization

```python
from src.rag.retrievers.document_retriever import DocumentRetriever

retriever = DocumentRetriever(
    vector_store_manager=vector_store_manager,
    top_k=5,
    score_threshold=None,
)
```

#### Retrieve documents

```python
retrieval_response = retriever.retrieve(
    query="What are the vehicle specifications?",
)
```

Override the default Top-K:

```python
retrieval_response = retriever.retrieve(
    query="What are the vehicle specifications?",
    k=3,
)
```

Retrieve only documents:

```python
documents = retriever.retrieve_documents(
    query="What are the vehicle specifications?",
)
```

Retrieve results with scores:

```python
results = retriever.retrieve_with_scores(
    query="What are the vehicle specifications?",
)
```

#### Update configuration

```python
retriever.update_top_k(10)

# Disable distance filtering.
retriever.update_score_threshold(None)

# A value of zero also disables filtering.
retriever.update_score_threshold(0.0)
```

## 7. Retriever Factory

### `retriever_factory.py`

`RetrieverFactory` creates vector store managers and document retrievers.

#### Create a vector store manager

```python
from src.rag.retrievers.retriever_factory import RetrieverFactory

vector_store_manager = (
    RetrieverFactory.create_vector_store_manager()
)
```

The factory uses the configured embedding provider and vector-store path.

Creating the manager does not automatically load an existing FAISS index.

#### Load an existing index

```python
vector_store_manager.load()
```

#### Create the retriever

```python
retriever = RetrieverFactory.create_retriever(
    vector_store_manager=vector_store_manager,
    top_k=5,
)
```

The factory also supports:

```python
retriever = RetrieverFactory.create()
```

The convenience method creates a retriever and manager, but does not load an index.

## 8. Complete Usage Example

```python
from src.rag.retrievers.retriever_factory import RetrieverFactory

# Create manager.
manager = RetrieverFactory.create_vector_store_manager()

# Load persisted FAISS index.
manager.load()

# Create retriever.
retriever = RetrieverFactory.create_retriever(
    vector_store_manager=manager,
    top_k=5,
)

# Search.
result = retriever.retrieve(
    query="What are the vehicle specifications?",
)

for item in result.results:
    print(item.content)
    print(item.score)
    print(item.metadata)
```

## 9. Index Persistence

The FAISS index is stored in the configured directory.

The same compatible embedding provider and model must be used when loading an index.

Changing the embedding model or dimensions requires rebuilding the index.

## 10. Error Handling

The module defines exceptions for:

- Invalid vector-store configuration.
- Vector-store initialization.
- Uninitialized vector stores.
- Invalid documents.
- Persistence failures.
- Search failures.
- Invalid retrieval configuration.
- Invalid retrieval queries.
- Retrieval execution failures.

## 11. Current Scope and Limitations

Implemented:

- FAISS vector storage.
- Similarity search.
- Distance scores.
- Persistence and loading.
- Top-K retrieval.
- Optional distance threshold filtering.

Not currently implemented:

- Metadata filtering.
- Hybrid keyword and vector retrieval.
- Cross-encoder reranking.
- Multiple vector database backends.
- Multi-tenant index isolation.

## 12. Summary

The retrievers module provides the retrieval layer for Standard RAG.

`VectorStoreManager` manages FAISS, `DocumentRetriever` exposes retrieval operations, and `RetrieverFactory` creates the required objects.
