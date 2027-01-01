
# Embeddings Module

## 1. Overview

The embeddings module is responsible for converting text into numerical
vector representations (embeddings).

These vectors represent the semantic meaning of text and allow the RAG
application to perform similarity-based document retrieval.

For example:

- "What is the mileage of Tata Nexon?"
- "How fuel efficient is the Nexon?"

Although these sentences use different words, their semantic meanings
are similar. An embedding model converts them into numerical vectors
that can be compared using vector similarity techniques.

The embeddings module provides a provider-independent implementation
that supports multiple embedding services.

Currently supported providers:

- Ollama
- OpenAI

The module uses LangChain's common `Embeddings` interface so that
downstream components do not depend on a specific embedding provider.

---

## 2. Directory Structure

```text
src/
└── rag/
    └── embeddings/
        ├── __init__.py
        ├── embedding_provider.py
        ├── embedding_factory.py
        └── README.md
```

### File Responsibilities

| File | Responsibility |
|---|---|
| `__init__.py` | Exposes the public embedding classes and exceptions. |
| `embedding_provider.py` | Defines the common embedding interface and provider implementations. |
| `embedding_factory.py` | Creates the configured embedding provider. |
| `README.md` | Documents the embeddings module. |

---

## 3. Architecture

The embeddings module follows a provider-independent architecture.

The application interacts with a common embedding interface rather
than directly depending on Ollama or OpenAI.

```text
                 RAG Application
                        |
                        |
                 Embedding Factory
                        |
             EMBEDDING_PROVIDER
                        |
             +----------+----------+
             |                     |
           Ollama                OpenAI
             |                     |
      OllamaEmbeddings       OpenAIEmbeddings
             |                     |
             +----------+----------+
                        |
                Embedding Vectors
                        |
                   FAISS Store
```

### Architecture Benefits

1. Provider independence:
   The ingestion and retrieval components do not need provider-specific
   implementation details.

2. Extensibility:
   Additional embedding providers can be introduced without changing
   downstream business logic.

3. Configuration-driven selection:
   The active provider is selected through environment configuration.

4. Maintainability:
   Provider initialization and embedding generation are separated
   from the RAG application workflow.

5. Consistent interface:
   Every provider exposes `embed_documents()` and `embed_query()`.

---

## 4. Embedding Provider Interface

File: `embedding_provider.py`

The `EmbeddingProvider` class extends LangChain's `Embeddings`
interface.

It establishes a common contract for all embedding providers.

### Main Methods

#### 4.1 validate_texts()

Validates input text before sending it to an embedding provider.

Parameters:

- `texts`: List of strings to validate.

Validation:

- Input must be a list.
- The list must not be empty.
- Every item must be a string.
- Empty or whitespace-only strings are rejected.

#### 4.2 validate_embedding_result()

Validates vectors returned by an embedding provider.

Parameters:

- `embeddings`: Generated embedding vectors.
- `expected_count`: Expected number of vectors.

Validation:

- Result must be a list.
- Number of vectors must match the input count.
- Every vector must be non-empty.
- Every vector must contain numeric values.

#### 4.3 get_provider_name()

Returns the configured provider name.

Example:

```python
provider.get_provider_name()
```

Possible results:

```text
ollama
openai
```

---

## 5. Ollama Embedding Provider

Class: `OllamaEmbeddingProvider`

Ollama allows embedding models to run locally.

This provider uses LangChain's `OllamaEmbeddings` integration.

### Configuration

```env
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_BASE_URL=http://localhost:11434
```

### Prerequisites

1. Install Ollama.
2. Start the Ollama service.
3. Download the embedding model.

Example:

```bash
ollama pull nomic-embed-text
```

Install the Python integration:

```bash
pip install langchain-ollama
```

### Initialization

```python
from rag.embeddings.embedding_provider import (
    OllamaEmbeddingProvider,
)

provider = OllamaEmbeddingProvider(
    model="nomic-embed-text",
    base_url="http://localhost:11434",
)
```

### Parameters

| Parameter | Description |
|---|---|
| `model` | Ollama embedding model name. |
| `base_url` | URL of the Ollama server. |

### Main Operations

Generate document embeddings:

```python
vectors = provider.embed_documents(
    [
        "Tata Nexon is a compact SUV.",
        "Tata Harrier is a mid-size SUV.",
    ]
)
```

Generate a query embedding:

```python
query_vector = provider.embed_query(
    "What is the mileage of Tata Nexon?"
)
```

The returned vectors are numerical lists that can be passed to
a vector database or similarity-search implementation.

---

## 6. OpenAI Embedding Provider

Class: `OpenAIEmbeddingProvider`

This provider uses OpenAI embedding models through LangChain's
`OpenAIEmbeddings` integration.

It supports cloud-based embedding generation.

### Configuration

```env
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=your_openai_api_key
```

Optional dimensions:

```env
EMBEDDING_DIMENSIONS=1536
```

### Prerequisites

Install the OpenAI LangChain integration:

```bash
pip install langchain-openai
```

Configure your API key using an environment variable.

Never commit real API keys to source control.

### Initialization

```python
from rag.embeddings.embedding_provider import (
    OpenAIEmbeddingProvider,
)

provider = OpenAIEmbeddingProvider(
    model="text-embedding-3-small",
)
```

### Parameters

| Parameter | Description |
|---|---|
| `model` | OpenAI embedding model name. |
| `api_key` | Optional OpenAI API key. If omitted, the integration reads `OPENAI_API_KEY`. |
| `dimensions` | Optional output vector dimensions supported by the selected model. |

### Main Operations

Generate document embeddings:

```python
vectors = provider.embed_documents(
    [
        "Tata Nexon is a compact SUV.",
        "Tata Harrier is a mid-size SUV.",
    ]
)
```

Generate a query embedding:

```python
query_vector = provider.embed_query(
    "What is the mileage of Tata Nexon?"
)
```

---

## 7. Embedding Factory

File: `embedding_factory.py`

Class: `EmbeddingFactory`

The factory is responsible for initializing the appropriate embedding
provider based on application configuration.

Other modules should use the factory instead of directly initializing
provider-specific clients.

### 7.1 create_provider()

Main public factory method.

Example:

```python
from rag.embeddings.embedding_factory import EmbeddingFactory

embedding_provider = EmbeddingFactory.create_provider()
```

The method reads `EMBEDDING_PROVIDER` and creates the corresponding
provider.

Supported values:

- `ollama`
- `openai`

### 7.2 _create_ollama_provider()

Creates an Ollama provider using the configured model and base URL.

### 7.3 _create_openai_provider()

Creates an OpenAI provider using the configured model, API key,
and optional embedding dimensions.

### 7.4 get_available_providers()

Returns the supported provider names.

Example:

```python
providers = EmbeddingFactory.get_available_providers()

print(providers)
```

Output:

```text
['ollama', 'openai']
```

---

## 8. Environment Configuration

The embedding provider is configured through environment variables.

### Ollama Configuration

```env
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_BASE_URL=http://localhost:11434
```

### OpenAI Configuration

```env
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=your_openai_api_key
EMBEDDING_DIMENSIONS=1536
```

### Configuration Reference

| Variable | Description | Default |
|---|---|---|
| `EMBEDDING_PROVIDER` | Active embedding provider. | `ollama` |
| `EMBEDDING_MODEL` | Embedding model name. | Provider-specific |
| `EMBEDDING_BASE_URL` | Ollama server URL. | `http://localhost:11434` |
| `OPENAI_API_KEY` | OpenAI authentication key. | None |
| `EMBEDDING_DIMENSIONS` | Optional OpenAI output dimensions. | Model default |

The application must load `.env` values into the process environment
before the factory reads them.

---

## 9. Exception Handling

The module defines custom exceptions to make failures easier to
identify and handle.

### Exception Hierarchy

```text
EmbeddingError
|
+-- EmbeddingProviderError
|   |
|   +-- EmbeddingDependencyError
|
+-- InvalidEmbeddingInputError
|
+-- EmbeddingGenerationError


EmbeddingFactoryError
|
+-- UnsupportedEmbeddingProviderError
|
+-- EmbeddingConfigurationError
```

### Exception Reference

| Exception | Description |
|---|---|
| `EmbeddingError` | Base exception for embedding operations. |
| `EmbeddingProviderError` | Provider initialization or configuration failure. |
| `EmbeddingDependencyError` | Required provider package is unavailable. |
| `InvalidEmbeddingInputError` | Invalid or empty text input. |
| `EmbeddingGenerationError` | Embedding generation or result validation failure. |
| `EmbeddingFactoryError` | Base exception for factory errors. |
| `UnsupportedEmbeddingProviderError` | Configured provider is not supported. |
| `EmbeddingConfigurationError` | Invalid or missing factory configuration. |

---

## 10. Logging

The module uses Python's standard logging library.

Logging helps identify:

- Which embedding provider is initialized.
- Which model is selected.
- How many document embeddings are generated.
- Provider initialization failures.
- Embedding generation failures.

Example:

```text
INFO: Ollama embedding provider initialized.
INFO: Generated embeddings for 5 documents using Ollama.
```

API keys and other sensitive credentials should never be written
to logs.

---

## 11. Integration with the RAG Pipeline

The embedding provider can be created once and reused by the
application's ingestion and retrieval components.

### Example: Create Provider

```python
from rag.embeddings.embedding_factory import EmbeddingFactory

embedding_provider = EmbeddingFactory.create_provider()
```

### Example: Generate Document Embeddings

```python
documents = [
    "Tata Nexon is a compact SUV.",
    "Tata Harrier is a mid-size SUV.",
]

document_vectors = embedding_provider.embed_documents(documents)
```

### Example: Generate Query Embedding

```python
query = "What is the mileage of Tata Nexon?"

query_vector = embedding_provider.embed_query(query)
```

### Expected Data Flow

```text
Document Loader
      |
Text Cleaner
      |
Text Splitter
      |
Document Chunks
      |
Embedding Provider
      |
Document Vectors
      |
FAISS Vector Store
```

During retrieval:

```text
User Query
    |
Embedding Provider
    |
Query Vector
    |
FAISS Similarity Search
    |
Relevant Documents
    |
LLM Generation
```

The ingestion and retrieval components use the same embedding model
and configuration to maintain vector compatibility.

---

## 12. Switching Between Providers

The architecture supports switching providers through configuration.

For example, to switch from Ollama to OpenAI:

1. Install `langchain-openai`.
2. Configure the OpenAI API key.
3. Update the embedding environment variables.
4. Rebuild the vector index using the new embedding model.

No changes should be required in the downstream ingestion or retrieval
business logic.

### Important: Rebuild the Vector Index

Different embedding models can produce vectors with different
dimensions and semantic representations.

For example:

| Model | Typical dimensions |
|---|---:|
| `nomic-embed-text` | 768 |
| `text-embedding-3-small` | 1536 by default |

FAISS indexes created using one embedding model should not be reused
as though they contain vectors from another model.

When switching models:

1. Load the original documents.
2. Generate embeddings using the new model.
3. Create a new FAISS index.
4. Validate retrieval results.
5. Replace the previous index only after successful validation.

Even when two models have the same output dimensions, their vectors
are not necessarily compatible.

---

## 13. Design Considerations

### Provider Independence

All embedding providers implement the common LangChain `Embeddings`
interface.

This prevents the rest of the application from depending on
provider-specific methods.

### Lazy Dependency Loading

Provider-specific packages are imported only when their corresponding
provider is initialized.

For example, using Ollama does not require importing the OpenAI
integration.

### Configuration Separation

Embedding provider configuration is separate from LLM configuration.

The embedding model and generation model serve different purposes
and should be configurable independently.

### Reusability

The same initialized embedding provider can be reused for document
embedding and query embedding.

Avoid creating a new provider client for every document or query.

### Future Extensibility

The architecture can be extended to support additional providers
such as:

- Hugging Face
- Azure OpenAI
- Google Gemini embeddings
- Other compatible embedding services

A new provider implementation and factory registration would be
required when adding a new provider.

---

## 14. Current Scope and Limitations

The current module provides:

- Ollama embedding support.
- OpenAI embedding support.
- Provider-independent interface.
- Configuration-based provider selection.
- Document embedding generation.
- Query embedding generation.
- Input and output validation.
- Custom exception handling.
- Logging.

The following responsibilities belong to other modules:

- Document loading and extraction: ingestion module.
- Text cleaning and chunking: ingestion module.
- Vector index creation and persistence: vector store module.
- Similarity search and filtering: retriever module.
- LLM response generation: generation module.
- RAG strategy orchestration: strategies module.

The factory currently reads environment variables directly.
Integration with centralized application settings can be added
when the complete configuration layer is connected.

---

## 15. Summary

The embeddings module provides a reusable abstraction for generating
semantic vectors from documents and user queries.

Its primary responsibilities are:

1. Define a common embedding interface.
2. Support multiple embedding providers.
3. Initialize providers through a factory.
4. Validate inputs and generated vectors.
5. Keep provider configuration separate from RAG business logic.

This design allows the application to start with local Ollama
embeddings and move to OpenAI or another supported provider without
rewriting the ingestion and retrieval workflows.
