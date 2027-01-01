
# RAG Generation Module

## 1. Overview

The generation module is responsible for producing natural-language answers using retrieved document context.

It contains three main components:

- `llm_provider.py`: Provides supported LLM integrations.
- `llm_factory.py`: Creates the configured LLM.
- `prompt_manager.py`: Builds prompts using retrieved documents.
- `response_generator.py`: Invokes the LLM and returns a structured response.

The generation module does not perform vector retrieval. Retrieval is owned by `DocumentRetriever` and coordinated by `QueryPipeline`.

## 2. Directory Structure

```text
generation/
├── llm_provider.py
├── llm_factory.py
├── prompt_manager.py
├── response_generator.py
├── __init__.py
└── README.md
```

## 3. Architecture

```text
QueryPipeline
    |
    | RetrievalResponse
    v
ResponseGenerator
    |
    +---- PromptManager
    |         |
    |         +---- Format retrieved documents
    |         +---- Build chat prompt
    |
    +---- LLMFactory
              |
              +---- OllamaLLMProvider
              |
              +---- OpenAILLMProvider
    |
    v
GeneratedResponse
```

## 4. Environment Configuration

The generation module uses the central settings object defined in:

`src/utils/setting.py`

Example `.env` configuration:

```env
LLM_PROVIDER=ollama
LLM_MODEL=llama3.2
LLM_BASE_URL=http://localhost:11434
LLM_TEMPERATURE=0.2

LLM_MAX_TOKENS=2048
LLM_TIMEOUT=120
LLM_MAX_RETRIES=2

OPENAI_API_KEY=
```

For OpenAI:

```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=your_api_key
```

Do not commit real API keys to source control.

## 5. LLM Provider

### `llm_provider.py`

Provides the base provider interface and provider implementations.

Supported providers:

- Ollama
- OpenAI

The providers expose the configured LangChain chat model.

### `llm_factory.py`

`LLMFactory` creates the configured provider and chat model.

Main methods:

- `create_provider(provider=None)`
- `create_model(provider=None)`
- `get_available_providers()`

Example:

```python
from src.rag.generation.llm_factory import LLMFactory

llm = LLMFactory.create_model()
```

The provider can also be selected explicitly:

```python
llm = LLMFactory.create_model(provider="ollama")
```

## 6. Prompt Manager

### `prompt_manager.py`

`PromptManager` is responsible for:

- Validating the question.
- Formatting retrieved LangChain documents.
- Including source metadata when configured.
- Applying the optional context character limit.
- Creating the LangChain chat prompt.

Example:

```python
from src.rag.generation.prompt_manager import PromptManager

prompt_manager = PromptManager(
    include_source_metadata=True,
    max_context_characters=12000,
)
```

Build a prompt:

```python
prompt = prompt_manager.build_prompt(
    question="What are the vehicle specifications?",
    documents=retrieved_documents,
)
```

The prompt manager does not invoke the LLM.

## 7. Response Generator

### `response_generator.py`

`ResponseGenerator` uses an existing `RetrievalResponse` to build the prompt and generate an answer.

It does not retrieve documents itself.

#### GeneratedResponse

The generated response contains:

- `question`
- `answer`
- `sources`
- `retrieval_scores`
- `total_sources`
- `metadata`

Each source contains document content, metadata, retrieval score and rank.

#### Initialization

```python
from src.rag.generation.response_generator import ResponseGenerator
from src.rag.generation.prompt_manager import PromptManager

prompt_manager = PromptManager()

response_generator = ResponseGenerator(
    prompt_manager=prompt_manager,
)
```

The LLM is initialized lazily through `LLMFactory` when generation is first requested.

An existing LangChain chat model can also be injected:

```python
from src.rag.generation.llm_factory import LLMFactory

llm = LLMFactory.create_model()

response_generator = ResponseGenerator(
    prompt_manager=prompt_manager,
    llm=llm,
)
```

#### Generate an answer

The generator requires a `RetrievalResponse`:

```python
generated_response = response_generator.generate(
    question="What are the vehicle specifications?",
    retrieval_response=retrieval_response,
)

print(generated_response.answer)
print(generated_response.sources)
```

It does not accept `top_k`. The number of retrieved documents is controlled by the retriever and query pipeline.

## 8. Integration with QueryPipeline

The recommended integration is:

```python
from src.rag.generation.response_generator import ResponseGenerator
from src.rag.retrievers.retriever_factory import RetrieverFactory
from src.rag.pipelines.query_pipeline import QueryPipeline

# Create the vector store manager.
vector_store_manager = (
    RetrieverFactory.create_vector_store_manager()
)

# Load the existing FAISS index.
vector_store_manager.load()

# Create the document retriever.
document_retriever = RetrieverFactory.create_retriever(
    vector_store_manager=vector_store_manager,
)

# Create the response generator.
response_generator = ResponseGenerator()

# Create the query pipeline.
query_pipeline = QueryPipeline(
    document_retriever=document_retriever,
    response_generator=response_generator,
)

# Execute a query.
result = query_pipeline.execute(
    question="What are the vehicle specifications?",
    top_k=5,
    include_sources=True,
)

print(result.answer)
```

The FAISS index must already exist before calling `load()`.

## 9. Error Handling

The generation module defines errors for:

- Invalid questions.
- Invalid retrieval responses.
- Prompt construction failures.
- LLM initialization and generation failures.

The query pipeline wraps generation failures in `AnswerGenerationError`.

Applications should log the underlying exception while returning an appropriate public error response.

## 10. Design Principles

### Separation of responsibilities

Retrieval, prompt construction and LLM generation are separate operations.

### Dependency injection

A prompt manager and LangChain chat model can be supplied during initialization.

### Provider independence

The LLM provider is selected through configuration.

### No duplicate retrieval

The same retrieval response is passed from `QueryPipeline` to `ResponseGenerator`.

### Context grounding

The default system prompt instructs the model to answer using the retrieved context and acknowledge insufficient information.

## 11. Current Scope and Limitations

Currently implemented:

- Ollama and OpenAI provider integrations.
- Configurable prompt construction.
- Document context formatting.
- Structured generated responses.
- Integration with the Standard RAG query pipeline.

Not currently implemented:

- Streaming response generation.
- Conversation memory.
- Automatic citation verification.
- Token-based context budgeting.
- Multi-LLM fallback orchestration.

## 12. Summary

The generation module converts retrieved document context into a natural-language answer.

`QueryPipeline` owns the retrieval-to-generation workflow, while `ResponseGenerator` owns prompt construction and LLM invocation.
