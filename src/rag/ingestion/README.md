
# RAG Document Ingestion

## 1. Overview

The `ingestion` module is responsible for preparing raw documents before they are passed to the embedding and retrieval components of the RAG (Retrieval-Augmented Generation) system.

It handles the initial document processing stages:

1. Load documents from the local file system.
2. Extract text from supported document formats.
3. Clean and normalize the extracted text.
4. Split large documents into smaller, manageable chunks.
5. Preserve source information and attach chunk-level metadata.
6. Return standardized LangChain `Document` objects for downstream processing.

The purpose of this module is to convert different document formats into clean, structured, and consistent text chunks that can be processed by the embedding model and stored in a vector database.

### Main responsibilities

- Support multiple document formats.
- Extract text from PDF, TXT, Markdown, and DOCX files.
- Normalize Unicode characters and line endings.
- Remove unwanted control characters and excessive whitespace.
- Split large documents into smaller chunks.
- Maintain source and page information.
- Add metadata required for document retrieval and citations.
- Provide structured custom exceptions.
- Log important ingestion operations.

---

## 2. Directory Structure

```text
src/
└── rag/
    └── ingestion/
        ├── __init__.py
        ├── document_loader.py
        ├── text_cleaner.py
        ├── text_splitter.py
        └── README.md
```

### File responsibilities

| File | Responsibility |
|---|---|
| `__init__.py` | Marks the directory as a Python package. |
| `document_loader.py` | Loads documents and extracts text from supported formats. |
| `text_cleaner.py` | Cleans and normalizes extracted text. |
| `text_splitter.py` | Divides documents into smaller chunks and attaches chunk metadata. |
| `README.md` | Documents the ingestion architecture and implementation. |

---

## 3. Supported Document Formats

The document loader currently supports the following formats:

| Format | Extension | Library / Approach |
|---|---|---|
| PDF | `.pdf` | LangChain PyPDFLoader |
| Text | `.txt` | Python file handling |
| Markdown | `.md` | Python file handling |
| Word | `.docx` | python-docx |

### 3.1 PDF

PDF files are processed using LangChain's `PyPDFLoader`.

The loader:

- Reads the PDF document.
- Extracts text page by page.
- Removes leading and trailing whitespace from each page.
- Skips pages that contain no readable text.
- Preserves page-level source metadata.

Each readable PDF page is returned as an individual LangChain `Document`.

### 3.2 TXT

Text files are read using Python's file handling functionality.

The loader:

- Attempts UTF-8 decoding.
- Falls back to CP1252 if UTF-8 decoding fails.
- Extracts the complete text.
- Removes leading and trailing whitespace.
- Returns one LangChain `Document`.

### 3.3 Markdown

Markdown files are processed similarly to text files.

Markdown formatting such as:

- Headings
- Lists
- Tables
- Code blocks
- Links

is preserved during loading.

The text cleaner normalizes whitespace and control characters, but does not intentionally remove Markdown syntax.

### 3.4 DOCX

Word documents are processed using the `python-docx` library.

The loader extracts:

- Paragraph text.
- Table text.
- Text contained in individual table cells.

Paragraph and table text are combined into a single document.

The current implementation does not extract images, headers, footers, or footnotes.

---

# 4. Document Ingestion Workflow

The ingestion process follows three main stages.

```text
             Local Documents
                    |
                    v
          +--------------------+
          |  Document Loader   |
          +--------------------+
                    |
                    v
          Extracted Text
                    |
                    v
          +--------------------+
          |    Text Cleaner    |
          +--------------------+
                    |
                    v
              Clean Text
                    |
                    v
          +--------------------+
          |   Text Splitter    |
          +--------------------+
                    |
                    v
             Document Chunks
                    |
                    v
          +--------------------+
          | Embedding Module   |
          +--------------------+
                    |
                    v
             Vector Database
```

## 5. Step-by-Step Ingestion Process

### Step 1: Document loading

The document loader receives a local file path.

Example:

```python
from src.rag.ingestion.document_loader import DocumentLoader

loader = DocumentLoader()

documents = loader.load_document(
    "data/tata/nexon.md"
)
```

The loader identifies the file extension and selects the appropriate loading method.

For example:

```text
nexon.pdf  -> load_pdf()
nexon.txt  -> load_text()
nexon.md   -> load_markdown()
nexon.docx -> load_docx()
```

The output is a list of LangChain `Document` objects.

Each document contains:

- `page_content`: Extracted text.
- `metadata`: Source and document information.

Example output:

```python
[
    Document(
        page_content="Tata Nexon is a compact SUV...",
        metadata={
            "source": "data/tata/nexon.md",
            "file_name": "nexon.md",
            "file_type": "markdown",
            "file_path": "D:/projects/python/fastapi-ai/data/tata/nexon.md"
        }
    )
]
```

For PDFs, each page has its own document and includes page metadata.

### Step 2: Text cleaning

After loading, the extracted text is passed to `TextCleaner`.

Example:

```python
from src.rag.ingestion.text_cleaner import TextCleaner

cleaner = TextCleaner()

cleaned_text = cleaner.clean_text(
    documents[0].page_content
)
```

The cleaner performs the following operations.

#### 2.1 Validate input

Checks that:

- The input is a string.
- The input is not empty.

Invalid input raises a custom exception.

#### 2.2 Normalize Unicode

Uses Unicode NFC normalization.

This helps ensure that equivalent Unicode characters are represented consistently.

#### 2.3 Normalize line endings

Converts different line-ending styles into the standard newline character.

```text
Windows: \r\n
Old Mac: \r
Linux:   \n

Normalized: \n
```

#### 2.4 Remove unwanted control characters

Removes unwanted control characters that may appear during document extraction.

Tabs and newline characters are preserved.

#### 2.5 Remove extra whitespace

Reduces consecutive spaces and tabs to a single space without removing paragraph boundaries.

#### 2.6 Remove excessive blank lines

Reduces three or more consecutive newline characters to two.

This preserves paragraph separation while removing unnecessary blank space.

The final cleaned text is returned as a string.

### Step 3: Text splitting

After cleaning, the text is passed to `TextSplitter`.

Example:

```python
from src.rag.ingestion.text_splitter import TextSplitter

splitter = TextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)
```

The splitter uses LangChain's `RecursiveCharacterTextSplitter`.

Its objective is to divide large documents into smaller pieces while preserving meaningful text boundaries.

#### 3.1 Chunk configuration

| Configuration | Value | Description |
|---|---:|---|
| `chunk_size` | 1000 | Maximum characters in a chunk |
| `chunk_overlap` | 200 | Shared characters between adjacent chunks |
| `length_function` | `len` | Measures chunk size in characters |
| `keep_separator` | `True` | Preserves separators in the generated text |
| `add_start_index` | `True` | Adds the starting character index when available |

The default chunk configuration is:

```python
chunk_size = 1000
chunk_overlap = 200
```

#### 3.2 Why overlap is important

Suppose a document contains the following text:

```text
Chunk 1: Characters 0-999
Chunk 2: Characters 800-1799
Chunk 3: Characters 1600-2599
```

The overlap ensures that some context from the previous chunk is available in the next chunk.

This reduces the possibility of losing important context when a sentence or related information spans a chunk boundary.

Actual chunk boundaries depend on the separators and the source text. The ranges above illustrate the intended behavior for full-sized chunks.

#### 3.3 Recursive splitting

The splitter attempts to divide text using this separator priority:

1. Paragraph boundary: `\n\n`
2. Newline: `\n`
3. Space: ` `
4. Character-level fallback: `""`

This means the splitter prefers paragraph and word boundaries instead of immediately cutting text at an arbitrary character position.

#### 3.4 Chunk metadata

Each generated chunk preserves the original document metadata and receives additional fields.

Example:

```python
Document(
    page_content="Tata Nexon is a compact SUV...",
    metadata={
        "source": "data/tata/nexon.md",
        "file_name": "nexon.md",
        "file_type": "markdown",
        "file_path": "D:/projects/python/fastapi-ai/data/tata/nexon.md",

        "document_index": 0,
        "chunk_index": 0,
        "chunk_index_in_document": 0,
        "chunk_size": 850,
        "total_chunks_in_document": 5,
        "start_index": 0
    }
)
```

Metadata fields:

| Field | Description |
|---|---|
| `source` | Original document source. |
| `file_name` | Original filename. |
| `file_type` | Source document format. |
| `file_path` | Resolved local file path. |
| `page` | Zero-based PDF page index, when applicable. |
| `page_number` | One-based PDF page number, when applicable. |
| `document_index` | Position of the original document in the input list. |
| `chunk_index` | Zero-based chunk position within the original document. |
| `chunk_index_in_document` | Explicit chunk position within the original document. |
| `chunk_size` | Actual number of characters in the chunk. |
| `total_chunks_in_document` | Number of chunks generated from that original document. |
| `start_index` | Starting character index supplied by LangChain, when available. |

**Important:** Chunk indexes are local to each original LangChain `Document`. For a PDF, each page is a separate original document, so the chunk index starts again for each page.

---

# 6. Detailed Module Documentation

## 6.1 document_loader.py

### Purpose

The `document_loader.py` module is responsible for reading local documents and converting their contents into LangChain `Document` objects.

It hides the differences between PDF, TXT, Markdown, and DOCX extraction behind a common interface.

### Imports and dependencies

```python
import logging
from pathlib import Path
from typing import Final

from docx import Document as WordDocument
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
```

| Dependency | Purpose |
|---|---|
| `logging` | Records loading operations and errors. |
| `pathlib.Path` | Handles filesystem paths. |
| `python-docx` | Reads DOCX files. |
| `PyPDFLoader` | Extracts PDF page content. |
| `Document` | Standard LangChain document representation. |

### Custom exceptions

#### DocumentLoaderError

Base exception for document loading operations.

Other loader-specific exceptions inherit from this class.

#### UnsupportedFileTypeError

Raised when the provided file extension is not supported.

Example:

```text
Unsupported file type: .xlsx
```

#### DocumentNotFoundError

Raised when the specified file does not exist or is not a valid file.

#### DocumentLoadError

Raised when an error occurs while extracting or reading document content.

#### EmptyDocumentError

Raised when a document does not contain readable text.

### DocumentLoader class

#### 1. `__init__`

Initializes the loader configuration.

Supported extensions:

```python
SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".docx"
}
```

**Parameters:** None.

**Returns:** None.

#### 2. `load_document(file_path)`

Main public method for loading a document.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `file_path` | `str` or `Path` | Path to the local document. |

**Returns:**

```python
list[Document]
```

**Processing:**

1. Validates the file path.
2. Identifies the file extension.
3. Selects the correct loader method.
4. Extracts the document content.
5. Logs the result.
6. Returns LangChain documents.

This method acts as the entry point for document loading.

#### 3. `validate_file(file_path)`

Validates the provided file before loading.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `file_path` | `str` or `Path` | Input file path. |

**Returns:**

```python
Path
```

**Validation includes:**

- Path is provided.
- File exists.
- Path points to a file.
- Extension is supported.

#### 4. `load_pdf(file_path)`

Extracts text from a PDF document.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `file_path` | `Path` | Validated PDF path. |

**Returns:**

```python
list[Document]
```

**Processing:**

1. Initializes `PyPDFLoader`.
2. Loads pages from the PDF.
3. Iterates through the pages.
4. Extracts and trims page text.
5. Skips empty pages.
6. Adds source and page metadata.
7. Returns one `Document` for each readable page.

#### 5. `load_text(file_path)`

Loads a plain text file.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `file_path` | `Path` | Validated TXT file path. |

**Returns:**

```python
list[Document]
```

This method delegates the actual reading operation to `_load_plain_text()`.

#### 6. `load_markdown(file_path)`

Loads a Markdown file.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `file_path` | `Path` | Validated Markdown file path. |

**Returns:**

```python
list[Document]
```

This method delegates to `_load_plain_text()` and identifies the file type as Markdown.

#### 7. `_load_plain_text(file_path, file_type)`

Internal reusable method for TXT and Markdown files.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `file_path` | `Path` | Document path. |
| `file_type` | `str` | File type identifier. |

**Returns:**

```python
list[Document]
```

**Processing:**

1. Reads the file using UTF-8 with BOM support.
2. Falls back to CP1252 if UTF-8 decoding fails.
3. Trims the extracted content.
4. Creates a LangChain `Document`.
5. Adds source metadata.

#### 8. `load_docx(file_path)`

Extracts text from a Word document.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `file_path` | `Path` | Validated DOCX path. |

**Returns:**

```python
list[Document]
```

**Processing:**

1. Opens the DOCX document using `python-docx`.
2. Extracts paragraph text.
3. Extracts table contents.
4. Combines the extracted content.
5. Creates a LangChain `Document`.
6. Attaches source metadata.

---

## 6.2 text_cleaner.py

### Purpose

The `text_cleaner.py` module prepares extracted text for chunking and embedding.

Documents may contain inconsistent line endings, unwanted control characters, duplicate spaces, and Unicode inconsistencies.

The cleaner standardizes the text while retaining meaningful document structure.

### Imports and dependencies

```python
import logging
import re
import unicodedata
from typing import Final
```

| Dependency | Purpose |
|---|---|
| `logging` | Records cleaning operations. |
| `re` | Performs regular-expression replacements. |
| `unicodedata` | Normalizes Unicode characters. |
| `Final` | Indicates constants intended to remain unchanged. |

### Custom exceptions

#### TextCleaningError

Base exception for text cleaning operations.

#### InvalidTextError

Raised when the supplied input is not a valid string.

#### EmptyTextError

Raised when the input text is empty or contains no meaningful content.

### TextCleaner class

#### 1. `__init__`

Defines the regular expressions and cleaning configuration.

Important patterns include:

- Control character detection.
- Extra spaces and tabs.
- Excessive consecutive newlines.

**Parameters:** None.

**Returns:** None.

#### 2. `clean_text(text)`

Main public method for cleaning text.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `text` | `str` | Extracted document content. |

**Returns:**

```python
str
```

**Processing order:**

1. Validate the input.
2. Normalize Unicode.
3. Normalize line endings.
4. Remove unwanted control characters.
5. Remove extra whitespace.
6. Remove excessive blank lines.
7. Strip leading and trailing whitespace.

The order matters because the cleaner should normalize the text before applying whitespace rules.

#### 3. `validate_text(text)`

Validates the input text.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `text` | `str` | Input content. |

**Returns:** None.

**Raises:**

- `InvalidTextError`
- `EmptyTextError`

#### 4. `normalize_unicode(text)`

Normalizes Unicode characters using NFC normalization.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `text` | `str` | Input text. |

**Returns:**

```python
str
```

This helps ensure that equivalent Unicode representations are standardized.

#### 5. `normalize_newlines(text)`

Converts different newline formats into `\n`.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `text` | `str` | Input text. |

**Returns:**

```python
str
```

#### 6. `remove_unwanted_characters(text)`

Removes unwanted control characters using a regular expression.

Tabs and newline characters are preserved.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `text` | `str` | Input text. |

**Returns:**

```python
str
```

#### 7. `remove_extra_whitespace(text)`

Reduces consecutive spaces and tabs to a single space.

Newline characters are not removed by this method.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `text` | `str` | Input text. |

**Returns:**

```python
str
```

#### 8. `remove_excessive_blank_lines(text)`

Reduces three or more consecutive newline characters to two.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `text` | `str` | Input text. |

**Returns:**

```python
str
```

---

## 6.3 text_splitter.py

### Purpose

The `text_splitter.py` module divides cleaned documents into smaller chunks.

Large documents are not ideal for direct embedding because of model input limits and retrieval granularity.

Chunking allows the RAG system to retrieve relevant sections rather than processing entire documents for every query.

### Imports and dependencies

```python
import logging
from typing import Final

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
```

| Dependency | Purpose |
|---|---|
| `logging` | Records splitting operations. |
| `Final` | Defines default configuration constants. |
| `Document` | Represents input and output documents. |
| `RecursiveCharacterTextSplitter` | Splits document content into chunks. |

### Custom exceptions

#### TextSplitterError

Base exception for text splitting operations.

#### InvalidChunkConfigurationError

Raised when chunk size or overlap is invalid.

Examples:

- Chunk size is zero.
- Chunk size is negative.
- Overlap is negative.
- Overlap is greater than or equal to chunk size.

#### InvalidDocumentError

Raised when input documents are not valid LangChain documents or the input collection is invalid.

#### EmptyChunkError

Raised when splitting does not produce valid chunks or an invalid/empty chunk is detected.

### TextSplitter class

#### 1. `__init__(chunk_size, chunk_overlap, separators)`

Initializes the splitter.

**Parameters:**

| Parameter | Type | Default | Description |
|---|---|---:|---|
| `chunk_size` | `int` | 1000 | Maximum chunk length in characters. |
| `chunk_overlap` | `int` | 200 | Number of overlapping characters. |
| `separators` | `list[str]` or `None` | `None` | Preferred splitting boundaries. |

**Returns:** None.

**Processing:**

1. Validates the chunk configuration.
2. Stores the configuration.
3. Sets the default separators when none are supplied.
4. Creates the LangChain splitter.

#### 2. `validate_configuration(chunk_size, chunk_overlap)`

Validates the chunk configuration.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `chunk_size` | `int` | Maximum characters per chunk. |
| `chunk_overlap` | `int` | Shared characters between chunks. |

**Returns:** None.

**Validation rules:**

```python
chunk_size > 0
chunk_overlap >= 0
chunk_overlap < chunk_size
```

Raises `InvalidChunkConfigurationError` when a rule is violated.

#### 3. `create_splitter()`

Creates the configured LangChain text splitter.

**Parameters:** None.

**Returns:**

```python
RecursiveCharacterTextSplitter
```

Configuration:

```python
RecursiveCharacterTextSplitter(
    chunk_size=self.chunk_size,
    chunk_overlap=self.chunk_overlap,
    length_function=len,
    separators=self.separators,
    keep_separator=True,
    add_start_index=True
)
```

#### 4. `split_documents(documents)`

Main public method for splitting a list of LangChain documents.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `documents` | `list[Document]` | Input cleaned documents. |

**Returns:**

```python
list[Document]
```

**Processing:**

1. Validates the input collection.
2. Iterates over each original document.
3. Validates each document.
4. Skips documents containing empty text.
5. Splits each original document independently.
6. Adds chunk-specific metadata.
7. Collects the generated chunks.
8. Validates the final chunks.
9. Returns the chunk list.

#### 5. `add_chunk_metadata(chunks, document_index)`

Adds metadata to the generated chunks.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `chunks` | `list[Document]` | Chunks generated from one original document. |
| `document_index` | `int` | Original document position in the input list. |

**Returns:**

```python
list[Document]
```

**Additional metadata:**

- `document_index`
- `chunk_index`
- `chunk_index_in_document`
- `chunk_size`
- `total_chunks_in_document`

Existing metadata is copied and preserved.

#### 6. `validate_chunks(chunks)`

Validates the generated chunks.

**Parameter:**

| Parameter | Type | Description |
|---|---|---|
| `chunks` | `list[Document]` | Generated document chunks. |

**Returns:** None.

**Validation includes:**

- At least one chunk must exist.
- Each chunk must be a LangChain `Document`.
- Chunk content must not be empty.
- Chunk content must not exceed the configured character limit.

Raises `EmptyChunkError` if validation fails.

---

# 7. Complete Usage Example

The following example demonstrates how the three modules work together.

```python
from src.rag.ingestion.document_loader import DocumentLoader
from src.rag.ingestion.text_cleaner import TextCleaner
from src.rag.ingestion.text_splitter import TextSplitter


def ingest_document(file_path: str):

    # Step 1: Initialize components
    loader = DocumentLoader()
    cleaner = TextCleaner()
    splitter = TextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    # Step 2: Load the document
    documents = loader.load_document(file_path)

    # Step 3: Clean extracted content
    for document in documents:
        document.page_content = cleaner.clean_text(
            document.page_content
        )

    # Step 4: Split documents into chunks
    chunks = splitter.split_documents(documents)

    # Step 5: Return generated chunks
    return chunks


if __name__ == "__main__":

    chunks = ingest_document(
        "data/tata/nexon.md"
    )

    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks):

        print(f"\nChunk {index + 1}")

        print("Metadata:", chunk.metadata)

        print("Content:", chunk.page_content)
```

This example is a simple integration of the three components. The application-level ingestion pipeline can later encapsulate this workflow and add directory processing, result summaries, and API integration.

---

# 8. Exception Handling

The ingestion modules use custom exceptions to make failures easier to identify and handle.

### Document loading exceptions

| Exception | Meaning |
|---|---|
| `DocumentLoaderError` | General loading error. |
| `UnsupportedFileTypeError` | Unsupported file extension. |
| `DocumentNotFoundError` | File does not exist or is not a valid file. |
| `DocumentLoadError` | Error while reading or extracting document content. |
| `EmptyDocumentError` | No readable document content was extracted. |

### Text cleaning exceptions

| Exception | Meaning |
|---|---|
| `TextCleaningError` | General text cleaning error. |
| `InvalidTextError` | Input is not a valid string. |
| `EmptyTextError` | Input text is empty. |

### Text splitting exceptions

| Exception | Meaning |
|---|---|
| `TextSplitterError` | General splitting error. |
| `InvalidChunkConfigurationError` | Invalid chunk configuration. |
| `InvalidDocumentError` | Invalid document input. |
| `EmptyChunkError` | No valid chunks generated or invalid chunk detected. |

### Example exception handling

```python
from src.rag.ingestion.document_loader import (
    DocumentLoader,
    DocumentLoaderError,
)

loader = DocumentLoader()

try:
    documents = loader.load_document(
        "data/tata/nexon.md"
    )

except DocumentLoaderError as exc:
    print(f"Document loading failed: {exc}")
```

The same approach can be used for text cleaning and splitting by catching their respective base exception classes.

---

# 9. Logging

The ingestion modules use Python's standard logging library.

Each module creates its own logger:

```python
logger = logging.getLogger(__name__)
```

Logging helps track document processing and identify failures.

Examples of useful events:

- Document loading started.
- Document successfully loaded.
- Unsupported file type detected.
- Text cleaning completed.
- Text splitting initialized.
- Number of input documents.
- Number of generated chunks.
- Document processing failures.

The application should configure logging centrally so that all modules use a consistent logging format and output destination.

---

# 10. Integration with the RAG Architecture

The ingestion module is the first processing stage of the RAG system.

Its output is consumed by the embedding module.

```text
                 User Documents
                       |
                       v
              +------------------+
              |    Ingestion     |
              |------------------|
              | Document Loader  |
              | Text Cleaner     |
              | Text Splitter    |
              +------------------+
                       |
                       v
                Clean Document
                    Chunks
                       |
                       v
              +------------------+
              |    Embeddings    |
              +------------------+
                       |
                       v
                Vector Embeddings
                       |
                       v
              +------------------+
              |   Vector Store   |
              |------------------|
              | FAISS            |
              +------------------+
                       |
                       v
                 Document Search
                       |
                       v
                 RAG Retriever
                       |
                       v
                 LLM Generation
```

### Responsibility boundaries

| Component | Responsibility |
|---|---|
| Ingestion | Load, clean, and split documents. |
| Embeddings | Convert text chunks into numerical vectors. |
| Vector Store | Store and search document vectors. |
| Retriever | Find relevant chunks for a user query. |
| Generation | Use retrieved context to generate an answer. |

The ingestion module does not generate embeddings or communicate directly with the LLM.

This separation makes it possible to change embedding providers or vector databases without rewriting document extraction and cleaning logic.

---

# 11. Configuration

The current text splitter supports configurable chunk settings through its constructor.

```python
splitter = TextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
```

These values can later be supplied from centralized application settings.

Suggested configuration:

```env
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200
```

The current implementation uses constructor defaults and does not directly read environment variables.

This keeps the ingestion classes independent of the application's settings implementation.

---

# 12. Current Implementation Scope and Limitations

The current ingestion implementation supports local document processing.

### Implemented

- PDF loading.
- TXT loading.
- Markdown loading.
- DOCX paragraph and table extraction.
- Unicode normalization.
- Newline normalization.
- Control character removal.
- Whitespace cleanup.
- Recursive character-based splitting.
- Configurable chunk size and overlap.
- Source metadata preservation.
- Chunk metadata generation.
- Custom exceptions.
- Logging.

### Not currently implemented

- API-based document uploads.
- Remote file ingestion.
- OCR for scanned PDFs.
- Image and diagram extraction.
- DOCX image extraction.
- Header and footer extraction.
- Semantic chunking.
- Token-based chunk sizing.
- Persistent ingestion history.
- Duplicate document detection.
- Document version management.
- Background ingestion jobs.
- Vector database insertion.

These can be introduced as separate capabilities without mixing them into the responsibilities of the existing loader, cleaner, and splitter.

---

# 13. Design Principles

The ingestion module follows these design principles:

### Single Responsibility Principle

Each class has one primary responsibility:

- `DocumentLoader`: Extract document content.
- `TextCleaner`: Normalize extracted text.
- `TextSplitter`: Generate manageable text chunks.

### Reusability

Each component can be used independently or combined with other components.

### Extensibility

Additional document formats and processing strategies can be added without changing the complete RAG architecture.

### Separation of Concerns

Document ingestion is independent of embedding generation, vector storage, retrieval, and LLM generation.

### Metadata Preservation

Source metadata is retained so that retrieved chunks can later be traced back to their original documents and pages.

### Error Handling

Custom exceptions make it easier for higher-level services and API endpoints to handle failures consistently.

---

# 14. Future Integration

The next logical development step is an ingestion pipeline that coordinates the three existing components.

The intended responsibility of that pipeline is to:

1. Accept an individual file or a local directory.
2. Discover supported documents when processing a directory.
3. Load each document.
4. Clean extracted text.
5. Split the cleaned documents into chunks.
6. Collect processing information and statistics.
7. Return chunks and an ingestion summary to the calling service.

After that, the embedding module can consume the generated chunks and prepare them for storage in FAISS.

The ingestion module should remain independent of FastAPI request and response models so that it can also be reused in scripts, background jobs, and other services.

---

# 15. Summary

The ingestion module transforms raw local documents into standardized LangChain `Document` chunks.

Its processing sequence is:

```text
Raw File
   |
   v
DocumentLoader
   |
   v
Extracted Text
   |
   v
TextCleaner
   |
   v
Cleaned Text
   |
   v
TextSplitter
   |
   v
Document Chunks
   |
   v
Embedding Module
```

With the current configuration:

```python
chunk_size = 1000
chunk_overlap = 200
```

the generated chunks are suitable for the next stage of the RAG workflow.

The module provides a reusable foundation for document ingestion while keeping document loading, text cleaning, and chunking separate from the rest of the RAG architecture.
