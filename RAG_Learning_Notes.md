# Building a RAG System -- Learning Notes

> These notes summarize the concepts discussed while building a simple
> Retrieval-Augmented Generation (RAG) system.

------------------------------------------------------------------------

# What is RAG?

**RAG (Retrieval-Augmented Generation)** is an architecture that allows
a Large Language Model (LLM) to answer questions using external
knowledge.

Instead of relying only on what the model learned during training:

    Question
        ↓
    LLM
        ↓
    Answer

RAG first retrieves relevant information:

    Knowledge
        ↓
    Retriever
        ↓
    Relevant Context
        ↓
    LLM
        ↓
    Answer

The important idea is:

> **RAG is an architecture, not a specific algorithm.**

Vector search is only one way to perform retrieval.

------------------------------------------------------------------------

# The Basic Building Blocks of a RAG System

## 1. Document Ingestion

The system loads knowledge from one or more sources.

Examples:

-   PDF
-   Word documents
-   HTML
-   Databases
-   APIs
-   Images (OCR)

Your project uses:

``` python
fitz.open(pdf_path)
```

to read a PDF.

------------------------------------------------------------------------

## 2. Parsing

Parsing extracts useful text from the document.

Your code:

``` python
text += page.get_text()
```

After extraction you clean extra newlines using regex.

Output:

    PDF
    ↓

    Raw Text

------------------------------------------------------------------------

## 3. Chunking

LLMs cannot efficiently process very large documents.

The document is split into smaller pieces called **chunks**.

Your code:

``` python
chunk = text[i:i+500]
```

with

-   chunk size = 500
-   overlap = 50

Output:

    Document

    ↓

    Chunk 1

    Chunk 2

    Chunk 3

### Why overlap?

Suppose one sentence ends at the edge of a chunk.

Overlap ensures the next chunk also contains part of that sentence.

Modern systems usually use smarter chunking:

-   sentence-based
-   paragraph-based
-   semantic chunking
-   hierarchical chunking

------------------------------------------------------------------------

## 4. Embeddings

Each chunk is converted into a vector.

Your code:

``` python
model.encode(chunks)
```

Output:

    "This is a chunk"

    ↓

    [0.24, -0.81, ...]

Vectors allow semantic search.

------------------------------------------------------------------------

## 5. Vector Database

The vectors are stored inside FAISS.

Your code:

``` python
index = faiss.IndexFlatL2(dim)
index.add(embeddings)
```

Purpose:

-   store vectors
-   search similar vectors efficiently

------------------------------------------------------------------------

## 6. Retrieval

When the user asks a question:

    "What is India's GDP?"

the question is embedded:

``` python
query_vector = model.encode([query])
```

Then FAISS searches for the nearest chunks.

Output:

    Question

    ↓

    Vector

    ↓

    Top K Chunks

These chunks become the context.

------------------------------------------------------------------------

## 7. Generation

The retrieved chunks are inserted into a prompt.

Your code creates:

    Context

    Question

    Answer

Then Ollama runs:

``` python
ollama.chat(...)
```

Gemma generates the final answer.

------------------------------------------------------------------------

# Explaining Your Code

## Step 1

``` python
extract_text_from_pdf()
```

Reads every page from the PDF and combines all text into one string.

------------------------------------------------------------------------

## Step 2

``` python
chunk_text()
```

Splits the document into smaller overlapping chunks.

------------------------------------------------------------------------

## Step 3

``` python
embed_chunks()
```

Uses Sentence Transformers to convert text into embeddings.

------------------------------------------------------------------------

## Step 4

``` python
create_vector_database()
```

Creates a FAISS index and stores all embeddings.

------------------------------------------------------------------------

## Step 5

``` python
retrieve_context()
```

Converts the user's question into a vector and retrieves the nearest
chunks.

------------------------------------------------------------------------

## Step 6

``` python
generate_answer_with_ollama()
```

Builds the prompt and sends it to the local Gemma model through Ollama.

------------------------------------------------------------------------

## Step 7

The main program:

1.  Read PDF
2.  Chunk text
3.  Create embeddings
4.  Build FAISS index
5.  Ask user for questions
6.  Retrieve context
7.  Generate answer

------------------------------------------------------------------------

# Your Complete Pipeline

    PDF
        ↓
    Parse Text
        ↓
    Chunk Document
        ↓
    Generate Embeddings
        ↓
    Store in FAISS
        ↓
    User Question
        ↓
    Embed Question
        ↓
    Similarity Search
        ↓
    Relevant Chunks
        ↓
    Prompt
        ↓
    Gemma (Ollama)
        ↓
    Answer

------------------------------------------------------------------------

# Is This How Modern RAG Works?

Yes.

Modern RAG still follows the same pipeline.

The difference is that each stage is more advanced.

  Basic Version         Modern Version
  --------------------- -----------------------------------------------
  Simple parser         Structured parsing (tables, OCR, metadata)
  Character chunking    Semantic or hierarchical chunking
  SentenceTransformer   Better embedding models
  FAISS                 Distributed vector databases
  Top-K retrieval       Hybrid retrieval + reranking
  Simple prompt         Better prompts, citations, context management
  Local LLM             More capable models with tools

The architecture stays the same.

------------------------------------------------------------------------

# Knowledge Graphs

A Knowledge Graph stores **relationships** rather than only text.

Example:

    Steve Jobs ---- founded ----> Apple

    Apple ---- CEO ----> Tim Cook

    Apple ---- acquired ----> Beats

This makes multi-hop reasoning easier.

Example:

    Who founded the company that acquired Beats?

Reasoning:

    Beats
    ↓

    Acquired by

    ↓

    Apple

    ↓

    Founded by

    ↓

    Steve Jobs

Knowledge Graphs usually **augment** RAG rather than replace it.

A system may use both:

                   Question
                       │
            ┌──────────┴──────────┐
            │                     │
      Vector Search        Graph Search
            │                     │
            └──────────┬──────────┘
                       │
                 Combine Results
                       │
                      LLM

------------------------------------------------------------------------

# What is Vectorless RAG?

Many people think:

    RAG = Vector Search

This is incorrect.

RAG simply means:

    Knowledge

    ↓

    Retriever

    ↓

    LLM

The retriever can be many different things.

Examples:

## Vector Retrieval

Uses embeddings.

Best for semantic document search.

------------------------------------------------------------------------

## Keyword Retrieval (BM25)

Searches exact words.

Good for IDs, names, invoice numbers, etc.

------------------------------------------------------------------------

## SQL Retrieval

Questions are answered by querying a database.

Example:

``` sql
SELECT * FROM customers;
```

------------------------------------------------------------------------

## Graph Retrieval

Uses a Knowledge Graph.

Best for relationship reasoning.

------------------------------------------------------------------------

## API Retrieval

Calls an external API.

Example:

-   Weather
-   Stock prices
-   Flight information

------------------------------------------------------------------------

## Hybrid Retrieval

Many production systems combine multiple retrievers.

                  User Question
                        │
          ┌─────────────┼─────────────┐
          │             │             │
       Vector       Keyword        SQL
          │             │             │
          └─────────────┼─────────────┘
                        │
                   Merge Results
                        │
                     Reranker
                        │
                        ▼
                       LLM

------------------------------------------------------------------------

# Key Lessons

-   RAG is an architecture.
-   Retrieval is the heart of RAG.
-   Vector search is only one retrieval strategy.
-   Modern systems improve each stage rather than replacing the
    pipeline.
-   Knowledge Graphs add explicit relationships.
-   Vectorless RAG simply means retrieval without embeddings.
-   Learning the fundamentals first makes advanced RAG techniques much
    easier to understand.
