# 🤖 Enterprise Agentic RAG Platform

> **Production-grade Retrieval-Augmented Generation system** combining a LangGraph agentic loop, hybrid BM25 + FAISS retrieval, cross-encoder reranking, Corrective RAG, web-search fallback, RAGAs evaluation, a FastAPI backend, a Streamlit UI, and Docker deployment.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.4-FF6B35?style=flat)](https://langchain-ai.github.io/langgraph/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://docker.com)
[![RAGAs](https://img.shields.io/badge/Evaluated-RAGAs-4CAF50?style=flat)](https://docs.ragas.io)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [End-to-End Workflow](#-end-to-end-workflow)
  - [Document Ingestion](#1-document-ingestion)
  - [Query Workflow](#2-query-workflow)
  - [Request Lifecycle](#3-request-lifecycle)
- [Architecture & Module Map](#-architecture--module-map)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [API Reference](#-api-reference)
- [Running with Docker](#-running-with-docker)
- [RAGAs Evaluation](#-ragas-evaluation)
- [CI/CD Pipeline](#-cicd-pipeline)
- [Roadmap](#-roadmap)
- [Author](#-author)

---

## 🔍 Overview

This project goes beyond a basic RAG chatbot. It implements a **full agentic decision loop** using LangGraph: the system reasons about what to do with each query instead of blindly retrieving and generating.

At its core, it answers questions over your PDF documents by:

1. **Routing** each question to either document retrieval or direct LLM knowledge.
2. **Retrieving** relevant passages with a hybrid of dense semantic search and sparse keyword search.
3. **Reranking** candidates with a cross-encoder for higher-precision context.
4. **Grading** the retrieved context and, when it is insufficient, **rewriting the query** and retrying (Corrective RAG).
5. **Falling back** to live web search when documents still cannot answer after the retry budget.
6. **Generating** a grounded answer with `[Source, Page X]` citations.
7. **Measuring** quality with RAGAs and enforcing a faithfulness gate in CI.

---

## ✨ Key Features

| Capability | What it does |
|---|---|
| **LangGraph agent** | Stateful graph with conditional routing, document grading, query rewriting, web fallback, and generation |
| **Hybrid retrieval** | Dense FAISS + sparse BM25 candidates merged with Reciprocal Rank Fusion (RRF) |
| **Cross-encoder reranking** | Two-stage retrieval: fetch top-20 candidates, rerank to top-5 with `ms-marco-MiniLM-L-6-v2` |
| **Corrective RAG** | If no chunks pass relevance grading, rewrites the query and retries up to 2 times |
| **Web search fallback** | Tavily search when documents still fail after the rewrite budget |
| **Cited answers** | Generation is grounded in retrieved chunks and cites source filename + page number |
| **Conversation support** | The `generate` node uses the last 6 messages from supplied history for context |
| **Quantified evaluation** | RAGAs faithfulness, answer relevancy, context precision, and context recall |
| **Quality gate** | GitHub Actions fails if `faithfulness < 0.70` |
| **Production interfaces** | FastAPI REST API, Streamlit chat UI, Docker Compose, health checks |
| **Local-first LLM** | Ollama (`llama3.2` by default) keeps inference local and private |

---

## 🔄 End-to-End Workflow

```mermaid
flowchart LR
    subgraph Setup["1 · Setup"]
        ENV[".env + local Ollama"]
    end

    subgraph Ingest["2 · Ingest"]
        PDF["PDF files in data/"]
        IDX[("FAISS + BM25 index")]
        PDF --> IDX
    end

    subgraph Ask["3 · Ask"]
        UI["Streamlit UI / REST client"]
        API["FastAPI /query"]
        AGENT["LangGraph agent"]
        ANS["Grounded answer + sources"]
        UI --> API --> AGENT --> ANS
    end

    subgraph Eval["4 · Evaluate"]
        RAGAS["RAGAs suite"]
        GATE{"faithfulness ≥ 0.70?"}
        RAGAS --> GATE
        GATE -->|"Pass"| ART["Upload scores artifact"]
        GATE -->|"Fail"| FAIL["CI fails"]
    end

    ENV -.-> Ingest
    ENV -.-> Ask
    IDX --> AGENT
    ANS -.-> RAGAS
```

### 1. Document Ingestion

PDFs are loaded, split into overlapping chunks, embedded, and indexed twice — once for dense vector search and once for sparse keyword search.

```mermaid
flowchart LR
    A["PDF files in data/"] --> B["PyPDFLoader"]
    B --> C["RecursiveCharacterTextSplitter<br/>chunk 800 · overlap 150"]
    C --> D["Skip chunks under 30 characters"]
    D --> E["BGE-M3 embeddings<br/>1024 dimensions"]
    E --> F[("FAISS flat L2 index<br/>faiss.index")]
    D --> G["Lowercase tokenisation"]
    G --> H[("BM25Okapi index<br/>bm25.pkl")]
    D --> I[("Chunk + metadata store<br/>metadata.pkl")]
    F --> J[("vectorstore/index/")]
    H --> J
    I --> J
```

| Stage | Implementation | Details |
|---|---|---|
| Load | `PyPDFLoader` | Reads every `*.pdf` in `data/`, preserving page metadata |
| Split | `RecursiveCharacterTextSplitter` | `chunk_size=800`, `chunk_overlap=150`; separators: paragraphs, lines, sentences, words |
| Filter | Length check | Chunks shorter than 30 characters are discarded |
| Embed | `BAAI/bge-m3` | 1024-dimensional normalized dense vectors |
| Dense index | FAISS `IndexFlatL2` | Exact L2 search; suitable up to roughly 100k chunks |
| Sparse index | `BM25Okapi` | Lowercased whitespace tokenisation |
| Metadata | Pickle | `{"source": "<filename>.pdf", "page": <1-indexed>}` per chunk |
| Persist | `vectorstore/index/` | Writes `faiss.index`, `bm25.pkl`, `metadata.pkl` |

### 2. Query Workflow

```mermaid
flowchart TD
    Q["User question"] --> R["route_query<br/>LLM decides: documents or llm_only"]
    R -->|"documents"| RET["retrieve<br/>Hybrid FAISS + BM25 → RRF → cross-encoder rerank top-5"]
    R -->|"llm_only"| GEN["generate<br/>Answer from model knowledge"]
    RET --> GRADE{"grade_documents<br/>Any relevant chunks?"}
    GRADE -->|"Yes"| GEN
    GRADE -->|"No · rewrite_count < 2"| RW["rewrite_query<br/>Rewrite query for better retrieval"]
    RW --> RET
    GRADE -->|"No · rewrite_count ≥ 2"| WEB["web_search<br/>Tavily top-3 results"]
    WEB --> GEN
    GEN --> OUT["Final answer + source citations<br/>+ rewrite_count / used_web / latency"]
```

| Node | Responsibility |
|---|---|
| `route_query` | Prompts the LLM to reply `documents` or `llm_only`; defaults safely to `llm_only` |
| `retrieve` | Calls `hybrid_search(query, top_k=5)`: FAISS top-20 + BM25 top-20 → RRF fusion → cross-encoder rerank to top-5 |
| `grade_documents` | Asks the LLM whether each chunk is relevant; keeps only relevant chunks |
| `rewrite_query` | Rewrites an unsuccessful query to be more specific and increments `rewrite_count` |
| `web_search` | Tavily fallback retrieving up to 3 snippets when rewrites are exhausted |
| `generate` | Produces the final answer using retrieved documents, web results, or general knowledge, with citations when documents are used |

**Loop bounds:** `MAX_REWRITES = 2`. A failed retrieval can trigger up to two query rewrites (three retrieval attempts total) before falling back to web search.

### 3. Request Lifecycle

```mermaid
sequenceDiagram
    participant U as "User / UI"
    participant A as "FastAPI /query"
    participant G as "LangGraph Agent"
    participant V as "Hybrid Retriever"
    participant L as "Ollama LLM"
    participant T as "Tavily"

    U->>A: POST /query { question }
    A->>G: ask(question)
    G->>L: route_query
    alt documents
        G->>V: retrieve(query)
        V-->>G: top-5 chunks + metadata
        G->>L: grade_documents
        alt relevant
            G->>L: generate(context)
        else none relevant, rewrites remaining
            G->>L: rewrite_query
            G->>V: retrieve(rewritten query)
            Note over G,V: repeats up to 2 rewrites
        else rewrites exhausted
            G->>T: web_search(query)
            T-->>G: top-3 snippets
            G->>L: generate(web results)
        end
    else llm_only
        G->>L: generate(no context)
    end
    G-->>A: answer, sources, rewrite_count, used_web
    A-->>U: JSON response + latency_ms
```

**Retrieval scoring details**

- **Dense retrieval:** query embedded with BGE-M3; FAISS returns the nearest `TOP_K_FETCH = 20` chunks.
- **Sparse retrieval:** BM25 scores all chunks; the top `TOP_K_FETCH = 20` are kept.
- **Fusion:** Reciprocal Rank Fusion with `RRF_K = 60`: each rank contributes `1 / (60 + rank + 1)`.
- **Reranking:** the fused candidate list is scored by the `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker and reduced to `TOP_K_FINAL = 5`.

---

## 🧩 Architecture & Module Map

| Module | Path | Responsibility |
|---|---|---|
| **Agent graph** | `app/agent.py` | Defines `AgentState`, all six LangGraph nodes, conditional edges, graph compilation, and public `ask()` function |
| **REST API** | `app/api.py` | FastAPI app with Pydantic schemas, CORS, PDF upload handling, query execution, health check, and evaluation metrics endpoint |
| **Chat UI** | `app/main.py` | Streamlit interface for PDF upload/indexing, chat Q&A, source viewer, latency/rewrite/web metadata, and score display |
| **Embeddings** | `embeddings/embedder.py` | Singleton loaders for BGE-M3 embeddings and the cross-encoder reranker |
| **Ingestion** | `ingestion/ingest.py` | PDF loading, chunking, metadata extraction, and index build trigger |
| **Vector store** | `vectorstore/store.py` | Index build/persistence, hybrid search, RRF fusion, and reranked result assembly |
| **Evaluation** | `evaluation/evaluate.py` | Runs the agent over an evaluation dataset, computes RAGAs metrics, saves scores |
| **CI workflow** | `.github/workflows/evaluate.yml` | Installs dependencies, pulls a lightweight Ollama model, ingests, evaluates, enforces quality gate, uploads scores |
| **Containerisation** | `Dockerfile`, `docker-compose.yml` | Multi-stage image for API/UI and Compose stack with persistent volumes and health checks |
| **Legacy prototypes** | `app/rag_qa.py`, `app/ui.py`, `ingestion/load_documents.py` | Earlier standalone experiments (GPT4All/MiniLM/Ollama) kept for reference, not used by the main pipeline |

---

## 🛠 Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Agent orchestration | LangGraph 0.4 | Stateful agentic graph with conditional routing |
| LLM | Ollama (`llama3.2`) via `ChatOllama` | Local, privacy-preserving inference |
| Embedding model | `BAAI/bge-m3` | Multilingual dense embeddings (1024-dim) |
| Dense retrieval | FAISS (`IndexFlatL2`) | Exact vector similarity search |
| Sparse retrieval | BM25 (`rank_bm25`) | Keyword-based retrieval |
| Fusion | Reciprocal Rank Fusion | Combines dense + sparse rankings |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Two-stage relevance reranking |
| Web fallback | Tavily Search API | Live web search when docs are insufficient |
| API layer | FastAPI + Pydantic | Typed REST endpoints and validation |
| Frontend | Streamlit | Interactive chat and upload UI |
| Evaluation | RAGAs + Hugging Face datasets | Faithfulness, relevancy, precision, recall |
| Observability | Loguru | Structured logging with node-level tracing |
| Containerisation | Docker + Docker Compose | Reproducible multi-service deployment |
| CI/CD | GitHub Actions | Automated evaluation and quality gate |
| HTTP client | httpx | UI → API requests and Docker health checks |

---

## 📁 Project Structure

```
Enterprise-Agentic-RAG-Platform/
│
├── app/
│   ├── agent.py             # LangGraph Corrective RAG agent
│   ├── api.py               # FastAPI endpoints and request schemas
│   ├── main.py              # Streamlit chat UI
│   ├── rag_qa.py            # Legacy GPT4All terminal prototype
│   └── ui.py                # Legacy Ollama chat prototype
│
├── embeddings/
│   └── embedder.py          # BGE-M3 embedder + cross-encoder reranker
│
├── ingestion/
│   ├── ingest.py            # Main PDF ingestion pipeline
│   └── load_documents.py    # Legacy MiniLM ingestion prototype
│
├── vectorstore/
│   ├── store.py             # Hybrid BM25 + FAISS retrieval and RRF
│   └── index.faiss          # Standalone FAISS artifact
│
├── evaluation/
│   └── evaluate.py          # RAGAs evaluation suite
│
├── data/                    # Place PDFs here (created at runtime)
│
├── .github/
│   └── workflows/
│       └── evaluate.yml     # CI evaluation + faithfulness quality gate
│
├── Dockerfile               # Multi-stage production image
├── docker-compose.yml       # API + Streamlit services
├── .env.example             # Environment variable template
├── requirements.txt         # Pinned dependencies
└── README.md
```

Runtime artifacts generated by ingestion:

```
vectorstore/index/
├── faiss.index      # Dense vectors
├── bm25.pkl         # Sparse BM25 index
└── metadata.pkl     # Chunk text + source/page metadata
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.11+**
- [Ollama](https://ollama.com) installed and running locally
- A free [Tavily API key](https://tavily.com) for web-search fallback
- Docker (optional, for containerised deployment)

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Enterprise-Agentic-RAG-Platform
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set TAVILY_API_KEY and your preferred OLLAMA_MODEL
```

### 4. Pull the LLM model

```bash
ollama pull llama3.2
```

### 5. Add PDFs and build the index

```bash
mkdir -p data
# Drop one or more PDF files into data/, then:
python -m ingestion.ingest
```

Ingestion builds both the FAISS and BM25 indexes under `vectorstore/index/`.

### 6. Start the API and UI

```bash
# Terminal 1 — FastAPI backend
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Streamlit frontend
streamlit run app/main.py
```

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| REST API | http://localhost:8000 |
| Interactive API docs | http://localhost:8000/docs |
| Health check | http://localhost:8000/health |

You can also upload PDFs directly from the Streamlit sidebar or through `POST /ingest`.

---

## ⚙️ Configuration

Copy `.env.example` to `.env`:

| Variable | Default | Required | Description |
|---|---|---|---|
| `OLLAMA_MODEL` | `llama3.2` | No | Ollama model used for routing, grading, rewriting, generation, and RAGAs judging |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | No | Ollama endpoint (also used by Docker Compose) |
| `TAVILY_API_KEY` | `tvly-your-key-here` | For web fallback | Tavily API key used when document retrieval fails after rewrites |

> `evaluation/evaluate.py` reuses the same Ollama model as the RAGAs judge LLM.

---

## 📡 API Reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness/readiness probe |
| `POST` | `/ingest` | Upload a PDF and rebuild the index |
| `POST` | `/query` | Ask a question and receive a cited answer |
| `GET` | `/metrics` | Return the latest saved RAGAs scores |

### `GET /health`

```json
{
  "status": "ok",
  "version": "2.0.0"
}
```

### `POST /ingest`

Uploads a PDF, saves it to `data/`, and rebuilds the FAISS + BM25 indexes over all PDFs in `data/`. Only `.pdf` files are accepted.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@your_document.pdf"
```

Response:

```json
{
  "status": "indexed",
  "filename": "your_document.pdf",
  "chunks": 142
}
```

Errors: `400` for non-PDF uploads, `500` if ingestion fails.

### `POST /query`

Request body:

```json
{
  "question": "What are the main findings?",
  "history": [
    {"role": "user", "content": "Summarise the report."},
    {"role": "assistant", "content": "The report covers ..."}
  ]
}
```

`history` is optional. Response:

```json
{
  "answer": "The main findings are ... [Source: report.pdf, Page 4]",
  "sources": [
    {
      "text": "...",
      "source": "report.pdf",
      "page": 4
    }
  ],
  "rewrite_count": 0,
  "used_web": false,
  "latency_ms": 1243
}
```

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?"}'
```

Response fields:

| Field | Meaning |
|---|---|
| `answer` | Generated answer, with `[Source, Page X]` citations when document context is used |
| `sources` | Final retrieved chunks and their metadata |
| `rewrite_count` | Number of Corrective RAG query rewrites performed |
| `used_web` | `true` when Tavily fallback supplied the context |
| `latency_ms` | End-to-end request latency in milliseconds |

Errors: `404` when no index exists yet, `500` on query failure.

### `GET /metrics`

Returns the contents of `evaluation/latest_scores.json` if an evaluation has been run:

```json
{
  "faithfulness": 0.91,
  "answer_relevancy": 0.88,
  "context_precision": 0.85,
  "context_recall": 0.83
}
```

Otherwise returns:

```json
{
  "detail": "No evaluation scores yet. Run: python -m evaluation.evaluate"
}
```

---

## 🐳 Running with Docker

```bash
docker-compose up --build
```

The Compose stack starts two services built from the same image:

| Service | Container | Port | Notes |
|---|---|---|---|
| `api` | `rag-api` | `8000` | Runs Uvicorn; health-checked via `/health`; mounts `data/`, `vectorstore/index/`, and `evaluation/` |
| `streamlit` | `rag-ui` | `8501` | Starts after the API is healthy; calls the API at `http://api:8000` |

- API: http://localhost:8000
- UI: http://localhost:8501
- API docs: http://localhost:8000/docs

The API container reaches a host-installed Ollama instance through `OLLAMA_BASE_URL` (defaults to `http://host.docker.internal:11434`). Ensure Ollama is running on the host and the model is pulled.

---

## 📊 RAGAs Evaluation

Run the evaluation suite after ingesting documents:

```bash
python -m evaluation.evaluate
```

The evaluator:

1. Runs five test questions through `app.agent.ask()`.
2. Collects answers, retrieved contexts, and ground-truth references.
3. Scores them with RAGAs using Ollama as the judge LLM.
4. Prints a bar chart of results and writes `evaluation/latest_scores.json`.

**Metrics tracked**

| Metric | Question it answers |
|---|---|
| **Faithfulness** | Does the answer stick to the retrieved context? |
| **Answer Relevancy** | Does the answer address the question asked? |
| **Context Precision** | Are the retrieved chunks actually useful? |
| **Context Recall** | Were all necessary facts retrieved? |

**Reference solution snapshot** (5-question evaluation set; regenerate for your own corpus with the command above):

| Metric | Score |
|---|---|
| Faithfulness | 0.91 |
| Answer Relevancy | 0.88 |
| Context Precision | 0.85 |
| Context Recall | 0.83 |

> Edit `EVAL_DATASET` in `evaluation/evaluate.py` to replace the generic sample questions with questions about your own documents. The latest scores are exposed by `GET /metrics` and displayed in the Streamlit sidebar.

---

## ⚙️ CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/evaluate.yml`) runs on every push and pull request to `main`:

```mermaid
flowchart LR
    A["Checkout"] --> B["Setup Python 3.11<br/>+ pip cache"]
    B --> C["Install requirements"]
    C --> D["Install Ollama<br/>pull llama3.2:1b"]
    D --> E["Run ingestion"]
    E --> F["Run RAGAs evaluation"]
    F --> G{"faithfulness ≥ 0.70?"}
    G -->|"Yes"| H["Upload latest_scores.json artifact"]
    G -->|"No"| I["Fail pipeline"]
```

| Step | Detail |
|---|---|
| Trigger | `push` and `pull_request` targeting `main` |
| Runtime | Ubuntu, Python 3.11, 20-minute timeout |
| LLM | Lightweight `llama3.2:1b` for fast CI |
| Quality gate | Fails if `faithfulness < 0.70` |
| Artifact | `ragas-scores` containing `evaluation/latest_scores.json` |

This ensures retrieval quality never silently degrades across commits.

---

## 🔮 Roadmap

- [ ] LLM fine-tuning with LoRA/QLoRA on domain-specific documents
- [ ] Multi-document cross-referencing
- [ ] Cloud deployment (GCP Cloud Run)
- [ ] Streaming responses via Server-Sent Events
- [ ] Support for DOCX, CSV, and web URL ingestion
- [ ] Persistent chat history across sessions
- [ ] Expanded automated test suite for agent nodes and retrieval

---

## 👤 Author

**ARIHANT JAIN** — AI Engineer | Generative AI | LLM Systems  
📍 Earth
