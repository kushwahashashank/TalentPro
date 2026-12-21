# TalentPro

**TalentPro** is an end-to-end **Hybrid RAG (Retrieval-Augmented Generation)** talent matching and resume evaluation platform. It ingests resumes (`.pdf`, `.docx`, `.md`, `.txt`), extracts structured candidate metadata, indexes section-aware chunks into **Zilliz Cloud / Milvus** using both dense semantic embeddings and sparse lexical BM25-style vectors, and ranks candidates against job descriptions with progressive filter relaxation and citation-grounded explanations.

---

## Key Features

- **Hybrid Retrieval (Dense + Sparse + RRF):** Combines dense embeddings (`gemini-embedding-001` 1024-dim API by default, or local `Qwen/Qwen3-Embedding-0.6B`) with a technical lexical sparse encoder (`SparseEmbedder`) fused via Reciprocal Rank Fusion (`RRFRanker`).
- **Unified Skill & Synonym Dictionary ([skills.py](src/talent_pro/skills.py)):** Normalizes 255 canonical skills and 680+ aliases across ingestion, JD parsing, Milvus filters, and sparse query expansion (e.g., `React JS` / `ReactJS` / `React.js` → `React`, `k8s` → `Kubernetes`, `Postgres` → `PostgreSQL`, `Golang` → `Go`).
- **Section-Aware Resume Chunking:** Splits resumes into logical sections (`summary`, `skills`, `experience`, `projects`, `education`, `certifications`, etc.) with deterministic chunk IDs and identity deduplication.
- **Progressive Filter Relaxation Ladder:** Starts with strict filtering (`required_skills`, `seniority_level`, `years_experience`, `location`) and progressively relaxes constraints when too few candidates match.
- **Project-Scope Guard ([scope.py](src/talent_pro/rag/scope.py)):** Rejects off-topic or conversational inputs (e.g., `"How are you"`, general trivia, coding tutorials) before retrieval and explains what TalentPro can do.
- **Grounded Explanations & Citations:** Supports Groq, Google Gemini, local Ollama, or deterministic heuristic scoring with exact chunk-level evidence verification.
- **Full Stack:** Includes a Python CLI, a **FastAPI** backend, and a **Next.js** web workspace (`web/`).

---

## Project Structure

```text
talent-pro/
├── configs/
│   ├── settings.yaml              # Embeddings, Zilliz, chunking, and ingestion config
│   └── prompts/                   # System/user prompts for extractor, JD parser, ranker
├── data/
│   ├── raw/resumes/               # Input resumes (.pdf, .docx, .md, .txt)
│   ├── raw/job_descriptions/      # Sample job descriptions for testing
│   ├── processed/                 # --dry-run JSON outputs
│   └── eval/                      # Golden evaluation dataset and benchmark results
├── scripts/
│   ├── setup_zilliz.py            # Create or verify the Zilliz Cloud collection
│   ├── ingest_resumes.py          # Batch or single-file resume ingestion CLI
│   ├── match_candidates.py        # JD-to-candidate matching CLI
│   └── evaluate.py                # Retrieval, skill, stage, and citation evaluation
├── src/talent_pro/
│   ├── api/                       # FastAPI app and routes (/health, /ready, /match, /candidates, /ingest)
│   ├── embeddings/                # Dense (Qwen3) and sparse technical lexical embedders
│   ├── ingestion/                 # Loaders, text cleaner, chunker, LLM/heuristic metadata extractor
│   ├── llm/                       # Groq, Gemini, and Ollama client adapters
│   ├── rag/                       # Scope guard, JD parser, job matcher, citation explainer
│   ├── retrieval/                 # Milvus filter compiler, hybrid search, candidate aggregator
│   ├── vectorstore/               # Zilliz client, collection schema, repository
│   ├── config.py                  # Settings loader (.env + configs/settings.yaml)
│   ├── schemas.py                 # Pydantic API schemas
│   └── skills.py                  # Centralized skill & synonym dictionary
├── tests/unit/                    # Offline unit test suite (pytest)
├── web/                           # Next.js + Tailwind CSS frontend UI
└── pyproject.toml
```

---

## Libraries & Prerequisites

### System Prerequisites
- **Python** `>= 3.10` (tested with Python 3.13)
- **Node.js** `>= 18` and **npm** (for the `web/` Next.js frontend)
- **Zilliz Cloud** serverless/dedicated cluster (or compatible Milvus instance with `SPARSE_FLOAT_VECTOR` support)
- **LLM Provider (optional, recommended):** API key for **Groq** or **Google Gemini**, or a running local **Ollama** instance (defaults to heuristic fallback when unavailable)

### Python Libraries (`pyproject.toml`)
| Library | Purpose |
| --- | --- |
| `fastapi`, `uvicorn`, `python-multipart` | REST API server and file upload handling |
| `pydantic` | Request/response schemas and extracted metadata validation |
| `pymilvus` | Zilliz Cloud / Milvus vector store client and hybrid RRF search |
| `sentence-transformers` *(optional `[local]`)* | Local dense embeddings (`Qwen/Qwen3-Embedding-0.6B`) when `EMBEDDING_PROVIDER=local` |
| `pypdf`, `python-docx` | Resume parsing for `.pdf` and `.docx` files |
| `groq`, `google-genai`, `ollama`, `httpx` | LLM adapters for extraction, JD parsing, scope checks, and ranking |
| `pyyaml`, `python-dotenv` | Configuration loading (`configs/settings.yaml` & `.env`) |
| `pytest` | Unit test runner |

### Frontend Libraries (`web/package.json`)
| Library | Purpose |
| --- | --- |
| `next`, `react`, `react-dom` | Next.js App Router UI |
| `tailwindcss`, `@tailwindcss/turbopack` | Styling |
| `lucide-react` | UI icons |
| `typescript`, `eslint`, `eslint-config-next` | Type checking and linting |

---

## Setup Guide

### 1. Create a Python Environment & Install Dependencies

Using `uv` (recommended, since `uv.lock` is included):
```bash
uv venv
source .venv/bin/activate
uv sync
```

Or using `pip`:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
# Optional: if using local Qwen3 embeddings (EMBEDDING_PROVIDER=local)
# pip install -e ".[local]"
```

### 2. Configure Environment Variables (`.env`)

Create a `.env` file in the project root (or populate from `.env.example`):

```env
# Required: Zilliz Cloud / Milvus connection
ZILLIZ_URI=https://your-cluster-endpoint.serverless.aws-region.cloud.zilliz.com
ZILLIZ_TOKEN=your_zilliz_api_token
ZILLIZ_COLLECTION_NAME=talent_pro_resumes

# Required: Dense Embeddings ("gemini" default | "local" for Qwen3-Embedding-0.6B)
EMBEDDING_PROVIDER=gemini
DENSE_EMBEDDING_MODEL=gemini-embedding-001
DENSE_EMBEDDING_DIM=1024

# Google Gemini (required for EMBEDDING_PROVIDER=gemini and/or LLM_PROVIDER=gemini)
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash

# Optional: Default LLM provider ("groq" | "gemini" | "ollama")
LLM_PROVIDER=groq

# Groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

# Local Ollama (if using provider=ollama)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:4b

# Optional: Allowed frontend origins for CORS
# CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
```

> [!NOTE]
> `EMBEDDING_PROVIDER=gemini` uses Google's `gemini-embedding-001` API at 1024 dimensions with zero local PyTorch RAM overhead. If you switch `EMBEDDING_PROVIDER=local` (`Qwen/Qwen3-Embedding-0.6B`), install the `local` extra (`pip install -e ".[local]"`) and re-ingest resumes (`python scripts/ingest_resumes.py --force`) so stored vectors match the active embedding model.

### 3. Initialize Zilliz Cloud Collection

Create (or verify) the hybrid dense + sparse collection in Zilliz Cloud:
```bash
python scripts/setup_zilliz.py
```

Useful flags:
- `--verify-only` — verify collection schema without modifying anything
- `--recreate` — drop and recreate the collection (destructive)

### 4. Install Frontend Dependencies (`web/`)

```bash
cd web
npm install
```

Optionally create `web/.env.local` if your FastAPI backend runs on a non-default URL:
```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

---

## Usage

### 1. Ingest Resumes

Place resumes (`.pdf`, `.docx`, `.md`, `.txt`) in `data/raw/resumes/` and run:
```bash
python scripts/ingest_resumes.py --input-dir data/raw/resumes
```

Other helpful options:
```bash
# Dry run: parse, extract, and chunk to data/processed/ without calling Zilliz or loading Qwen3
python scripts/ingest_resumes.py --dry-run

# Ingest a single file and force overwrite even if content hash is unchanged
python scripts/ingest_resumes.py --file data/raw/resumes/Aarav_Sharma_React_JS_Resume.pdf --force

# Fast offline metadata extraction without LLM calls
python scripts/ingest_resumes.py --heuristic-only
```

### 2. Match Candidates via CLI

Match against an inline query or a JD file from `data/raw/job_descriptions/`:
```bash
# Using a sample JD file with LLM parsing & grounded ranking
python scripts/match_candidates.py --jd-file data/raw/job_descriptions/01_react_js_frontend.md --top-k 5

# Using an inline search query
python scripts/match_candidates.py --jd "react js developer" --top-k 3

# Fast heuristic-only mode (no LLM calls) with JSON output
python scripts/match_candidates.py --jd "Senior Python FastAPI engineer" --heuristic-only --json

# Relax filters until at least 3 candidates are returned
python scripts/match_candidates.py --jd-file data/raw/job_descriptions/01_react_js_frontend.md --top-k 5 --min-candidates 3
```

### 3. Run the Backend API & Frontend UI

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```bash
source .venv/bin/activate
uvicorn talent_pro.api.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Next.js Frontend (`http://localhost:3000`):**
```bash
cd web
npm run dev
```

#### API Endpoints
- `GET /health` — liveness check and active collection name
- `GET /ready` — Zilliz readiness and indexed chunk count
- `POST /match` — scope check, JD parsing, hybrid matching, and candidate ranking
- `GET /candidates` — list deduplicated indexed candidates and chunk counts
- `DELETE /candidates/{candidate_id}` — remove a candidate from Zilliz
- `POST /ingest` — upload and index a single resume (`.pdf`, `.docx`, `.md`, `.txt`, max 2.5 MB)

---

## Testing & Evaluation

### Run Unit Tests
```bash
pytest tests/unit/test_scope.py tests/unit/test_skills.py tests/unit/test_rag.py tests/unit/test_filters.py tests/unit/test_eval.py tests/unit/test_chunker.py tests/unit/test_aggregator.py
```

### Typecheck Frontend
```bash
cd web && ./node_modules/.bin/tsc --noEmit
```

### Run Golden Dataset Evaluation
```bash
python scripts/evaluate.py --dataset data/eval/golden_dataset.json --top-k 5
```
