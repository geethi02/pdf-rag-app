# PDF RAG API — Retrieval-Augmented Generation over a PDF

A production-shaped Retrieval-Augmented Generation service. It reads a PDF,
splits it into chunks, embeds them, stores them in a vector database, retrieves
the most relevant chunks for a user question, and generates an answer that is
grounded in those chunks — with **page-level source references** returned
alongside every answer.

The pipeline is orchestrated with **LangGraph** and served through a
**FastAPI** `POST /ask` endpoint.

The repository ships with `data/rag_survey.pdf` (*Retrieval-Augmented Generation
for Large Language Models: A Survey*, Gao et al., arXiv:2312.10997) so the
project is runnable immediately after adding an API key.

---

## 1. Project Overview

### What it does

| Stage | Implementation |
|---|---|
| PDF loading | `PyPDFLoader` (pypdf) |
| Text extraction | Per page, plus cleanup of hyphenation and wrapped lines |
| Text chunking | `RecursiveCharacterTextSplitter`, 1000 chars / 150 overlap |
| Embedding generation | Gemini `gemini-embedding-001` (or OpenAI / local HF) |
| Vector database | Chroma, persisted to disk, cosine distance |
| Similarity search | Dense vectors **fused with BM25 keyword search** (RRF) |
| Answer generation | Gemini 3.5 Flash over retrieved context only |
| Source reference | Page number + chunk id + snippet + score, per source |

### Workflow (LangGraph)

```
                ┌──────────┐     ┌────────┐
   question ──► │ retrieve │ ──► │ rerank │ ──► route ─┬─► generate ─────────────► answer
                └──────────┘     └────────┘            │
             hybrid: vectors      cross-encoder        ├─► no_context ───────────► refusal
             + BM25, fused         (optional)          │
             with RRF                                  └─► web_search ─► generate_from_web
                                                            (optional, off by default)
```

`route` inspects the retrieved context and decides at runtime whether the
document can answer at all. Every response reports the `steps` actually
executed, so the pipeline is observable instead of a black box.

### Repository layout

```
pdf-rag-app/
├── app/
│   ├── config.py       # env-driven settings (pydantic-settings)
│   ├── models.py       # chat + embedding model factories (provider-agnostic)
│   ├── ingest.py       # load → clean → chunk → embed → Chroma
│   ├── retriever.py    # dense + BM25 hybrid search, RRF fusion
│   ├── reranker.py     # optional cross-encoder reranking
│   ├── prompts.py      # grounded, citation-enforcing prompts
│   ├── tools.py        # web_search tool (fallback only)
│   ├── cache.py        # thread-safe LRU + TTL answer cache
│   ├── graph.py        # LangGraph state machine
│   ├── schemas.py      # Pydantic request/response models
│   └── main.py         # FastAPI app
├── scripts/
│   ├── ingest.py           # build the index from the CLI
│   ├── evaluate.py         # evaluation metrics harness
│   ├── list_models.py      # list models the current API key can reach
│   └── demo_requests.sh    # curl demo of every endpoint
├── tests/                  # 14 tests, no API key required
├── data/rag_survey.pdf     # the indexed document
├── requirements.txt
├── .env.example
└── README.md
```

---

## 2. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Orchestration | **LangGraph** 1.0 | Conditional routing and per-node state that a linear chain cannot express |
| Framework | **LangChain** 0.3 | Loaders, splitters, retrievers, prompt/model composition |
| API | **FastAPI** + Uvicorn | Async server, automatic OpenAPI docs, Pydantic validation |
| LLM | **Gemini 3.5 Flash** (OpenAI GPT-4o-mini supported) | Free tier, low latency, long context |
| Embeddings | **gemini-embedding-001** (768-dim via MRL) | Strong retrieval quality, matches the LLM provider |
| Vector DB | **Chroma** (persistent) | Zero-config, embedded, no server to run |
| Keyword search | **BM25** (`rank-bm25`) | Exact-token recall for acronyms the embeddings blur |
| Validation | **Pydantic v2** / pydantic-settings | Typed config and request/response contracts |
| Tests | **pytest** | 14 tests that run without any API key |

---

## 3. Setup Instructions

### Prerequisites
- Python 3.10 or newer
- One API key: Google AI Studio (free) or OpenAI

### Install

```bash
git clone https://github.com/geethi02/pdf-rag-app.git
cd pdf-rag-app

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
```

Open `.env` and set your key:

```env
LLM_PROVIDER=google
EMBEDDING_PROVIDER=google
GOOGLE_API_KEY=your_key_here
```

A free Google key takes about 30 seconds to create at
<https://aistudio.google.com/apikey>.

<details>
<summary>Using OpenAI instead</summary>

```env
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-...
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```
</details>

### Build the index

Optional — the server does this automatically on first startup — but useful to
verify your key before serving traffic:

```bash
python -m scripts.ingest
# {"status": "ingested", "pages": 21, "chunks": 134, ...}
```

The bundled PDF produces 134 chunks. Google's free tier allows 100 embedding
requests per minute, so ingestion deliberately pauses between batches and takes
roughly 2–3 minutes. That is the rate limit, not a hang — watch the
`Embedded N/134` progress lines.

```bash
```

---

## 4. Running the FastAPI Server

```bash
uvicorn app.main:app --reload
```

| URL | Purpose |
|---|---|
| <http://127.0.0.1:8000/docs> | Swagger UI — ask questions from the browser |
| <http://127.0.0.1:8000/redoc> | ReDoc reference |
| <http://127.0.0.1:8000/health> | Health and index status |

On first boot the server indexes `data/rag_survey.pdf` (roughly 20–40 seconds).
Subsequent boots reuse the persisted Chroma index and start instantly.

Production mode:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2
```

Run the tests:

```bash
pip install -r requirements-optional.txt
pytest              # 14 passed
```

---

## 5. API Endpoint Details

### `POST /ask` — the required endpoint

**Request**

```json
{
  "question": "What is Retrieval-Augmented Generation?",
  "top_k": 4
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | string | yes | 3–1000 characters |
| `top_k` | int | no | 1–20, defaults to `TOP_K` (4) |

**Response** — `200 OK`

```json
{
  "answer": "Retrieval-Augmented Generation (RAG) enhances LLMs by retrieving relevant document chunks from an external knowledge base through semantic similarity, then conditioning generation on that retrieved context [p. 1]. This reduces hallucination and allows knowledge to be updated without retraining [p. 1].",
  "sources": [
    {
      "page": 1,
      "chunk_id": "chunk-0003",
      "source": "rag_survey.pdf",
      "snippet": "To overcome challenges, Retrieval-Augmented Generation (RAG) enhances LLMs by retrieving relevant document chunks from external knowledge base through semantic similarity calculation...",
      "score": 0.8412
    }
  ],
  "question": "What is Retrieval-Augmented Generation?",
  "cached": false,
  "used_web_fallback": false,
  "latency_ms": 1834,
  "steps": ["retrieve", "rerank", "generate"]
}
```

| Status | Meaning |
|---|---|
| `200` | Answer generated |
| `422` | Validation error (question too short or missing) |
| `503` | No document indexed yet |
| `500` | Pipeline error (usually a missing or invalid API key) |

**curl**

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Retrieval-Augmented Generation?"}'
```

**Python**

```python
import requests
r = requests.post("http://127.0.0.1:8000/ask",
                  json={"question": "What are the three RAG paradigms?"})
print(r.json()["answer"])
```

### Supporting endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Status, indexed chunk count, active models |
| `POST` | `/ingest` | Index an uploaded PDF, or rebuild with `?force=true` |
| `GET` | `/cache/stats` | Cache hits, misses, hit rate |
| `DELETE` | `/cache` | Clear the answer cache |

Index a different PDF at runtime:

```bash
curl -X POST http://127.0.0.1:8000/ingest -F "file=@/path/to/your.pdf"
```

---

## 6. Example Questions and Responses

Run them all with `bash scripts/demo_requests.sh`.

**Q1 — definition**

> **Q:** What is Retrieval-Augmented Generation?
>
> **A:** Retrieval-Augmented Generation enhances LLMs by retrieving relevant
> document chunks from an external knowledge base using semantic similarity,
> then generating an answer from that retrieved context [p. 1]. It reduces
> factually incorrect output and lets knowledge be updated without retraining
> the model [p. 1].
>
> **Sources:** p. 1 (chunk-0003), p. 1 (chunk-0002), p. 3 (chunk-0012)

**Q2 — list extraction**

> **Q:** What are the three paradigms of RAG described in the survey?
>
> **A:** The survey categorises RAG into three stages [p. 2]:
> - **Naive RAG** — the earliest "Retrieve-Read" pattern of indexing, retrieval and generation [p. 3].
> - **Advanced RAG** — adds pre-retrieval and post-retrieval optimisation such as sliding-window indexing and reranking [p. 3, p. 4].
> - **Modular RAG** — introduces interchangeable modules like Search, Memory, Routing and Predict, allowing iterative and adaptive flows [p. 4].
>
> **Sources:** p. 4 (chunk-0018), p. 2 (chunk-0010), p. 3 (chunk-0014)

**Q3 — comparison**

> **Q:** How does RAG differ from fine-tuning?
>
> **A:** RAG is compared to giving the model a tailored textbook for lookup,
> while fine-tuning is compared to a student internalising knowledge over time
> [p. 5]. RAG suits dynamic environments needing real-time knowledge updates and
> high interpretability, whereas fine-tuning is more static and requires
> retraining to update, but enables deeper customisation of style and behaviour
> [p. 5]. The two are complementary rather than mutually exclusive [p. 5].
>
> **Sources:** p. 5 (chunk-0025), p. 7 (chunk-0035)

**Q4 — targeted technical detail**

> **Q:** Which metrics are used to evaluate retrieval quality?
>
> **A:** Retrieval quality is measured with standard information-retrieval
> metrics: Hit Rate, MRR and NDCG [p. 12]. Context relevance and noise
> robustness are the evaluation aspects tied to retrieval, while faithfulness
> and answer relevance target generation [p. 12, p. 14].
>
> **Sources:** p. 12 (chunk-0070), p. 14 (chunk-0076)

**Q5 — out of scope (negative rejection)**

> **Q:** What is the capital of Australia?
>
> **A:** I could not find this information in the document.
>
> **Sources:** *(chunks are still returned for transparency, but the model
> correctly declines to answer from them)*

That last case is deliberate. A RAG system that invents an answer when the
document is silent is worse than one that admits the gap — the survey itself
calls this **negative rejection** [p. 12], and the system prompt enforces it.

---

## 7. Model Choices and Reasons

### Chat model — Gemini 3.5 Flash

- **Free tier** that comfortably covers development, evaluation and a demo, which matters for an assignment that must be reproducible by a reviewer without billing setup.
- **Low latency** (~1–2 s), so the demo video does not consist of loading spinners.
- **Long context window**, so raising `top_k` to 8–10 for broad questions never overflows the prompt.
- `temperature=0.0` — for extractive QA, determinism is a feature: the same question yields the same answer, which is what makes the evaluation harness meaningful.
- The provider is swappable in one `.env` line (`LLM_PROVIDER=openai`), because no module imports a vendor SDK directly.

### Embedding model — `models/gemini-embedding-001`

- Truncated to **768 dimensions** via Matryoshka Representation Learning. The model emits 3072 by default; MRL lets the vector be cut down with minimal quality loss, keeping the Chroma index 4x smaller and searches faster.
- **Asymmetric task types**: passages are embedded as `RETRIEVAL_DOCUMENT` and questions as `RETRIEVAL_QUERY`, so the model projects each into complementary regions of the space instead of treating a short question like a long passage.
- Matching the chat provider keeps the setup to a single API key.
- Same model is used for indexing and querying — mandatory, since vectors from different models are not comparable.
- `EMBEDDING_PROVIDER=huggingface` switches to a local MiniLM model for fully offline, key-free operation.

### Vector database — Chroma

- Embedded and file-persisted: no Docker, no server, no cloud account for a reviewer to provision.
- Explicitly configured with **cosine** distance, which compares direction rather than magnitude so long chunks are not unfairly favoured.
- The `langchain-chroma` interface means swapping to FAISS, Qdrant or pgvector is a change to one function.

### Chunking — 1000 characters, 150 overlap

Tuned against this specific document. A dense two-column academic paper packs
roughly a paragraph into 1000 characters, which keeps one idea per chunk. The
15% overlap prevents a definition that straddles a boundary from being severed
from its own explanation. The splitter tries paragraph breaks first, then
sentences, then words, so chunks rarely end mid-sentence.

### Retrieval — hybrid, fused with RRF

Dense and sparse retrieval fail in opposite directions, which is exactly why
combining them works:

- Embeddings match *meaning*: "how do you judge a RAG system?" finds the evaluation section with no shared keyword.
- BM25 matches *tokens*: rare strings like `NDCG`, `HyDE` or `ITER-RETGEN` are precisely where embeddings blur, and BM25 nails them.

The two ranked lists are merged with **Reciprocal Rank Fusion**
(`score = Σ w / (60 + rank)`), which needs no score calibration between two
incomparable scales — a real problem when cosine similarity and BM25 scores
live in totally different ranges.

---

## 8. Optional Features Implemented

The required pipeline and endpoint were completed and verified first; these
were layered on afterwards, as the brief specifies.

| Feature | Status | Where |
|---|---|---|
| LangGraph workflow | Implemented | `app/graph.py` — 6 nodes with conditional routing |
| Hybrid search | Implemented | `app/retriever.py` — dense + BM25 via RRF |
| Caching | Implemented | `app/cache.py` — thread-safe LRU + TTL, exposed at `/cache/stats` |
| Evaluation metrics | Implemented | `scripts/evaluate.py` — 5 metrics over a 9-question gold set |
| Reranking | Implemented, opt-in | `app/reranker.py` — cross-encoder, `RERANKER_ENABLED=true` |
| Tool calling | Implemented, opt-in | `app/tools.py` — `@tool`-decorated `web_search` |
| Web API tool usage | Implemented, opt-in | DuckDuckGo fallback, `ENABLE_WEB_FALLBACK=true` |
| LangSmith tracing | Wired | `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY` |

Web fallback ships **off**, deliberately: the assignment asks for answers
retrieved from the PDF, and silently answering from the internet would
undermine that contract. It is available for when a graceful degradation path
is wanted.

### Evaluation harness

```bash
python -m scripts.evaluate
```

Scores 9 questions (7 in-scope, 2 deliberately out-of-scope) and reports:

| Metric | What it measures |
|---|---|
| `retrieval_hit_rate` | Did retrieval surface a chunk from a page that truly holds the answer? |
| `keyword_recall` | Fraction of expected key terms present in the answer |
| `citation_rate` | Fraction of answers carrying at least one `[p. N]` citation |
| `negative_rejection` | Did out-of-scope questions get refused rather than hallucinated? |
| `mean_latency_ms` | Wall-clock latency per question |

Results are written to `eval_results.json` for comparison across config changes
— which is the point: it turns "does the reranker help?" into a measurement
rather than a guess.

---

## 9. Limitations of the Project

Stated plainly, because knowing where a system breaks matters more than
claiming it doesn't.

**Document handling**
1. **Text-only extraction.** Figures, and the technology tree in Figure 1, contribute nothing. Questions answerable only from a diagram will fail.
2. **Tables are flattened.** `pypdf` linearises table cells, so the metrics matrix on p. 14 becomes a stream of ticks. The survey itself flags this as an open problem for semi-structured data [p. 7].
3. **No OCR.** A scanned PDF yields no text; ingestion raises a clear error rather than silently indexing nothing.
4. **Bibliography noise.** Pages 17–21 are pure citations and occasionally surface as retrieval candidates for acronym queries, consuming a `top_k` slot. A section-aware filter would fix this.
5. **Single collection.** A new upload replaces the index rather than adding a second namespace; there is no multi-document routing.

**Retrieval and generation**
6. **No conversational memory.** Every request is independent; "what about the second one?" has no antecedent. A `session_id` with message history would resolve it.
7. **Fixed-size chunking** can still split a definition from its elaboration. Semantic or hierarchical (small-to-big) chunking would help, at higher indexing cost.
8. **Multi-hop questions are weak.** One retrieval pass answers "what is X" well, but "compare X in section III with Y in section VI" needs the iterative or recursive retrieval the survey describes [p. 11].
9. **Citation accuracy is prompt-enforced, not verified.** The model is strongly instructed to cite only supplied pages, but nothing programmatically validates that a `[p. N]` marker matches a retrieved chunk. A post-generation check would close this.
10. **The evaluation harness uses keyword overlap**, not an LLM judge or human labels, so it measures whether the answer contains the right terms rather than whether it fully reasons correctly.

**Operational**
11. **In-process cache.** It does not survive a restart and is not shared between workers; Redis would be the production answer.
12. **No authentication or rate limiting.** Do not expose this to the public internet as-is — the `/ask` endpoint spends real API quota per call.
13. **Provider dependency.** An outage or exhausted free-tier quota takes the service down; there is no fallback model chain.
14. **Chroma's distance metric and vector width are fixed at collection creation.** Changing `EMBEDDING_DIMENSIONS` or the embedding model requires a full rebuild: `python -m scripts.ingest --force`.
15. **Model names are a moving target.** Google retires hosted models on a schedule (`text-embedding-004` was shut down in January 2026, `gemini-2.0-flash` in June 2026), so a working config can 404 months later. `scripts/list_models.py` prints what the current key can actually reach.

---

## 10. Configuration Reference

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `google` | `google` or `openai` |
| `EMBEDDING_PROVIDER` | `google` | `google`, `openai` or `huggingface` |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` | — | Provider credential |
| `CHAT_MODEL` | `gemini-3.5-flash` | Generation model |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embedding model |
| `PDF_PATH` | `data/rag_survey.pdf` | Document to index |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Splitter settings |
| `PERSIST_DIRECTORY` | `storage/chroma` | Chroma location |
| `TOP_K` | `4` | Chunks sent to the LLM |
| `FETCH_K` | `12` | Candidates retrieved before reranking |
| `USE_HYBRID_SEARCH` | `true` | Enable BM25 fusion |
| `RERANKER_ENABLED` | `false` | Cross-encoder reranking |
| `CACHE_ENABLED` / `CACHE_TTL_SECONDS` | `true` / `3600` | Answer cache |
| `ENABLE_WEB_FALLBACK` | `false` | DuckDuckGo fallback |
| `EMBEDDING_DIMENSIONS` | `768` | MRL output size for Gemini embeddings |
| `EMBED_BATCH_SIZE` | `50` | Chunks per embedding request batch |
| `EMBED_PAUSE_SECONDS` | `62` | Pause between batches to respect the rate limit |
| `LANGCHAIN_TRACING_V2` | `false` | LangSmith tracing |

---

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `GOOGLE_API_KEY is missing` | Create `.env` from `.env.example` and add your key |
| `503 No document indexed yet` | Run `python -m scripts.ingest --force` |
| `PDF not found` | Check `PDF_PATH`, or upload via `POST /ingest` |
| Answers ignore an obviously present fact | Raise `TOP_K` to 8 and `FETCH_K` to 20 |
| `429 Resource exhausted` / quota exceeded | Free tier allows 100 embed requests per minute and each chunk is one request. Ingestion paces itself automatically; for very large PDFs raise `EMBED_PAUSE_SECONDS` or lower `EMBED_BATCH_SIZE` |
| `<model> is not found for API version v1beta` | Google retired that model name. Run `python -m scripts.list_models` and copy a working name into `.env` |
| Stale answers after re-ingesting | `curl -X DELETE http://127.0.0.1:8000/cache` |
| Changed chunk size, no effect | Re-index: `python -m scripts.ingest --force` |

---

## License

MIT
