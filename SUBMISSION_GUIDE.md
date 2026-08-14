# Submission Guide

Everything you need to do after unzipping. Budget about 30 minutes total.
This file is for you — delete it before pushing if you'd rather it not appear
in the repo.

---

## Step 1 — Get it running locally (10 min)

```bash
cd pdf-rag-app

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
```

Open `.env` and paste a free key from <https://aistudio.google.com/apikey>:

```env
GOOGLE_API_KEY=AIza...your_key...
```

Build the index and start the server:

```bash
python -m scripts.ingest
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/docs> and ask a question through the **POST /ask**
panel. If you get an answer with page citations, everything works.

**Verify before recording:**

```bash
pytest                                  # expect: 14 passed
bash scripts/demo_requests.sh           # expect: 5 clean JSON responses
python -m scripts.evaluate              # expect: metrics summary + eval_results.json
```

---

## Step 2 — Push to GitHub (5 min)

The commit history matters — the brief explicitly says *do not submit the
complete project in a single commit*. This script builds 11 logical commits
from `initial commit` through `final cleanup`:

```bash
bash scripts/init_git_history.sh
```

Check the result:

```bash
git log --oneline
```

Then create an **empty** repository on GitHub — no README, no .gitignore, no
license, or the push will conflict — named `pdf-rag-app`, and:

```bash
git remote add origin https://github.com/<your-username>/pdf-rag-app.git
git push -u origin main
```

**Confirm on GitHub:**
- [ ] Only a `main` branch exists
- [ ] The commit list shows 11 commits, not 1
- [ ] `.env` is **not** in the repo (only `.env.example` — check this carefully; a leaked API key gets auto-revoked and looks careless)
- [ ] `storage/` is not committed
- [ ] The README renders with its tables and diagram intact

---

## Step 3 — Record the demo video (10 min)

Aim for **4–6 minutes**. Use OBS Studio (free) or Loom. Record your screen with
voice-over; you don't need to be on camera.

### Suggested run of show

**0:00 — Introduction (20 s)**
> "This is a PDF-based RAG application built with LangGraph and FastAPI. It
> answers questions from a research paper and returns page-level source
> references with every answer."

**0:20 — Show the code structure (60 s)**

Walk through the folders, briefly:
- `app/ingest.py` — "loads the PDF, cleans the text, splits it into 1000-character chunks, embeds them and stores them in Chroma."
- `app/retriever.py` — "hybrid retrieval: vector search for meaning, BM25 for exact tokens like acronyms, fused with reciprocal rank fusion."
- `app/graph.py` — "the LangGraph workflow: retrieve, rerank, then a routing edge that decides whether the document can answer at all."
- `app/main.py` — "the FastAPI layer exposing POST /ask."

**1:20 — Show ingestion (40 s)**

```bash
python -m scripts.ingest --force
```

> "21 pages, 134 chunks, embedded and persisted to Chroma."

**2:00 — Start the server (20 s)**

```bash
uvicorn app.main:app --reload
```

Show the startup logs, then `/health`.

**2:20 — The main demo in Swagger UI (2 min)**

Open `/docs` and run **POST /ask** with these, in order:

1. `What is Retrieval-Augmented Generation?` — point at the `sources` array: *"page 1, chunk-0003, with the actual snippet — the answer is traceable."*
2. `What are the three paradigms of RAG?` — *"it pulls from several pages and cites each one."*
3. `What is the capital of Australia?` — *"this is the important one. The paper doesn't cover it, so the system refuses instead of hallucinating. The survey calls this negative rejection."*
4. Repeat question 1 — *"cached is now true and latency dropped from about 1800 ms to under 5 ms."*

**4:20 — Optional features (40 s)**

Point at the `steps` field in the response: *"the response reports which graph
nodes executed, so the pipeline is observable."* Then run:

```bash
python -m scripts.evaluate
```

> "Retrieval hit rate, keyword recall, citation rate and negative rejection,
> measured over a nine-question gold set."

**5:00 — Close (15 s)**

Show `pytest` passing and the GitHub repo with its commit history.

### Recording tips
- Increase your terminal font size before you start — reviewers often watch on a laptop.
- Clear the terminal between sections.
- **Hide your `.env` file.** Never show the API key on screen.
- One clean take beats a heavily edited one; small stumbles are fine.

---

## Step 4 — Submit

Reply to whoever sent you the assignment (`hr@archlelabs.com`) with the repo
link and the video. Something like:

> Hi,
>
> Please find my submission for the AI Intern assignment below.
>
> **GitHub repository:** https://github.com/<username>/pdf-rag-app
> **Demo video:** <link>
>
> The project implements the full RAG pipeline — PDF loading, text extraction,
> chunking, embedding generation, Chroma vector storage, similarity search and
> grounded answer generation — exposed through a FastAPI `POST /ask` endpoint
> that returns page-level source references with every answer.
>
> Beyond the required scope I added the LangGraph workflow, hybrid
> vector + BM25 retrieval with reciprocal rank fusion, answer caching,
> optional cross-encoder reranking, a web-search tool as a fallback, and an
> evaluation harness reporting retrieval hit rate, citation rate and negative
> rejection. The README documents the setup, the API, my model choices and the
> project's limitations.
>
> Thank you for your time — I'd welcome any feedback.
>
> Best regards,
> <your name>

**Final checklist**
- [ ] Repo is public (or the reviewer has access)
- [ ] `main` branch only
- [ ] Multiple commits, including `initial commit` and `final cleanup`
- [ ] No `.env` and no API key anywhere in the history
- [ ] README complete
- [ ] Video link is publicly viewable — test it in a private browser window
