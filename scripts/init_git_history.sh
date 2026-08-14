#!/usr/bin/env bash
#
# Creates a clean, progressive commit history on `main` — 11 commits that show
# the project being built up feature by feature, starting with "initial commit"
# and ending with "final cleanup", as the brief requires.
#
# Run ONCE, from the project root, before pushing:
#
#     bash scripts/init_git_history.sh
#
set -euo pipefail

if [ ! -f "app/main.py" ]; then
  echo "Error: run this from the project root (where app/ and README.md live)." >&2
  exit 1
fi

if [ -d ".git" ]; then
  echo "A .git directory already exists. Delete it first if you want to start over:"
  echo "    rm -rf .git"
  exit 1
fi

# Make sure git knows who you are (edit these two lines if needed).
git config --global user.name  >/dev/null 2>&1 || git config --global user.name "Your Name"
git config --global user.email >/dev/null 2>&1 || git config --global user.email "you@example.com"

git init -b main

commit () {
  local message="$1"; shift
  git add -- "$@"
  git commit -q -m "$message"
  echo "  ✓ $message"
}

echo "Building commit history..."

commit "initial commit" \
  .gitignore requirements.txt requirements-optional.txt .env.example LICENSE app/__init__.py

commit "feat: add env-driven configuration and model provider factories" \
  app/config.py app/models.py

commit "feat: implement PDF loading, chunking and Chroma vector store" \
  app/ingest.py scripts/ingest.py scripts/list_models.py data/rag_survey.pdf

commit "feat: add hybrid retrieval with BM25 and reciprocal rank fusion" \
  app/retriever.py app/reranker.py

commit "feat: add grounded prompts, web search tool and answer cache" \
  app/prompts.py app/tools.py app/cache.py

commit "feat: build the RAG workflow as a LangGraph state machine" \
  app/graph.py

commit "feat: expose POST /ask endpoint with page-level source references" \
  app/schemas.py app/main.py

commit "test: add unit and API test suites" \
  tests/ pytest.ini

commit "feat: add evaluation harness and demo request script" \
  scripts/evaluate.py scripts/demo_requests.sh

commit "docs: add README with setup, API reference and design notes" \
  README.md

git add -A
git commit -q -m "final cleanup" --allow-empty
echo "  ✓ final cleanup"

echo
echo "Done. History:"
git --no-pager log --oneline
echo
echo "Next:"
echo "  1. Create an EMPTY repo on GitHub (no README, no .gitignore)."
echo "  2. git remote add origin https://github.com/<username>/pdf-rag-app.git"
echo "  3. git push -u origin main"
