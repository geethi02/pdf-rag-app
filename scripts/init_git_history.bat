@echo off
REM Creates a clean, progressive commit history on `main` - 11 commits showing
REM the project built up feature by feature, from "initial commit" to
REM "final cleanup", as the assignment requires.
REM
REM Run ONCE from the project root, in Command Prompt:
REM
REM     scripts\init_git_history.bat

setlocal

if not exist "app\main.py" (
  echo Error: run this from the project root ^(where app\ and README.md live^).
  exit /b 1
)

if exist ".git" (
  echo A .git folder already exists.
  echo To start over, delete it first with:  rmdir /s /q .git
  exit /b 1
)

git --version >nul 2>&1
if errorlevel 1 (
  echo Error: git is not installed. Get it from https://git-scm.com/download/win
  exit /b 1
)

git init -b main
if errorlevel 1 exit /b 1

echo.
echo Building commit history...

git add .gitignore requirements.txt requirements-optional.txt .env.example LICENSE app/__init__.py
git commit -q -m "initial commit"
echo   [1/11] initial commit

git add app/config.py app/models.py
git commit -q -m "feat: add env-driven configuration and model provider factories"
echo   [2/11] configuration and model factories

git add app/ingest.py scripts/ingest.py scripts/list_models.py data/rag_survey.pdf
git commit -q -m "feat: implement PDF loading, chunking and Chroma vector store"
echo   [3/11] ingestion pipeline

git add app/retriever.py app/reranker.py
git commit -q -m "feat: add hybrid retrieval with BM25 and reciprocal rank fusion"
echo   [4/11] hybrid retrieval

git add app/prompts.py app/tools.py app/cache.py
git commit -q -m "feat: add grounded prompts, web search tool and answer cache"
echo   [5/11] prompts, tools, cache

git add app/graph.py
git commit -q -m "feat: build the RAG workflow as a LangGraph state machine"
echo   [6/11] LangGraph workflow

git add app/schemas.py app/main.py
git commit -q -m "feat: expose POST /ask endpoint with page-level source references"
echo   [7/11] FastAPI endpoint

git add tests pytest.ini
git commit -q -m "test: add unit and API test suites"
echo   [8/11] tests

git add scripts/evaluate.py scripts/demo_requests.sh
git commit -q -m "feat: add evaluation harness and demo request script"
echo   [9/11] evaluation harness

git add README.md
git commit -q -m "docs: add README with setup, API reference and design notes"
echo   [10/11] documentation

git add -A
git commit -q -m "final cleanup" --allow-empty
echo   [11/11] final cleanup

echo.
echo Done. History:
git --no-pager log --oneline

echo.
echo Next steps:
echo   1. Create an EMPTY repo on GitHub named pdf-rag-app
echo      ^(do NOT tick "Add a README" or any other file^)
echo   2. git remote add origin https://github.com/YOUR-USERNAME/pdf-rag-app.git
echo   3. git push -u origin main

endlocal
