#!/usr/bin/env bash
# Quick demo of every endpoint. Start the server first:
#   uvicorn app.main:app --reload
set -euo pipefail

BASE="${BASE:-http://127.0.0.1:8000}"

echo "== health =="
curl -s "$BASE/health" | python -m json.tool

echo
echo "== ask: What is Retrieval-Augmented Generation? =="
curl -s -X POST "$BASE/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Retrieval-Augmented Generation?"}' | python -m json.tool

echo
echo "== ask: three paradigms (top_k=6) =="
curl -s -X POST "$BASE/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the three paradigms of RAG?", "top_k": 6}' | python -m json.tool

echo
echo "== ask: out-of-scope question (should refuse) =="
curl -s -X POST "$BASE/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the capital of Australia?"}' | python -m json.tool

echo
echo "== cache stats (second identical call should be a hit) =="
curl -s -X POST "$BASE/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Retrieval-Augmented Generation?"}' \
  | python -c "import json,sys; d=json.load(sys.stdin); print('cached:', d['cached'], '| latency_ms:', d['latency_ms'])"
curl -s "$BASE/cache/stats" | python -m json.tool
