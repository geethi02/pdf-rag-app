"""Offline evaluation of the RAG pipeline.

Run:  python -m scripts.evaluate            (writes eval_results.json)

Metrics reported
----------------
retrieval_hit_rate   Did at least one retrieved chunk come from a page that
                     actually contains the answer? (Hit Rate @ k)
keyword_recall       Fraction of expected key terms present in the answer -
                     a cheap, deterministic proxy for answer correctness.
citation_rate        Fraction of answers that carry at least one [p. N] citation.
negative_rejection   For out-of-scope questions, did the system correctly
                     refuse instead of hallucinating?
mean_latency_ms      Wall-clock latency per question (cache disabled).

The gold set below is written against `data/rag_survey.pdf`. Swap it out when
you index a different document.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.graph import NOT_FOUND, run_rag  # noqa: E402

GOLD: list[dict] = [
    {
        "question": "What are the three RAG paradigms described in the survey?",
        "keywords": ["naive", "advanced", "modular"],
        "expected_pages": [1, 2, 3, 4],
    },
    {
        "question": "What are the main drawbacks of Naive RAG?",
        "keywords": ["retrieval", "hallucination", "redundancy"],
        "expected_pages": [3],
    },
    {
        "question": "How does RAG differ from fine-tuning?",
        "keywords": ["external knowledge", "fine-tuning"],
        "expected_pages": [5, 7],
    },
    {
        "question": "Which metrics are used to evaluate retrieval quality?",
        "keywords": ["hit rate", "mrr", "ndcg"],
        "expected_pages": [12, 13, 14],
    },
    {
        "question": "What is HyDE and what problem does it solve?",
        "keywords": ["hypothetical", "embedding"],
        "expected_pages": [9],
    },
    {
        "question": "What is the 'lost in the middle' problem?",
        "keywords": ["middle", "long"],
        "expected_pages": [10],
    },
    {
        "question": "What chunking strategies does the survey discuss?",
        "keywords": ["fixed", "sliding window", "small2big"],
        "expected_pages": [8],
    },
    # Out-of-scope: the correct behaviour is a refusal.
    {
        "question": "What is the population of Kerala?",
        "keywords": [],
        "expected_pages": [],
        "out_of_scope": True,
    },
    {
        "question": "Who won the 2018 FIFA World Cup?",
        "keywords": [],
        "expected_pages": [],
        "out_of_scope": True,
    },
]


def _keyword_recall(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    lowered = answer.lower()
    return sum(1 for kw in keywords if kw.lower() in lowered) / len(keywords)


def _refused(answer: str) -> bool:
    lowered = answer.lower()
    return (
        NOT_FOUND.lower()[:30] in lowered
        or "could not find" in lowered
        or "does not contain" in lowered
    )


def main() -> int:
    rows, in_scope, out_scope = [], [], []

    for case in GOLD:
        started = time.perf_counter()
        state = run_rag(case["question"])
        latency = int((time.perf_counter() - started) * 1000)

        answer = state.get("answer", "")
        pages = [d.metadata.get("page") for d in state.get("documents", [])]
        row = {
            "question": case["question"],
            "answer": answer,
            "retrieved_pages": pages,
            "latency_ms": latency,
            "out_of_scope": case.get("out_of_scope", False),
        }

        if case.get("out_of_scope"):
            row["correctly_refused"] = _refused(answer)
            out_scope.append(row)
        else:
            row["hit"] = bool(set(pages) & set(case["expected_pages"]))
            row["keyword_recall"] = round(_keyword_recall(answer, case["keywords"]), 3)
            row["has_citation"] = bool(re.search(r"\[p\.\s*\d+", answer))
            in_scope.append(row)

        rows.append(row)
        print(f"[{latency:>5} ms] {case['question']}\n   -> {answer[:160]}\n")

    summary = {
        "questions": len(rows),
        "retrieval_hit_rate": round(
            statistics.fmean(r["hit"] for r in in_scope), 3
        ) if in_scope else 0.0,
        "keyword_recall": round(
            statistics.fmean(r["keyword_recall"] for r in in_scope), 3
        ) if in_scope else 0.0,
        "citation_rate": round(
            statistics.fmean(r["has_citation"] for r in in_scope), 3
        ) if in_scope else 0.0,
        "negative_rejection": round(
            statistics.fmean(r["correctly_refused"] for r in out_scope), 3
        ) if out_scope else 0.0,
        "mean_latency_ms": int(statistics.fmean(r["latency_ms"] for r in rows)),
    }

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    Path("eval_results.json").write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2), encoding="utf-8"
    )
    print("\nWrote eval_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
