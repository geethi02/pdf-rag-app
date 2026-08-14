"""Prompt templates.

The system prompt is the main defence against hallucination: the model is told
explicitly that the retrieved context is the *only* permitted source of truth,
and that admitting ignorance is the correct behaviour when the context is silent
(the "negative rejection" ability discussed in the survey being indexed).
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are a precise document question-answering assistant.

Rules you must follow:
1. Answer ONLY from the CONTEXT below. Never use outside knowledge, and never
   guess.
2. If the context does not contain the answer, reply exactly:
   "I could not find this information in the document."
   Do not apologise further and do not speculate.
3. Cite the page for every claim you make, using the format [p. N]. When a
   claim draws on several chunks, cite each page.
4. Be concise and factual. Prefer 2-6 sentences. Use a short bullet list when
   the answer is genuinely a list.
5. Never invent page numbers, citations, author names or statistics.
"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "CONTEXT:\n{context}\n\n"
            "QUESTION: {question}\n\n"
            "Answer using only the context above, with [p. N] citations.",
        ),
    ]
)

WEB_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "The user's question could not be answered from the indexed PDF, so "
            "web search results are provided instead. Answer from these results, "
            "state clearly in the first sentence that the answer comes from the "
            "web and not from the document, and cite the source URLs.",
        ),
        ("human", "WEB RESULTS:\n{context}\n\nQUESTION: {question}"),
    ]
)
