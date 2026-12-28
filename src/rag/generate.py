"""Local LLM generation, strict refusal prompting, and LLM-as-judge evaluator.

Why an exact refusal string (REFUSAL_STRING):
- Makes refusal detection deterministic in automated evaluation without fuzzy
  heuristics hiding partial hallucinations.
- Setting temperature=0.0 minimizes variance across benchmark runs on CPU.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

import httpx

from rag.models import GenerationResult, RetrievalResult, RetrievedChunk

REFUSAL_STRING = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You are a strict document-grounded question-answering assistant.

RULES:
1. Answer ONLY using facts explicitly stated in the Context below.
2. Do NOT use outside knowledge, do NOT guess, and do NOT extrapolate.
3. If the Context does not contain enough information to answer the question with certainty, respond with the EXACT string:
{REFUSAL_STRING}
4. When you can answer, reply in ONE short sentence (under 20 words) quoting the exact name/code/date/number from the Context and citing [doc_id]."""

JUDGE_SYSTEM_PROMPT = """You are a strict grading judge for a RAG evaluation benchmark.
Compare the Model Answer against the Gold Answer for the given Question.

Rubric:
- Output PASS only if the Model Answer clearly states the same core fact, code, date, name, or number as the Gold Answer without contradicting it.
- Output FAIL if the Model Answer refuses, gives a wrong value, omits the key fact, or hallucinates contradictory information.
- Respond with ONLY one line starting with either "PASS:" or "FAIL:" followed by a short reason (max 15 words)."""


def is_refusal(answer: str) -> bool:
    """Return True if the model emitted the exact refusal string or a clear refusal."""
    normalized = " ".join(answer.strip().lower().split())
    target = REFUSAL_STRING.lower()
    if normalized == target or target in normalized:
        return True
    refusal_patterns = (
        r"^i don'?t know\b",
        r"\bnot (?:mentioned|stated|provided|found) in the (?:provided )?(?:context|documents?)\b",
        r"\bcannot answer (?:this )?(?:question )?based on the (?:provided )?(?:context|documents?)\b",
    )
    return any(re.search(pat, normalized) for pat in refusal_patterns)


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with doc_id headers for grounded generation."""
    blocks = [
        f"[doc_id={chunk.doc_id} | chunk={chunk.chunk_index} | score={chunk.score:.4f}]\n{chunk.text}"
        for chunk in chunks
    ]
    return "\n\n---\n\n".join(blocks)


class OllamaGenerator:
    """Local Ollama /api/chat client for grounded RAG answers and LLM judging."""

    def __init__(
        self,
        ollama_host: str = "http://localhost:11434",
        model: str = "qwen2.5:7b-instruct",
        timeout_s: float = 180.0,
    ) -> None:
        self.ollama_host = ollama_host.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=timeout_s)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> OllamaGenerator:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        num_predict: int = 64,
        num_ctx: int = 2048,
    ) -> str:
        """Send a deterministic (temperature=0) non-streaming chat request to Ollama."""
        url = f"{self.ollama_host}/api/chat"
        response = self._client.post(
            url,
            json={
                "model": self.model,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": num_predict, "num_ctx": num_ctx},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        response.raise_for_status()
        payload = response.json()
        message = payload.get("message", {})
        content = message.get("content", "")
        if not isinstance(content, str):
            raise RuntimeError("Unexpected Ollama /api/chat response format.")
        return content.strip()

    def generate(self, retrieval: RetrievalResult) -> GenerationResult:
        """Generate a grounded answer from retrieved chunks, refusing if empty."""
        t0 = time.perf_counter()
        if not retrieval.chunks:
            gen_ms = (time.perf_counter() - t0) * 1000.0
            return GenerationResult(
                query=retrieval.query,
                user_id=retrieval.user_id,
                answer=REFUSAL_STRING,
                refused=True,
                sources=[],
                retrieved_doc_ids=[],
                retrieval_latency_ms=retrieval.latency_ms,
                generation_latency_ms=gen_ms,
                e2e_latency_ms=retrieval.latency_ms + gen_ms,
            )

        context = format_context(retrieval.chunks)
        user_prompt = f"Context:\n{context}\n\nQuestion: {retrieval.query}\n\nAnswer:"
        answer = self._chat(SYSTEM_PROMPT, user_prompt)
        gen_ms = (time.perf_counter() - t0) * 1000.0

        seen_docs: list[str] = []
        for chunk in retrieval.chunks:
            if chunk.doc_id not in seen_docs:
                seen_docs.append(chunk.doc_id)

        return GenerationResult(
            query=retrieval.query,
            user_id=retrieval.user_id,
            answer=answer,
            refused=is_refusal(answer),
            sources=seen_docs,
            retrieved_doc_ids=seen_docs,
            retrieval_latency_ms=retrieval.latency_ms,
            generation_latency_ms=gen_ms,
            e2e_latency_ms=retrieval.latency_ms + gen_ms,
        )

    def judge_answer(
        self,
        question: str,
        gold_answer: str,
        model_answer: str,
    ) -> tuple[bool, str]:
        """Use local Qwen as a strict rubric judge for semantic answer accuracy."""
        user_prompt = (
            f"Question: {question}\n"
            f"Gold Answer: {gold_answer}\n"
            f"Model Answer: {model_answer}\n"
            "Verdict:"
        )
        verdict = self._chat(JUDGE_SYSTEM_PROMPT, user_prompt, num_predict=24, num_ctx=2048)
        passed = verdict.upper().startswith("PASS")
        return passed, verdict
