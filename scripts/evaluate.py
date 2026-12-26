#!/usr/bin/env python3
"""Benchmark RAG retrieval, answer accuracy, refusal accuracy, and latency at scale.

Runs across document scales (100 / 1,000 / 5,000) and chunking strategies
(fixed 512-token vs. semantic), saving real metrics to `results/` as CSV + PNG
charts alongside hardware metadata. Never fabricates numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag.config import ChunkStrategy, Settings, get_settings
from rag.embeddings import OllamaEmbedder
from rag.generate import OllamaGenerator
from rag.ingest.pdf import ingest_documents
from rag.models import Document
from rag.retrieve import Retriever
from rag.store import QdrantStore

HARDWARE_NOTE = "CPU-only (8-core Xeon, 15 GB RAM, no GPU)"


@dataclass
class QuestionEvalRow:
    scale: int
    strategy: str
    question_id: str
    answerable: bool
    gold_doc_id: str
    gold_answer: str
    retrieved_doc_ids: str
    recall_at_5: int | None
    exact_match: int | None
    llm_judge_pass: int | None
    llm_judge_reason: str
    refused: int
    correct_refusal: int | None
    hallucinated: int | None
    retrieval_latency_ms: float
    e2e_latency_ms: float
    model_answer: str


@dataclass
class SummaryRow:
    scale: int
    strategy: str
    num_chunks: int
    ingest_time_s: float
    num_answerable: int
    num_unanswerable: int
    recall_at_5: float
    answer_accuracy_exact: float
    answer_accuracy_judge: float
    refusal_accuracy: float
    hallucination_rate: float
    retrieval_p50_ms: float
    retrieval_p95_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    hardware: str


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace noise for exact/contains match."""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def exact_contains_match(gold_answer: str, model_answer: str) -> bool:
    """Return True if the normalized gold answer appears verbatim in model_answer."""
    gold_norm = normalize_text(gold_answer)
    model_norm = normalize_text(model_answer)
    if not gold_norm:
        return False
    return gold_norm in model_norm


def load_documents(jsonl_path: Path) -> list[Document]:
    docs: list[Document] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = json.loads(line)
            docs.append(
                Document(
                    doc_id=raw["doc_id"],
                    title=raw.get("title", ""),
                    text=raw["text"],
                    owner_id=raw["owner_id"],
                    allowed_users=list(raw["allowed_users"]),
                    source=raw.get("source", ""),
                )
            )
    return docs


def load_qa_pairs(jsonl_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            pairs.append(json.loads(line))
    if limit is not None and limit > 0:
        answerable = [p for p in pairs if p["answerable"]]
        unanswerable = [p for p in pairs if not p["answerable"]]
        n_unans = min(len(unanswerable), max(1, limit // 5))
        n_ans = max(0, limit - n_unans)
        return answerable[:n_ans] + unanswerable[:n_unans]
    return pairs


def percentile_ms(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), pct))


def evaluate_run(
    *,
    scale: int,
    strategy: ChunkStrategy,
    docs: list[Document],
    qa_pairs: list[dict[str, Any]],
    settings: Settings,
    embedder: OllamaEmbedder,
    generator: OllamaGenerator,
    skip_llm_judge: bool,
) -> tuple[SummaryRow, list[QuestionEvalRow]]:
    """Ingest one (scale, strategy) pair into a fresh collection and evaluate Q&A."""
    collection_name = f"rag_eval_{strategy}_{scale}"
    store = QdrantStore(
        url=settings.qdrant_url,
        collection_name=collection_name,
        upsert_batch_size=settings.upsert_batch_size,
    )

    print(f"\n=== Evaluating scale={scale} docs | strategy={strategy} ===")
    t_ingest = time.perf_counter()
    num_chunks = ingest_documents(
        docs,
        embedder=embedder,
        store=store,
        settings=settings,
        strategy=strategy,
        recreate_collection=True,
    )
    ingest_time_s = time.perf_counter() - t_ingest
    print(f"Ingested {len(docs)} docs -> {num_chunks} chunks in {ingest_time_s:.2f}s")

    retriever = Retriever(embedder=embedder, store=store, default_top_k=settings.top_k)

    rows: list[QuestionEvalRow] = []
    retrieval_latencies: list[float] = []
    e2e_latencies: list[float] = []

    recall_hits: list[int] = []
    exact_hits: list[int] = []
    judge_hits: list[int] = []
    refusal_hits: list[int] = []

    for idx, qa in enumerate(qa_pairs, start=1):
        retrieval = retriever.retrieve(
            query=qa["question"],
            user_id=qa.get("eval_user", "admin"),
            top_k=settings.top_k,
        )
        gen = generator.generate(retrieval)

        retrieval_latencies.append(gen.retrieval_latency_ms)
        e2e_latencies.append(gen.e2e_latency_ms)

        if qa["answerable"]:
            gold_doc = str(qa["gold_doc_id"])
            gold_ans = str(qa["gold_answer"])
            hit_recall = int(gold_doc in gen.retrieved_doc_ids[:5])
            hit_exact = int(exact_contains_match(gold_ans, gen.answer))
            recall_hits.append(hit_recall)
            exact_hits.append(hit_exact)

            if skip_llm_judge:
                judge_pass: int | None = None
                judge_reason = "skipped"
            else:
                passed, reason = generator.judge_answer(
                    question=qa["question"],
                    gold_answer=gold_ans,
                    model_answer=gen.answer,
                )
                judge_pass = int(passed)
                judge_reason = reason
                judge_hits.append(judge_pass)

            rows.append(
                QuestionEvalRow(
                    scale=scale,
                    strategy=strategy,
                    question_id=qa["question_id"],
                    answerable=True,
                    gold_doc_id=gold_doc,
                    gold_answer=gold_ans,
                    retrieved_doc_ids=",".join(gen.retrieved_doc_ids),
                    recall_at_5=hit_recall,
                    exact_match=hit_exact,
                    llm_judge_pass=judge_pass,
                    llm_judge_reason=judge_reason,
                    refused=int(gen.refused),
                    correct_refusal=None,
                    hallucinated=None,
                    retrieval_latency_ms=round(gen.retrieval_latency_ms, 2),
                    e2e_latency_ms=round(gen.e2e_latency_ms, 2),
                    model_answer=gen.answer,
                )
            )
        else:
            correct_ref = int(gen.refused)
            halluc = int(not gen.refused)
            refusal_hits.append(correct_ref)
            rows.append(
                QuestionEvalRow(
                    scale=scale,
                    strategy=strategy,
                    question_id=qa["question_id"],
                    answerable=False,
                    gold_doc_id="",
                    gold_answer="",
                    retrieved_doc_ids=",".join(gen.retrieved_doc_ids),
                    recall_at_5=None,
                    exact_match=None,
                    llm_judge_pass=None,
                    llm_judge_reason="n/a (unanswerable)",
                    refused=int(gen.refused),
                    correct_refusal=correct_ref,
                    hallucinated=halluc,
                    retrieval_latency_ms=round(gen.retrieval_latency_ms, 2),
                    e2e_latency_ms=round(gen.e2e_latency_ms, 2),
                    model_answer=gen.answer,
                )
            )

        if idx % 10 == 0 or idx == len(qa_pairs):
            print(f"  Progress: {idx}/{len(qa_pairs)} questions evaluated")

    recall_at_5 = float(np.mean(recall_hits)) if recall_hits else 0.0
    exact_acc = float(np.mean(exact_hits)) if exact_hits else 0.0
    judge_acc = float(np.mean(judge_hits)) if judge_hits else 0.0
    refusal_acc = float(np.mean(refusal_hits)) if refusal_hits else 0.0
    halluc_rate = 1.0 - refusal_acc if refusal_hits else 0.0

    summary = SummaryRow(
        scale=scale,
        strategy=strategy,
        num_chunks=num_chunks,
        ingest_time_s=round(ingest_time_s, 2),
        num_answerable=len(recall_hits),
        num_unanswerable=len(refusal_hits),
        recall_at_5=round(recall_at_5, 4),
        answer_accuracy_exact=round(exact_acc, 4),
        answer_accuracy_judge=round(judge_acc, 4),
        refusal_accuracy=round(refusal_acc, 4),
        hallucination_rate=round(halluc_rate, 4),
        retrieval_p50_ms=round(percentile_ms(retrieval_latencies, 50), 2),
        retrieval_p95_ms=round(percentile_ms(retrieval_latencies, 95), 2),
        e2e_p50_ms=round(percentile_ms(e2e_latencies, 50), 2),
        e2e_p95_ms=round(percentile_ms(e2e_latencies, 95), 2),
        hardware=HARDWARE_NOTE,
    )
    return summary, rows


def write_csv(path: Path, rows: list[Any]) -> None:
    if not rows:
        return
    fieldnames = list(asdict(rows[0]).keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def plot_charts(summaries: list[SummaryRow], results_dir: Path) -> None:
    """Save Recall/Hallucination and Latency vs. Document Scale PNG charts."""
    if not summaries:
        return

    strategies = sorted({s.strategy for s in summaries})
    colors = {"fixed": "#2563eb", "semantic": "#d97706"}

    # Chart 1: Recall@5 and Hallucination Rate vs. Scale
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for strat in strategies:
        subset = sorted([s for s in summaries if s.strategy == strat], key=lambda x: x.scale)
        xs = [s.scale for s in subset]
        axes[0].plot(
            xs,
            [s.recall_at_5 * 100 for s in subset],
            marker="o",
            linewidth=2,
            label=strat,
            color=colors.get(strat, "#334155"),
        )
        axes[1].plot(
            xs,
            [s.hallucination_rate * 100 for s in subset],
            marker="s",
            linewidth=2,
            label=strat,
            color=colors.get(strat, "#334155"),
        )

    axes[0].set_title("Recall@5 vs. Document Scale")
    axes[0].set_xlabel("Documents Indexed")
    axes[0].set_ylabel("Recall@5 (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].set_title("Hallucination Rate on Unanswerable Qs")
    axes[1].set_xlabel("Documents Indexed")
    axes[1].set_ylabel("Hallucination Rate (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle(f"01-rag-at-scale — Quality vs. Scale ({HARDWARE_NOTE})", fontsize=11)
    fig.tight_layout()
    fig.savefig(results_dir / "recall_and_hallucination_vs_scale.png", dpi=150)
    plt.close(fig)

    # Chart 2: Retrieval p95 and End-to-End p95 Latency vs. Scale
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for strat in strategies:
        subset = sorted([s for s in summaries if s.strategy == strat], key=lambda x: x.scale)
        xs = [s.scale for s in subset]
        axes[0].plot(
            xs,
            [s.retrieval_p95_ms for s in subset],
            marker="o",
            linewidth=2,
            label=strat,
            color=colors.get(strat, "#334155"),
        )
        axes[1].plot(
            xs,
            [s.e2e_p95_ms / 1000.0 for s in subset],
            marker="s",
            linewidth=2,
            label=strat,
            color=colors.get(strat, "#334155"),
        )

    axes[0].set_title("Retrieval Latency p95 vs. Scale")
    axes[0].set_xlabel("Documents Indexed")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].set_title("End-to-End Latency p95 vs. Scale")
    axes[1].set_xlabel("Documents Indexed")
    axes[1].set_ylabel("Latency (s)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle(f"01-rag-at-scale — Latency vs. Scale ({HARDWARE_NOTE})", fontsize=11)
    fig.tight_layout()
    fig.savefig(results_dir / "latency_vs_scale.png", dpi=150)
    plt.close(fig)


def print_summary_table(summaries: list[SummaryRow]) -> None:
    print("\n| Documents | Strategy | Chunks | Ingest (s) | Recall@5 | Exact Acc | Judge Acc | Hallucination | Ret p95 (ms) | E2E p95 (ms) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in summaries:
        print(
            f"| {s.scale} | {s.strategy} | {s.num_chunks} | {s.ingest_time_s:.1f} | "
            f"{s.recall_at_5 * 100:.1f}% | {s.answer_accuracy_exact * 100:.1f}% | "
            f"{s.answer_accuracy_judge * 100:.1f}% | {s.hallucination_rate * 100:.1f}% | "
            f"{s.retrieval_p95_ms:.1f} | {s.e2e_p95_ms:.1f} |"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG recall, accuracy, refusal, and latency across scales."
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[100, 1000, 5000],
        help="Document corpus scales to benchmark (default: 100 1000 5000).",
    )
    parser.add_argument(
        "--strategies",
        choices=["fixed", "semantic"],
        nargs="+",
        default=["fixed", "semantic"],
        help="Chunking strategies to compare (default: fixed semantic).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of Q&A pairs for quick smoke runs.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Directory containing docs_<scale>.jsonl and qa_pairs.jsonl.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory where CSVs, metadata JSON, and PNG charts are written.",
    )
    parser.add_argument(
        "--skip-llm-judge",
        action="store_true",
        help="Skip local Qwen LLM-as-judge grading (faster smoke runs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    qa_path = args.data_dir / "qa_pairs.jsonl"
    if not qa_path.exists():
        raise FileNotFoundError(
            f"Missing {qa_path}. Run scripts/generate_dataset.py first."
        )
    qa_pairs = load_qa_pairs(qa_path, limit=args.limit)

    summaries: list[SummaryRow] = []
    with (
        OllamaEmbedder(
            ollama_host=settings.ollama_host,
            model=settings.embed_model,
            batch_size=settings.embed_batch_size,
            timeout_s=settings.http_timeout_s,
        ) as embedder,
        OllamaGenerator(
            ollama_host=settings.ollama_host,
            model=settings.llm_model,
            timeout_s=settings.http_timeout_s,
        ) as generator,
    ):
        for strategy in args.strategies:
            for scale in args.scales:
                corpus_path = args.data_dir / f"docs_{scale}.jsonl"
                if not corpus_path.exists():
                    raise FileNotFoundError(
                        f"Missing {corpus_path}. Run scripts/generate_dataset.py first."
                    )
                docs = load_documents(corpus_path)
                summary, per_q_rows = evaluate_run(
                    scale=scale,
                    strategy=strategy,
                    docs=docs,
                    qa_pairs=qa_pairs,
                    settings=settings,
                    embedder=embedder,
                    generator=generator,
                    skip_llm_judge=args.skip_llm_judge,
                )
                summaries.append(summary)
                write_csv(
                    args.results_dir / f"per_question_{strategy}_{scale}.csv",
                    per_q_rows,
                )

    write_csv(args.results_dir / "summary.csv", summaries)
    plot_charts(summaries, args.results_dir)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_note": HARDWARE_NOTE,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "llm_model": settings.llm_model,
        "embed_model": settings.embed_model,
        "scales": args.scales,
        "strategies": args.strategies,
        "question_limit": args.limit,
    }
    (args.results_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print_summary_table(summaries)
    print(f"\nSaved CSVs, metadata, and PNG charts to {args.results_dir}")


if __name__ == "__main__":
    main()
