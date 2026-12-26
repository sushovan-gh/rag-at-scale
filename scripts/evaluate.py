#!/usr/bin/env python3
"""Benchmark RAG retrieval, answer accuracy, refusal accuracy, and latency at scale.

Runs across document scales (100 / 1,000 / 5,000) and chunking strategies
(fixed 512-token vs. semantic), saving real metrics to results/ as CSV + PNG
charts alongside hardware metadata. Never fabricates numbers.

Supports incremental per-question CSV writing and --resume so long CPU-only
runs never lose completed work if interrupted.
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
from dataclasses import asdict, dataclass, fields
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


QUESTION_FIELDNAMES = [f.name for f in fields(QuestionEvalRow)]
SUMMARY_FIELDNAMES = [f.name for f in fields(SummaryRow)]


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


def _opt_int(val: str) -> int | None:
    return int(val) if val not in ("", "None", None) else None


def load_existing_question_rows(csv_path: Path) -> list[QuestionEvalRow]:
    if not csv_path.exists():
        return []
    rows: list[QuestionEvalRow] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append(
                QuestionEvalRow(
                    scale=int(raw["scale"]),
                    strategy=raw["strategy"],
                    question_id=raw["question_id"],
                    answerable=raw["answerable"].lower() == "true",
                    gold_doc_id=raw["gold_doc_id"],
                    gold_answer=raw["gold_answer"],
                    retrieved_doc_ids=raw["retrieved_doc_ids"],
                    recall_at_5=_opt_int(raw["recall_at_5"]),
                    exact_match=_opt_int(raw["exact_match"]),
                    llm_judge_pass=_opt_int(raw["llm_judge_pass"]),
                    llm_judge_reason=raw["llm_judge_reason"],
                    refused=int(raw["refused"]),
                    correct_refusal=_opt_int(raw["correct_refusal"]),
                    hallucinated=_opt_int(raw["hallucinated"]),
                    retrieval_latency_ms=float(raw["retrieval_latency_ms"]),
                    e2e_latency_ms=float(raw["e2e_latency_ms"]),
                    model_answer=raw["model_answer"],
                )
            )
    return rows


def append_question_row(csv_path: Path, row: QuestionEvalRow) -> None:
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=QUESTION_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(asdict(row))
        fh.flush()


def percentile_ms(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), pct))


def summarize_rows(
    *,
    scale: int,
    strategy: str,
    num_chunks: int,
    ingest_time_s: float,
    rows: list[QuestionEvalRow],
) -> SummaryRow:
    recall_hits = [r.recall_at_5 for r in rows if r.answerable and r.recall_at_5 is not None]
    exact_hits = [r.exact_match for r in rows if r.answerable and r.exact_match is not None]
    judge_hits = [r.llm_judge_pass for r in rows if r.answerable and r.llm_judge_pass is not None]
    refusal_hits = [r.correct_refusal for r in rows if not r.answerable and r.correct_refusal is not None]
    ret_lats = [r.retrieval_latency_ms for r in rows]
    e2e_lats = [r.e2e_latency_ms for r in rows]

    recall_at_5 = float(np.mean(recall_hits)) if recall_hits else 0.0
    exact_acc = float(np.mean(exact_hits)) if exact_hits else 0.0
    judge_acc = float(np.mean(judge_hits)) if judge_hits else 0.0
    refusal_acc = float(np.mean(refusal_hits)) if refusal_hits else 0.0
    halluc_rate = 1.0 - refusal_acc if refusal_hits else 0.0

    return SummaryRow(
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
        retrieval_p50_ms=round(percentile_ms(ret_lats, 50), 2),
        retrieval_p95_ms=round(percentile_ms(ret_lats, 95), 2),
        e2e_p50_ms=round(percentile_ms(e2e_lats, 50), 2),
        e2e_p95_ms=round(percentile_ms(e2e_lats, 95), 2),
        hardware=HARDWARE_NOTE,
    )


def evaluate_run(
    *,
    scale: int,
    strategy: ChunkStrategy,
    docs: list[Document],
    qa_pairs: list[dict[str, Any]],
    settings: Settings,
    embedder: OllamaEmbedder,
    generator: OllamaGenerator,
    results_dir: Path,
    skip_llm_judge: bool,
    resume: bool,
) -> tuple[SummaryRow, list[QuestionEvalRow]]:
    """Ingest one (scale, strategy) pair into Qdrant and evaluate Q&A incrementally."""
    collection_name = f"rag_eval_{strategy}_{scale}"
    per_q_path = results_dir / f"per_question_{strategy}_{scale}.csv"
    ingest_meta_path = results_dir / f"ingest_{strategy}_{scale}.json"

    store = QdrantStore(
        url=settings.qdrant_url,
        collection_name=collection_name,
        upsert_batch_size=settings.upsert_batch_size,
    )

    print(f"\n=== Evaluating scale={scale} docs | strategy={strategy} ===", flush=True)

    existing_rows: list[QuestionEvalRow] = []
    completed_ids: set[str] = set()
    if resume and per_q_path.exists():
        existing_rows = load_existing_question_rows(per_q_path)
        completed_ids = {r.question_id for r in existing_rows}
        print(f"Resuming: found {len(existing_rows)}/{len(qa_pairs)} completed questions in {per_q_path.name}", flush=True)
    elif per_q_path.exists():
        per_q_path.unlink()

    collection_ready = (
        resume
        and store.client.collection_exists(collection_name)
        and store.count_points() >= len(docs)
        and ingest_meta_path.exists()
    )
    if collection_ready:
        meta = json.loads(ingest_meta_path.read_text(encoding="utf-8"))
        num_chunks = int(meta["num_chunks"])
        ingest_time_s = float(meta["ingest_time_s"])
        print(f"Reusing existing collection {collection_name} ({num_chunks} chunks, recorded ingest={ingest_time_s:.2f}s)", flush=True)
    else:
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
        ingest_meta_path.write_text(
            json.dumps({"scale": scale, "strategy": strategy, "num_chunks": num_chunks, "ingest_time_s": round(ingest_time_s, 2)}),
            encoding="utf-8",
        )
        print(f"Ingested {len(docs)} docs -> {num_chunks} chunks in {ingest_time_s:.2f}s", flush=True)

    retriever = Retriever(embedder=embedder, store=store, default_top_k=settings.top_k)
    rows: list[QuestionEvalRow] = list(existing_rows)

    for idx, qa in enumerate(qa_pairs, start=1):
        if qa["question_id"] in completed_ids:
            continue

        retrieval = retriever.retrieve(
            query=qa["question"],
            user_id=qa.get("eval_user", "admin"),
            top_k=settings.top_k,
        )
        gen = generator.generate(retrieval)

        if qa["answerable"]:
            gold_doc = str(qa["gold_doc_id"])
            gold_ans = str(qa["gold_answer"])
            hit_recall = int(gold_doc in gen.retrieved_doc_ids[:5])
            hit_exact = int(exact_contains_match(gold_ans, gen.answer))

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

            row = QuestionEvalRow(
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
        else:
            correct_ref = int(gen.refused)
            halluc = int(not gen.refused)
            row = QuestionEvalRow(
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

        rows.append(row)
        append_question_row(per_q_path, row)

        if idx % 5 == 0 or idx == len(qa_pairs):
            print(
                f"  Progress: {len(rows)}/{len(qa_pairs)} "
                f"(last={qa['question_id']} ret={gen.retrieval_latency_ms:.0f}ms e2e={gen.e2e_latency_ms/1000:.1f}s)",
                flush=True,
            )

    summary = summarize_rows(
        scale=scale,
        strategy=strategy,
        num_chunks=num_chunks,
        ingest_time_s=ingest_time_s,
        rows=rows,
    )
    print(
        f"  Done scale={scale} strategy={strategy}: "
        f"Recall@5={summary.recall_at_5*100:.1f}% Exact={summary.answer_accuracy_exact*100:.1f}% "
        f"Judge={summary.answer_accuracy_judge*100:.1f}% Halluc={summary.hallucination_rate*100:.1f}% "
        f"RetP95={summary.retrieval_p95_ms:.1f}ms E2EP95={summary.e2e_p95_ms/1000:.1f}s",
        flush=True,
    )
    return summary, rows


def write_summary_csv(path: Path, rows: list[SummaryRow]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def load_summary_csv(path: Path) -> dict[tuple[int, str], SummaryRow]:
    if not path.exists():
        return {}
    out: dict[tuple[int, str], SummaryRow] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (int(row["scale"]), row["strategy"])
            out[key] = SummaryRow(
                scale=int(row["scale"]),
                strategy=row["strategy"],
                num_chunks=int(row["num_chunks"]),
                ingest_time_s=float(row["ingest_time_s"]),
                num_answerable=int(row["num_answerable"]),
                num_unanswerable=int(row["num_unanswerable"]),
                recall_at_5=float(row["recall_at_5"]),
                answer_accuracy_exact=float(row["answer_accuracy_exact"]),
                answer_accuracy_judge=float(row["answer_accuracy_judge"]),
                refusal_accuracy=float(row["refusal_accuracy"]),
                hallucination_rate=float(row["hallucination_rate"]),
                retrieval_p50_ms=float(row["retrieval_p50_ms"]),
                retrieval_p95_ms=float(row["retrieval_p95_ms"]),
                e2e_p50_ms=float(row["e2e_p50_ms"]),
                e2e_p95_ms=float(row["e2e_p95_ms"]),
                hardware=row["hardware"],
            )
    return out


def plot_charts(summaries: list[SummaryRow], results_dir: Path) -> None:
    """Save Recall/Hallucination and Latency vs. Document Scale PNG charts."""
    if not summaries:
        return

    strategies = sorted({s.strategy for s in summaries})
    colors = {"fixed": "#2563eb", "semantic": "#d97706"}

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
        "--merge-existing",
        action="store_true",
        help="Merge new (scale, strategy) rows into existing results/summary.csv.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing per_question_*.csv rows and Qdrant collections.",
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
    summary_path = args.results_dir / "summary.csv"

    qa_path = args.data_dir / "qa_pairs.jsonl"
    if not qa_path.exists():
        raise FileNotFoundError(f"Missing {qa_path}. Run scripts/generate_dataset.py first.")
    qa_pairs = load_qa_pairs(qa_path, limit=args.limit)

    merged_by_key = load_summary_csv(summary_path) if args.merge_existing else {}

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
                summary, _ = evaluate_run(
                    scale=scale,
                    strategy=strategy,
                    docs=docs,
                    qa_pairs=qa_pairs,
                    settings=settings,
                    embedder=embedder,
                    generator=generator,
                    results_dir=args.results_dir,
                    skip_llm_judge=args.skip_llm_judge,
                    resume=args.resume,
                )
                merged_by_key[(summary.scale, summary.strategy)] = summary
                all_summaries = sorted(merged_by_key.values(), key=lambda r: (r.strategy, r.scale))
                write_summary_csv(summary_path, all_summaries)
                plot_charts(all_summaries, args.results_dir)

    all_summaries = sorted(merged_by_key.values(), key=lambda r: (r.strategy, r.scale))
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_note": HARDWARE_NOTE,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "llm_model": settings.llm_model,
        "embed_model": settings.embed_model,
        "scales": sorted({s.scale for s in all_summaries}),
        "strategies": sorted({s.strategy for s in all_summaries}),
        "question_limit": args.limit,
    }
    (args.results_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print_summary_table(all_summaries)
    print(f"\nSaved CSVs, metadata, and PNG charts to {args.results_dir}", flush=True)


if __name__ == "__main__":
    main()
