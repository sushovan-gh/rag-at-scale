#!/usr/bin/env python3
"""Generate reproducible synthetic datasets (100 / 1,000 / 5,000 docs) and 50 Q&A pairs.

Why pure Python stdlib:
- Zero external dependencies required to generate or verify ground-truth fixtures.
- Deterministic RNG (`--seed 42`) guarantees the exact same 40 needle facts are
  embedded in `doc_0001`..`doc_0040` across all three scales (100, 1k, 5k),
  so Recall@5 and latency shifts are strictly caused by corpus scale — not
  changing questions.
- Also writes a small set of valid sample PDFs using a minimal stdlib PDF 1.4
  writer so the PDF ingestion endpoint can be tested without extra packages.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

SCALES: tuple[int, ...] = (100, 1000, 5000)

COMPANIES: tuple[str, ...] = (
    "Helios Grid",
    "Vespera Transit",
    "Kestrel Labs",
    "Orchid Robotics",
    "Solstice Bio",
    "Cinder Logistics",
    "Mariner Cloud",
    "Trellis Energy",
    "Boreal Photonics",
    "Linden Aerospace",
    "Cobalt Freight",
    "Aurelia Water",
    "Driftwood Rail",
    "Pinnacle Micro",
    "Grove Materials",
    "Saffron Compute",
    "Quarry Systems",
    "Verdant Marine",
    "Opaline Health",
    "Thistle Telemetry",
)

DEPARTMENTS: tuple[str, ...] = (
    "Platform Engineering",
    "Supply Chain Operations",
    "Reliability Engineering",
    "Security Architecture",
    "Field Maintenance",
    "Capacity Planning",
    "Quality Assurance",
    "Firmware Verification",
)

CITIES: tuple[str, ...] = (
    "Portland",
    "Minneapolis",
    "Salt Lake City",
    "Pittsburgh",
    "Raleigh",
    "Albuquerque",
    "Des Moines",
    "Boise",
    "Tacoma",
    "Madison",
)

FILLER_PARAGRAPHS: tuple[str, ...] = (
    (
        "Quarterly operational reviews evaluate regional throughput, preventive "
        "maintenance schedules, and supplier lead times across distributed depots. "
        "Teams track variance against baseline service-level objectives and log "
        "remediation tickets whenever automated telemetry flags drift."
    ),
    (
        "During scheduled firmware rollouts, canary nodes process ten percent of "
        "synthetic traffic for forty-eight hours before wider promotion. Rollback "
        "snapshots are retained in local object storage with checksum validation "
        "prior to cutover."
    ),
    (
        "Procurement audits verify that secondary vendors maintain independent "
        "component stock and documented escalation contacts. Annual tabletop drills "
        "test failover procedures under simulated regional power interruptions."
    ),
    (
        "Engineering handoffs include runbook updates, alert threshold justifications, "
        "and post-incident action items. Reviewers prioritize deterministic builds, "
        "reproducible benchmarks, and clear ownership boundaries across services."
    ),
    (
        "Facility inspectors log ambient temperature ranges, battery health metrics, "
        "and calibration certificates at the end of every shift. Historical archives "
        "are compacted monthly and indexed by site identifier."
    ),
    (
        "Capacity forecasts combine seasonal demand curves with hardware refresh "
        "cycles. Planners reserve headroom for unexpected traffic spikes while "
        "keeping idle compute expenditure within approved departmental budgets."
    ),
)

UNANSWERABLE_QUESTIONS: tuple[str, ...] = (
    "What is the exact launch date of Project Zephyr-99 at Orbital Foundry?",
    "Who served as Chief Cryptographer for Nebula Bank in 2019?",
    "What serial number was assigned to the seventh submarine built by Coral Shipyards?",
    "How many megawatts did the Antarctica Fusion Annex generate in Q3 2024?",
    "What is the emergency override passphrase for the Kronos Vault in Zurich?",
    "Which vendor supplied titanium fasteners for the Lunar Crane Prototype?",
    "What was the final settlement amount in the Meridian Patent Arbitration of 2022?",
    "What temperature threshold triggers shutdown on the Hyperion Maglev Inverter?",
    "Who approved the 2027 relocation budget for the Reykjavik Optical Lab?",
    "What is the API rate limit on the deprecated Atlas-V1 billing gateway?",
)


@dataclass(frozen=True)
class SyntheticDoc:
    doc_id: str
    title: str
    text: str
    owner_id: str
    allowed_users: list[str]
    source: str


@dataclass(frozen=True)
class QAPair:
    question_id: str
    question: str
    answerable: bool
    gold_doc_id: str | None
    gold_answer: str | None
    eval_user: str


def _build_needle_facts(rng: random.Random) -> list[tuple[str, str, str]]:
    """Create 40 unique (fact_sentence, question, gold_answer) tuples.

    Every fact uses a distinct fictional project code and concrete value
    (date, code, budget, metric, or lead name) so exact-match and LLM-judge
    grading are unambiguous.
    """
    first_names = [
        "Nadia", "Devon", "Priya", "Tomas", "Keiko", "Samir", "Claire", "Mateo",
        "Hana", "Owen", "Farah", "Lucas", "Mei", "Victor", "Anika", "Caleb",
        "Sora", "Darius", "Elena", "Rohan",
    ]
    last_names = [
        "Kowalski", "Okafor", "Lindqvist", "Bhatia", "Morales", "Tanaka", "Haddad",
        "Novak", "Chandra", "Alvarez", "Sorensen", "Patel", "Keller", "Ndiaye",
        "Mori", "Silva", "Bauer", "Vargas", "Reyes", "Khoury",
    ]
    protocols = [
        "QUARTZ-4", "AMBER-7", "COBALT-2", "BANYAN-9", "STRATA-5",
        "VERDANT-3", "PYRITE-8", "LOOM-6", "CINDER-1", "SOLAR-11",
    ]

    facts: list[tuple[str, str, str]] = []
    for idx in range(40):
        company = COMPANIES[idx % len(COMPANIES)]
        code = f"PRJ-{1000 + idx * 17}"
        city = CITIES[idx % len(CITIES)]
        lead = f"{first_names[idx % len(first_names)]} {last_names[(idx * 3) % len(last_names)]}"
        kind = idx % 4

        if kind == 0:
            date_str = f"202{3 + (idx % 3)}-{(idx % 12) + 1:02d}-{(idx % 25) + 1:02d}"
            sentence = (
                f"Official record for {company} initiative {code}: the production "
                f"cutover date in {city} was certified as {date_str} under lead {lead}."
            )
            question = f"What was the certified production cutover date for {company} initiative {code}?"
            answer = date_str
        elif kind == 1:
            budget = f"${rng.randint(140, 980)},000"
            sentence = (
                f"Finance memo for {company} program {code}: the approved Phase-2 "
                f"hardware budget is exactly {budget}, managed from the {city} office."
            )
            question = f"What is the approved Phase-2 hardware budget for {company} program {code}?"
            answer = budget
        elif kind == 2:
            proto = protocols[idx % len(protocols)]
            rev = f"{proto}-R{10 + idx}"
            sentence = (
                f"Security baseline for {company} system {code}: all edge gateways "
                f"must enforce firmware protocol {rev} before joining the {city} mesh."
            )
            question = f"Which firmware protocol must edge gateways enforce for {company} system {code}?"
            answer = rev
        else:
            sla_ms = f"{120 + idx * 9} ms"
            sentence = (
                f"Reliability charter for {company} service {code}: the p99 failover "
                f"latency target is {sla_ms}, overseen by incident commander {lead}."
            )
            question = f"What is the p99 failover latency target for {company} service {code}?"
            answer = sla_ms

        facts.append((sentence, question, answer))
    return facts


def _make_filler_body(rng: random.Random, company: str, dept: str, city: str, needle: str | None) -> str:
    """Assemble a multi-paragraph synthetic document (~250-450 words)."""
    chosen = rng.sample(FILLER_PARAGRAPHS, k=4)
    header = (
        f"{company} — {dept} Operational Brief ({city} Region)\n"
        f"Document Classification: Internal Operations Log"
    )
    paragraphs = [header, chosen[0], chosen[1]]
    if needle is not None:
        paragraphs.append(needle)
    paragraphs.extend([chosen[2], chosen[3]])
    return "\n\n".join(paragraphs)


def _acl_for_index(idx: int) -> tuple[str, list[str]]:
    """Assign realistic mixed document-level ACLs across alice, bob, and admin.

    - Docs 0..39 (the 40 gold evaluation docs) are shared with all three users
      (or owned by alice/bob with admin included) so eval runs cleanly as
      `admin` while still exercising varied ownership metadata.
    - Remaining docs include alice-only private docs, bob-only private docs,
      and shared team docs.
    """
    if idx < 40:
        owner = "alice" if idx % 2 == 0 else "bob"
        return owner, ["admin", "alice", "bob"]
    mod = idx % 5
    if mod == 0:
        return "alice", ["admin", "alice"]
    if mod == 1:
        return "bob", ["admin", "bob"]
    if mod == 2:
        return "admin", ["admin"]
    owner = "alice" if mod == 3 else "bob"
    return owner, ["admin", "alice", "bob"]


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_minimal_pdf(path: Path, title: str, body: str) -> None:
    """Write a standards-compliant, text-extractable PDF 1.4 file using stdlib only.

    Why: lets users test `POST /ingest/pdf` and `extract_pdf_text` immediately
    without adding reportlab or fpdf2 to requirements.txt.
    """
    lines: list[str] = [title, ""]
    for paragraph in body.split("\n\n"):
        words = paragraph.split()
        current: list[str] = []
        for word in words:
            if sum(len(w) + 1 for w in current) + len(word) > 85:
                lines.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            lines.append(" ".join(current))
        lines.append("")

    stream_cmds = ["BT", "/F1 10 Tf", "50 750 Td", "14 TL"]
    for idx, line in enumerate(lines[:48]):
        escaped = _escape_pdf_text(line)
        if idx == 0:
            stream_cmds.append(f"({escaped}) Tj")
        else:
            stream_cmds.append(f"T* ({escaped}) Tj")
    stream_cmds.append("ET")
    stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1", errors="replace")

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream\nendobj\n"
        ),
    ]

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(output))
        output.extend(obj)

    xref_pos = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        output.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    output.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    path.write_bytes(bytes(output))


def generate_all(output_dir: Path, seed: int = 42, sample_pdfs: int = 5) -> None:
    """Generate 100 / 1,000 / 5,000 doc corpora, 50 Q&A pairs, and sample PDFs."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = output_dir / "sample_pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    max_scale = max(SCALES)
    needle_facts = _build_needle_facts(rng)

    all_docs: list[SyntheticDoc] = []
    qa_pairs: list[QAPair] = []

    for idx in range(max_scale):
        doc_id = f"doc_{idx + 1:04d}"
        company = COMPANIES[idx % len(COMPANIES)]
        dept = DEPARTMENTS[(idx // len(COMPANIES)) % len(DEPARTMENTS)]
        city = CITIES[(idx * 7) % len(CITIES)]
        owner_id, allowed_users = _acl_for_index(idx)

        needle_sentence: str | None = None
        if idx < len(needle_facts):
            needle_sentence, question, gold_answer = needle_facts[idx]
            qa_pairs.append(
                QAPair(
                    question_id=f"q_{idx + 1:02d}",
                    question=question,
                    answerable=True,
                    gold_doc_id=doc_id,
                    gold_answer=gold_answer,
                    eval_user="admin",
                )
            )

        body = _make_filler_body(rng, company, dept, city, needle_sentence)
        all_docs.append(
            SyntheticDoc(
                doc_id=doc_id,
                title=f"{company} — {dept} Brief #{idx + 1}",
                text=body,
                owner_id=owner_id,
                allowed_users=allowed_users,
                source=f"synthetic/{doc_id}.txt",
            )
        )

    for u_idx, u_question in enumerate(UNANSWERABLE_QUESTIONS, start=len(qa_pairs) + 1):
        qa_pairs.append(
            QAPair(
                question_id=f"q_{u_idx:02d}",
                question=u_question,
                answerable=False,
                gold_doc_id=None,
                gold_answer=None,
                eval_user="admin",
            )
        )

    for scale in SCALES:
        corpus_path = output_dir / f"docs_{scale}.jsonl"
        with corpus_path.open("w", encoding="utf-8") as fh:
            for doc in all_docs[:scale]:
                fh.write(json.dumps(asdict(doc), ensure_ascii=True) + "\n")

    qa_path = output_dir / "qa_pairs.jsonl"
    with qa_path.open("w", encoding="utf-8") as fh:
        for qa in qa_pairs:
            fh.write(json.dumps(asdict(qa), ensure_ascii=True) + "\n")

    for doc in all_docs[:sample_pdfs]:
        write_minimal_pdf(pdf_dir / f"{doc.doc_id}.pdf", doc.title, doc.text)

    print(
        f"Generated datasets in {output_dir}: "
        + ", ".join(f"docs_{s}.jsonl ({s} docs)" for s in SCALES)
        + f", qa_pairs.jsonl ({len(qa_pairs)} pairs: 40 answerable + 10 unanswerable), "
        + f"{sample_pdfs} sample PDFs in {pdf_dir}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate reproducible synthetic RAG scale datasets (100 / 1k / 5k) and 50 Q&A pairs."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Directory where JSONL corpora, Q&A pairs, and sample PDFs are written.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--sample-pdfs",
        type=int,
        default=5,
        help="Number of minimal sample PDFs to generate for PDF ingestion tests.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_all(output_dir=args.output_dir, seed=args.seed, sample_pdfs=args.sample_pdfs)
