"""Offline SQLite telemetry & redacted audit logging for Shop-Floor Copilot."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

from app import config
from app.schemas import TraceRecord

audit_logger = logging.getLogger("shopfloor.audit")
if not audit_logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s")
    )
    audit_logger.addHandler(handler)
    audit_logger.setLevel(logging.INFO)
    audit_logger.propagate = False

_OPENAI_COMPAT_COST_PER_1M_TOKENS = 0.15


def estimate_tokens(text: str) -> int:
    """Estimate token count using a simple ~4 chars/token heuristic."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def estimate_cost(model_used: str, tokens_est: int) -> float:
    """Estimate inference cost in USD (0.0 for local Ollama and gate routes)."""
    if model_used.startswith("openai_compat/") and tokens_est > 0:
        return round((tokens_est / 1_000_000) * _OPENAI_COMPAT_COST_PER_1M_TOKENS, 8)
    return 0.0


def _parse_guardrail_list(raw_value: str) -> list[str]:
    if not raw_value:
        return []
    try:
        parsed = json.loads(raw_value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except Exception:
        pass
    return [part.strip() for part in raw_value.split(",") if part.strip()]


class TelemetryStore:
    """SQLite-backed store for per-request redacted traces."""

    def __init__(self, db_path: Path = config.TELEMETRY_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    route TEXT NOT NULL,
                    query_redacted TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    retrieval_score REAL NOT NULL,
                    guardrail_triggered TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    tokens_est INTEGER NOT NULL,
                    estimated_cost REAL NOT NULL,
                    escalation_needed INTEGER NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_trace(self, record: TraceRecord) -> None:
        """Persist a redacted TraceRecord to SQLite and emit a concise audit log."""
        guardrail_json = json.dumps(record.guardrail_triggered)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO traces (
                    trace_id,
                    timestamp,
                    route,
                    query_redacted,
                    latency_ms,
                    retrieval_score,
                    guardrail_triggered,
                    model_used,
                    prompt_version,
                    tokens_est,
                    estimated_cost,
                    escalation_needed,
                    status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.trace_id,
                    record.timestamp,
                    record.route,
                    record.query_redacted,
                    record.latency_ms,
                    record.retrieval_score,
                    guardrail_json,
                    record.model_used,
                    record.prompt_version,
                    record.tokens_est,
                    record.estimated_cost,
                    1 if record.escalation_needed else 0,
                    record.status,
                ),
            )
            conn.commit()

        audit_logger.info(
            "trace_id=%s route=%s status=%s latency_ms=%.2f model=%s guardrails=%s query=%r",
            record.trace_id,
            record.route,
            record.status,
            record.latency_ms,
            record.model_used,
            guardrail_json,
            record.query_redacted,
        )

    def get_recent_traces(self, limit: int = 20) -> list[TraceRecord]:
        """Return newest-first TraceRecord entries from SQLite."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT
                    trace_id,
                    timestamp,
                    route,
                    query_redacted,
                    latency_ms,
                    retrieval_score,
                    guardrail_triggered,
                    model_used,
                    prompt_version,
                    tokens_est,
                    estimated_cost,
                    escalation_needed,
                    status
                FROM traces
                ORDER BY timestamp DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            TraceRecord(
                trace_id=str(row["trace_id"]),
                timestamp=str(row["timestamp"]),
                route=str(row["route"]),
                query_redacted=str(row["query_redacted"]),
                latency_ms=float(row["latency_ms"]),
                retrieval_score=float(row["retrieval_score"]),
                guardrail_triggered=_parse_guardrail_list(
                    str(row["guardrail_triggered"])
                ),
                model_used=str(row["model_used"]),
                prompt_version=str(row["prompt_version"]),
                tokens_est=int(row["tokens_est"]),
                estimated_cost=float(row["estimated_cost"]),
                escalation_needed=bool(row["escalation_needed"]),
                status=str(row["status"]),
            )
            for row in rows
        ]
