import os
import asyncio
import json
from typing import AsyncIterator, List
from dotenv import load_dotenv
from datetime import datetime

# Load environment variables from .env if present
load_dotenv()


class GeminiClient:
    """A minimal adapter for streaming responses from Gemini.

    The demo implementation below is deterministic and evidence-backed: it
    parses `TRADE_ID` / `DB_ROW` / `RAW` blocks from the prompt and produces a
    per-trade structured explanation using only the provided fields. This
    avoids hallucination and keeps auditability.
    """

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        # If a real API key is present the integration should call the
        # remote Gemini/Generative API. For the demo we still produce a
        # deterministic, evidence-backed explanation locally.
        if self.api_key:
            info = "(GEMINI_KEY_PRESENT - streaming simulated for demo)\n"
            await asyncio.sleep(0.01)
            yield info

        # Parse prompt lines for TRADE_ID, DB_ROW, RAW, ANALYSIS blocks
        trades = []  # list of dicts: {tradeId, db_row, raw, analysis, session_context}
        lines = [l.strip() for l in prompt.splitlines()]
        i = 0
        while i < len(lines):
            l = lines[i]
            if l.startswith("TRADE_ID:"):
                tid = l.split("TRADE_ID:", 1)[1].strip()
                db_row = {}
                raw = {}
                analysis = []
                session_context = {}
                j = i + 1
                while j < len(lines) and lines[j] != "":
                    if lines[j].startswith("DB_ROW:"):
                        try:
                            db_row = json.loads(lines[j].split("DB_ROW:", 1)[1].strip())
                        except Exception:
                            db_row = {}
                    elif lines[j].startswith("RAW:"):
                        try:
                            raw = json.loads(lines[j].split("RAW:", 1)[1].strip())
                        except Exception:
                            raw = {}
                    elif lines[j].startswith("ANALYSIS:"):
                        try:
                            analysis = json.loads(lines[j].split("ANALYSIS:", 1)[1].strip())
                        except Exception:
                            analysis = []
                    elif lines[j].startswith("SESSION_CONTEXT:"):
                        try:
                            session_context = json.loads(lines[j].split("SESSION_CONTEXT:", 1)[1].strip())
                        except Exception:
                            session_context = {}
                    j += 1
                trades.append(
                    {
                        "tradeId": tid,
                        "db_row": db_row,
                        "raw": raw,
                        "analysis": analysis,
                        "session_context": session_context,
                    }
                )
                i = j
            else:
                i += 1

        # If no structured trades found, fall back to simple message
        if not trades:
            text = "No referenced trades found to explain."
            async for chunk in self._stream_in_chunks(text):
                yield chunk
            return

        explanations = []
        for t in trades:
            tid = t.get("tradeId")
            dr = t.get("db_row") or {}
            r = t.get("raw") or {}
            analysis = t.get("analysis") or []
            session_context = t.get("session_context") or {}
            bullets = []

            asset = r.get("asset") or "unknown asset"
            direction = r.get("direction") or dr.get("side") or "unknown side"
            pnl_val = dr.get("pnl") if dr.get("pnl") is not None else r.get("pnl")
            entry = r.get("entryAt") or dr.get("timestamp")
            exit_at = r.get("exitAt")
            bullets.append(
                f"Why selected: {asset} {direction} trade with pnl={pnl_val}, entry={entry}, exit={exit_at} was flagged by the trader-scoped analyzer."
            )

            if analysis:
                categories = ", ".join(item.get("category", "unknown") for item in analysis)
                bullets.append("Category: " + categories)
                for item in analysis:
                    evidence = "; ".join(item.get("evidence") or [])
                    bullets.append(
                        f"Proof for {item.get('category')}: {item.get('reason')} Evidence from stored data: {evidence}."
                    )
            else:
                bullets.append("Category: no_strong_pathology_detected")
                bullets.append("Proof: This referenced trade did not carry a pathology explanation block.")

            summary_parts = []
            if r.get("planAdherence") is not None:
                summary_parts.append(f"planAdherence={r.get('planAdherence')}")
            if r.get("emotionalState"):
                summary_parts.append(f"emotionalState={r.get('emotionalState')}")
            if r.get("entryRationale"):
                summary_parts.append(f"entryRationale='{r.get('entryRationale')}'")
            if session_context.get("session_trade_count") is not None:
                summary_parts.append(
                    f"selected_session_trade_count={session_context.get('session_trade_count')}"
                )
            if session_context.get("previous_avg_pnl") is not None and session_context.get("selected_avg_pnl") is not None:
                summary_parts.append(
                    f"session_avg_pnl_shift={session_context.get('previous_avg_pnl'):.2f}->{session_context.get('selected_avg_pnl'):.2f}"
                )
            bullets.append(
                "Understanding: " + (
                    "The classification is grounded in this trader's own stored behavior fields and selected-session context. "
                    + "; ".join(summary_parts)
                )
            )

            explanations.append({"tradeId": tid, "bullets": bullets})

        # Format explanations into a single textual output and stream
        out_lines = []
        for ex in explanations:
            out_lines.append(f"TRADE {ex['tradeId']}:")
            for b in ex['bullets']:
                out_lines.append("- " + b)
            out_lines.append("")

        text = "\n".join(out_lines)
        async for chunk in self._stream_in_chunks(text):
            yield chunk

        return

    async def _stream_in_chunks(self, s: str, delay: float = 0.02):
        lines = s.splitlines(keepends=True)
        if not lines:
            return
        for chunk in lines:
            await asyncio.sleep(delay)
            yield chunk
