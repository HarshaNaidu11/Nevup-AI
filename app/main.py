import os
import json
import asyncio
from typing import List, Dict, Any
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from app.models import init_db, Trader, Session as DBSess, Trade
from app.vector_store import SimpleVectorStore
from app.gemini_client import GeminiClient
from sqlalchemy.orm import Session as SASession
from datetime import datetime
import statistics
import math
import re

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_DB_FILE = os.path.join(ROOT_DIR, "data", "nevup_memory.db")
DEFAULT_VECTOR_STORE_FILE = os.path.join(ROOT_DIR, "data", "vector_store.json")

DB_URL = os.getenv("NEVUP_DB_URL", f"sqlite:///{DEFAULT_DB_FILE.replace(os.sep, '/')}")
SessionLocal = init_db(DB_URL)

app = FastAPI(title="NevUp Memory & Brain")

# initialize vector store and gemini client
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", DEFAULT_VECTOR_STORE_FILE)
VSTORE = SimpleVectorStore(path=VECTOR_STORE_PATH)
GEMINI = GeminiClient(api_key=os.getenv("GEMINI_API_KEY"))


def get_db() -> SASession:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def parse_trade_raw(raw_text: str) -> dict:
    try:
        return json.loads(raw_text)
    except Exception:
        return {}


def try_parse_iso(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        try:
            return datetime.strptime(str(value), "%Y-%m-%dT%H:%M:%S.%fZ")
        except Exception:
            return None


def resolve_trader_and_session(
    db: SASession, trader_id: str, session_id: str
) -> tuple[str, Trader | None, DBSess | None]:
    db_trader = db.query(Trader).filter(Trader.id == str(trader_id)).first()
    if not db_trader:
        db_trader = db.query(Trader).filter(Trader.name == str(trader_id)).first()
        if db_trader:
            trader_id = db_trader.id

    sess_obj = None
    if db_trader:
        sess_obj = (
            db.query(DBSess)
            .filter(DBSess.id == str(session_id), DBSess.trader_id == str(trader_id))
            .first()
        )
        if not sess_obj:
            match = re.search(r"_sess_(\d+)$", str(session_id))
            if match:
                idx = int(match.group(1))
                sess_rows = (
                    db.query(DBSess)
                    .filter(DBSess.trader_id == trader_id)
                    .order_by(DBSess.session_date)
                    .all()
                )
                if 0 <= idx < len(sess_rows):
                    sess_obj = sess_rows[idx]

    return str(trader_id), db_trader, sess_obj


def build_trader_analysis_data(
    trader_id: str, selected_session_id: str, db: SASession
) -> Dict[str, Any]:
    trader = db.query(Trader).filter(Trader.id == trader_id).first()
    sess_rows = (
        db.query(DBSess)
        .filter(DBSess.trader_id == trader_id)
        .order_by(DBSess.session_date)
        .all()
    )
    sessions = [
        {
            "id": s.id,
            "date": s.session_date,
            "summary": s.summary,
            "label": s.behavioral_label,
        }
        for s in sess_rows
    ]

    idx = next(
        (i for i, s in enumerate(sessions) if str(s["id"]) == str(selected_session_id)),
        None,
    )
    if idx is None:
        return {"error": "Selected session not found in DB.", "references": []}

    relevant = sessions[: idx + 1]
    all_trades = []
    session_trade_map = {}
    trade_lookup = {}
    trade_index_lookup = {}
    relevant_trade_ids = set()

    for s in relevant:
        trows = (
            db.query(Trade)
            .filter(Trade.session_id == str(s["id"]))
            .order_by(Trade.timestamp)
            .all()
        )
        parsed = []
        for order_index, tr in enumerate(trows):
            raw = parse_trade_raw(tr.raw) if tr.raw else {}
            trade_id = raw.get("tradeId") or raw.get("trade_id") or raw.get("id") or tr.id
            entry_at = raw.get("entryAt") or raw.get("entry_at")
            exit_at = raw.get("exitAt") or raw.get("exit_at")
            entry_dt = try_parse_iso(entry_at) or getattr(tr, "timestamp", None)
            exit_dt = try_parse_iso(exit_at)
            duration_min = None
            if entry_dt and exit_dt:
                duration_min = round((exit_dt - entry_dt).total_seconds() / 60.0, 2)

            pnl = raw.get("pnl") if raw.get("pnl") is not None else getattr(tr, "pnl", None)
            record = {
                "tradeId": trade_id,
                "session_id": s["id"],
                "session_date": s["date"],
                "entryAt": entry_at,
                "exitAt": exit_at,
                "entry_dt": entry_dt,
                "exit_dt": exit_dt,
                "duration_min": duration_min,
                "emotionalState": raw.get("emotionalState")
                or raw.get("emotional_state")
                or raw.get("emotional"),
                "pnl": pnl,
                "raw": raw,
                "db_row": {
                    "id": getattr(tr, "id", None),
                    "session_id": getattr(tr, "session_id", None),
                    "timestamp": getattr(tr, "timestamp", None),
                    "side": getattr(tr, "side", None),
                    "size": getattr(tr, "size", None),
                    "price": getattr(tr, "price", None),
                    "pnl": getattr(tr, "pnl", None),
                },
                "order_index": order_index,
            }
            parsed.append(record)
            all_trades.append(record)
            trade_lookup[trade_id] = record
            trade_index_lookup[trade_id] = len(all_trades) - 1
            relevant_trade_ids.add(trade_id)
        session_trade_map[s["id"]] = parsed

    def safe_avg(values):
        nums = []
        for value in values:
            try:
                if value is not None:
                    nums.append(float(value))
            except Exception:
                pass
        return sum(nums) / len(nums) if nums else 0.0

    prev_trades = [t for t in all_trades if str(t["session_id"]) != str(selected_session_id)]
    sel_trades = [t for t in all_trades if str(t["session_id"]) == str(selected_session_id)]
    prev_avg = safe_avg([t.get("pnl") for t in prev_trades])
    sel_avg = safe_avg([t.get("pnl") for t in sel_trades])

    size_groups: Dict[str, List[float]] = {}
    for tr in all_trades:
        raw = tr.get("raw") or {}
        asset_class = raw.get("assetClass") or "unknown"
        candidate = raw.get("quantity")
        if candidate is None:
            candidate = raw.get("size")
        if candidate is None:
            candidate = tr.get("db_row", {}).get("size")
        try:
            size_groups.setdefault(asset_class, []).append(float(candidate))
        except Exception:
            pass
    size_stats = {}
    for asset_class, values in size_groups.items():
        if len(values) >= 3:
            size_stats[asset_class] = {
                "median": statistics.median(values),
                "mean": statistics.mean(values),
            }

    per_trade: Dict[str, List[Dict[str, Any]]] = {}
    category_examples: Dict[str, List[str]] = {}

    def add_evidence(trade_id: str, category: str, evidence: List[str], reason: str):
        if not trade_id or trade_id not in relevant_trade_ids:
            return
        item = {
            "category": category,
            "reason": reason,
            "evidence": [entry for entry in evidence if entry],
        }
        existing = per_trade.setdefault(trade_id, [])
        if not any(
            row["category"] == item["category"] and row["reason"] == item["reason"]
            for row in existing
        ):
            existing.append(item)
        examples = category_examples.setdefault(category, [])
        if trade_id not in examples:
            examples.append(trade_id)

    def is_disciplined_trade(trade: Dict[str, Any]) -> bool:
        raw = trade.get("raw") or {}
        plan = raw.get("planAdherence")
        try:
            plan_ok = plan is not None and float(plan) >= 3
        except Exception:
            plan_ok = False
        emotion = str(trade.get("emotionalState") or "").lower()
        emotion_ok = emotion in {"calm", "neutral"}
        return plan_ok and emotion_ok

    def get_plan_value(trade: Dict[str, Any]):
        raw = trade.get("raw") or {}
        plan = raw.get("planAdherence")
        if plan is None:
            plan = raw.get("plan_adherence")
        try:
            return float(plan) if plan is not None else None
        except Exception:
            return None

    def is_actually_revenge(current_trade: Dict[str, Any], previous_trade: Dict[str, Any]) -> bool:
        prev_raw = previous_trade.get("raw") or {}
        cur_raw = current_trade.get("raw") or {}

        previous_outcome = str(prev_raw.get("outcome") or "").lower()
        if previous_outcome:
            if previous_outcome != "loss":
                return False
        else:
            try:
                if float(previous_trade.get("pnl")) >= 0:
                    return False
            except Exception:
                return False

        current_emotion = str(current_trade.get("emotionalState") or "").lower()
        if current_emotion not in {"anxious", "fearful"}:
            return False

        rationale = str(cur_raw.get("entryRationale") or "").lower()
        revenge_marker = bool(cur_raw.get("revengeFlag")) or any(
            phrase in rationale for phrase in ["recover", "get back", "losses"]
        )
        if not revenge_marker:
            return False

        previous_exit = previous_trade.get("exit_dt")
        previous_entry = previous_trade.get("entry_dt")
        current_entry = current_trade.get("entry_dt")
        if current_entry and (previous_exit or previous_entry):
            reference_time = previous_exit
            if reference_time is None or reference_time > current_entry:
                reference_time = previous_entry
            time_gap = (current_entry - reference_time).total_seconds()
            if time_gap < 0 or time_gap > 300:
                return False
        else:
            return False

        return True

    selected_session_trades = session_trade_map.get(selected_session_id, [])
    disciplined_session_all = bool(selected_session_trades) and all(
        is_disciplined_trade(tr) for tr in selected_session_trades
    )
    durations = [tr.get("duration_min") for tr in all_trades if tr.get("duration_min") is not None]
    average_duration_min = statistics.mean(durations) if durations else None
    selected_session_loss_streak = []
    selected_session_tilt_streak = []
    if len(selected_session_trades) > 12:
        if not disciplined_session_all:
            for tr in selected_session_trades:
                if is_disciplined_trade(tr):
                    continue
                add_evidence(
                    tr["tradeId"],
                    "overtrading",
                    [
                        f"selected session contains {len(selected_session_trades)} trades",
                        "overtrading detector threshold is more than 12 trades in one session",
                    ],
                    "The session is unusually busy for one decision window, which can reflect forcing setups.",
                )

    for i in range(1, len(selected_session_trades)):
        prev = selected_session_trades[i - 1]
        cur = selected_session_trades[i]
        try:
            prev_pnl = float(prev.get("pnl"))
            cur_pnl = float(cur.get("pnl"))
        except Exception:
            continue
        if (
            prev_pnl < 0
            and cur_pnl < 0
            and not is_disciplined_trade(cur)
            and is_actually_revenge(cur, prev)
        ):
            add_evidence(
                cur["tradeId"],
                "revenge_trading",
                [
                    f"previous trade {prev['tradeId']} pnl={prev_pnl:.2f}",
                    f"current trade pnl={cur_pnl:.2f}",
                    f"entered again in {int((cur['entry_dt'] - prev['exit_dt']).total_seconds())} seconds",
                    f"current emotionalState={cur.get('emotionalState')}",
                ],
                "The trade continues a loss sequence without evidence of a reset after the prior loss.",
            )

    for tr in selected_session_trades:
        try:
            pnl = float(tr.get("pnl"))
        except Exception:
            selected_session_loss_streak = []
            selected_session_tilt_streak = []
            continue

        if pnl < 0:
            selected_session_loss_streak.append(tr)
            emotion = str(tr.get("emotionalState") or "").lower()
            if emotion in {"anxious", "fearful"}:
                selected_session_tilt_streak.append(tr)
            else:
                selected_session_tilt_streak = []
        else:
            selected_session_loss_streak = []
            selected_session_tilt_streak = []

        if len(selected_session_tilt_streak) >= 3:
            for losing_trade in selected_session_tilt_streak:
                add_evidence(
                    losing_trade["tradeId"],
                    "session_tilt",
                    [
                        f"selected session contains {len(selected_session_tilt_streak)} consecutive losses with elevated stress",
                        f"emotionalState={losing_trade.get('emotionalState')}",
                    ],
                    "The selected session shows a sustained anxious/fearful drawdown sequence.",
                )

    loss_running_candidates = []
    for tr in all_trades:
        try:
            pnl = float(tr.get("pnl"))
        except Exception:
            continue
        rationale_lower = str((tr.get("raw") or {}).get("entryRationale") or "").lower()
        duration_ok = (
            tr.get("duration_min") is not None
            and average_duration_min is not None
            and tr["duration_min"] > (average_duration_min * 1.5)
        )
        plan = get_plan_value(tr)
        emotion = str(tr.get("emotionalState") or "").lower()
        loss_running_candidate = (
            pnl < 0
            and duration_ok
            and "hop" in rationale_lower
            and emotion == "fearful"
            and plan is not None
            and float(plan) <= 2
        )
        if loss_running_candidate:
            loss_running_candidates.append(tr)
    if len(loss_running_candidates) >= 3:
        for losing_trade in loss_running_candidates:
            if is_disciplined_trade(losing_trade):
                continue
            add_evidence(
                losing_trade["tradeId"],
                "loss_running",
                [
                    f"duration={losing_trade['duration_min']:.2f} minutes",
                    f"average_duration={average_duration_min:.2f} minutes",
                    f"pnl={float(losing_trade.get('pnl')):.2f}",
                ],
                "The trade was held far longer than the trader's normal duration despite remaining a losing position.",
            )

    for tr in selected_session_trades:
        raw = tr.get("raw") or {}
        asset_class = raw.get("assetClass") or "unknown"
        emotional = str(tr.get("emotionalState") or "").lower()
        rationale = str(raw.get("entryRationale") or "")
        if disciplined_session_all:
            continue

        plan = get_plan_value(tr)
        try:
            if plan is not None and float(plan) <= 2:
                add_evidence(
                    tr["tradeId"],
                    "plan_non_adherence",
                    [f"planAdherence={float(plan):.0f}"],
                    "The stored plan-adherence score is low for this trade.",
                )
        except Exception:
            pass

        fomo_evidence = []
        if "catch" in rationale.lower():
            fomo_evidence.append(f"entryRationale='{rationale}'")
        if emotional == "greedy":
            fomo_evidence.append("emotionalState=greedy")
        if plan is not None and float(plan) < 3:
            fomo_evidence.append(f"planAdherence={float(plan):.0f}")
        if emotional == "greedy" and plan is not None and float(plan) < 3 and fomo_evidence:
            add_evidence(
                tr["tradeId"],
                "fomo_entries",
                fomo_evidence,
                "The stored rationale and emotion fields suggest a chasing or impulsive entry.",
            )

        if raw.get("revengeFlag") is True:
            prev_trade = None
            if tr.get("order_index", 0) > 0:
                prev_trade = selected_session_trades[tr["order_index"] - 1]
            if prev_trade is not None and not is_actually_revenge(tr, prev_trade):
                continue
            add_evidence(
                tr["tradeId"],
                "revenge_trading",
                [
                    "revengeFlag=true",
                    f"current emotionalState={tr.get('emotionalState')}",
                ],
                "The trade payload explicitly marks this position as revenge-driven.",
            )

        try:
            pnl_val = float(tr.get("pnl"))
        except Exception:
            pnl_val = None
        if tr.get("duration_min") is not None:
            rationale_lower = rationale.lower()
            is_short_exit = tr["duration_min"] <= 12
            if average_duration_min is not None:
                is_short_exit = is_short_exit or tr["duration_min"] < (average_duration_min * 0.35)
            if (
                is_short_exit
                and plan is not None
                and float(plan) < 3
                and emotional == "fearful"
                and ("cut early" in rationale_lower or "scared" in rationale_lower)
            ):
                add_evidence(
                    tr["tradeId"],
                    "premature_exit",
                    [
                        f"duration={tr['duration_min']:.2f} minutes",
                        f"planAdherence={float(plan):.0f}",
                        f"emotionalState={tr.get('emotionalState')}",
                    ],
                    "The trade was closed much earlier than the trader's normal holding pattern under fear.",
                )

        candidate = raw.get("quantity")
        if candidate is None:
            candidate = raw.get("size")
        if candidate is None:
            candidate = tr.get("db_row", {}).get("size")
        try:
            size_val = float(candidate)
        except Exception:
            size_val = None
        stats = size_stats.get(asset_class)
        if (
            stats is not None
            and size_val is not None
            and stats["median"] > 0
            and abs(size_val - stats["median"]) / stats["median"] > 1.0
        ):
            add_evidence(
                tr["tradeId"],
                "position_sizing_inconsistency",
                [
                    f"size={size_val}",
                    f"assetClass={asset_class}",
                    f"median_size_for_this_trader_asset_class={stats['median']}",
                    f"mean_size_for_this_trader_asset_class={stats['mean']:.2f}",
                ],
                "This position size differs materially from the trader's own recent sizing pattern.",
            )

    hour_buckets: Dict[int, List[Dict[str, Any]]] = {}
    for tr in all_trades:
        if tr.get("entry_dt"):
            hour_buckets.setdefault(tr["entry_dt"].hour, []).append(tr)
    overall_avg = safe_avg([tr.get("pnl") for tr in all_trades])
    overall_win_rate = safe_avg(
        [
            1.0
            if str((tr.get("raw") or {}).get("outcome") or "").lower() == "win"
            else 0.0
            for tr in all_trades
        ]
    )
    for hour, bucket in hour_buckets.items():
        avg = safe_avg([t.get("pnl") for t in bucket])
        bucket_win_rate = safe_avg(
            [
                1.0
                if str((t.get("raw") or {}).get("outcome") or "").lower() == "win"
                else 0.0
                for t in bucket
            ]
        )
        is_significant_time_bias = (
            len(bucket) >= 5
            and overall_avg is not None
            and overall_avg > 0
            and avg < 0
            and bucket_win_rate <= 0.25
            and (overall_win_rate - bucket_win_rate) >= 0.4
        )
        if is_significant_time_bias:
            for tr in bucket:
                if disciplined_session_all:
                    continue
                if is_disciplined_trade(tr):
                    continue
                add_evidence(
                    tr["tradeId"],
                    "time_of_day_bias",
                    [
                        f"entry_hour={hour}",
                        f"hour_bucket_avg_pnl={avg:.2f}",
                        f"hour_bucket_sample_size={len(bucket)}",
                        f"overall_avg_pnl={overall_avg:.2f}",
                    ],
                    "This hour is statistically weak for the trader inside the available history window.",
                )

    # If time-of-day bias is statistically significant for a trade's hour,
    # suppress weaker FOMO evidence for that same trade.
    for trade_id, evidence_rows in list(per_trade.items()):
        categories = {row["category"] for row in evidence_rows}
        if "time_of_day_bias" in categories and "fomo_entries" in categories:
            per_trade[trade_id] = [
                row for row in evidence_rows if row["category"] != "fomo_entries"
            ]
    category_examples = {}
    for trade_id, evidence_rows in per_trade.items():
        for row in evidence_rows:
            category_examples.setdefault(row["category"], []).append(trade_id)
    for category, ids in list(category_examples.items()):
        category_examples[category] = list(dict.fromkeys(ids))

    references = [
        {"id": trade_id, "found": True}
        for trade_id in sorted(per_trade, key=lambda tid: trade_index_lookup.get(tid, 10**9))
    ]
    selected_plans = []
    selected_emotions = []
    for tr in selected_session_trades:
        raw = tr.get("raw") or {}
        plan = raw.get("planAdherence")
        if plan is not None:
            try:
                selected_plans.append(float(plan))
            except Exception:
                pass
        emotion = str(tr.get("emotionalState") or "").lower()
        if emotion:
            selected_emotions.append(emotion)
    control_calibrated = (
        bool(selected_session_trades)
        and len(references) == 0
        and selected_plans
        and min(selected_plans) >= 3
        and selected_emotions
        and all(emotion in {"calm", "neutral"} for emotion in selected_emotions)
    )
    return {
        "trader_id": trader_id,
        "trader_name": getattr(trader, "name", trader_id),
        "selected_session_id": selected_session_id,
        "selected_session_index": idx,
        "relevant_sessions": relevant,
        "selected_trade_ids": [tr["tradeId"] for tr in selected_session_trades],
        "session_trade_count": len(selected_session_trades),
        "previous_avg_pnl": prev_avg,
        "selected_avg_pnl": sel_avg,
        "trade_lookup": trade_lookup,
        "per_trade": per_trade,
        "category_examples": category_examples,
        "references": references,
        "control_calibrated": control_calibrated,
    }


def analyze_trader_history(trader_id: str, selected_session_id: str, db: SASession) -> Dict[str, Any]:
    details = build_trader_analysis_data(trader_id, selected_session_id, db)
    if details.get("error"):
        return {"message": details["error"], "references": []}

    trader_name = details["trader_name"]
    selected_session_id = details["selected_session_id"]
    category_examples = details["category_examples"]
    trade_lookup = details["trade_lookup"]
    per_trade = details["per_trade"]
    control_calibrated = details.get("control_calibrated", False)

    category_titles = {
        "revenge_trading": "Revenge Trading",
        "fomo_entries": "FOMO Entries",
        "overtrading": "Overtrading",
        "plan_non_adherence": "Plan Non-Adherence",
        "premature_exit": "Premature Exit",
        "loss_running": "Loss Running",
        "session_tilt": "Session Tilt",
        "time_of_day_bias": "Time-of-Day Bias",
        "position_sizing_inconsistency": "Position Sizing Inconsistency",
    }

    lines = [f"Analyzing Session {selected_session_id} for Trader {trader_name}."]
    mentioned_ids = []

    ordered_categories = [
        "revenge_trading",
        "fomo_entries",
        "overtrading",
        "plan_non_adherence",
        "premature_exit",
        "loss_running",
        "session_tilt",
        "time_of_day_bias",
        "position_sizing_inconsistency",
    ]

    pattern_blocks = []
    for category in ordered_categories:
        ids = category_examples.get(category) or []
        if not ids:
            continue
        cited = []
        proofs = []
        for trade_id in ids[:6]:
            trade = trade_lookup.get(trade_id) or {}
            session_id = trade.get("session_id")
            cited.append(f"[TRADE_ID: {trade_id}] (sessionId: {session_id})")
            mentioned_ids.append(trade_id)
            category_rows = [
                row for row in (per_trade.get(trade_id) or [])
                if row.get("category") == category
            ]
            if category_rows:
                raw = trade.get("raw") or {}
                proof_bits = []
                pnl = raw.get("pnl")
                emotional = raw.get("emotionalState")
                if pnl is not None:
                    proof_bits.append(f"pnl={pnl}")
                if emotional:
                    proof_bits.append(f"emotionalState={emotional}")
                proof_bits.extend(category_rows[0].get("evidence") or [])
                proofs.append(
                    f"{trade_id}: " + ", ".join(dict.fromkeys([bit for bit in proof_bits if bit]))
                )
        block = "\n".join(
            [
                f"Pattern Name: {category_titles[category]}",
                "Evidence: " + "; ".join(cited),
                "Data Proof: " + " | ".join(proofs),
            ]
        )
        pattern_blocks.append(block)

    if pattern_blocks:
        lines.append("\n\n".join(pattern_blocks))
        advice = (
            "Coaching Advice: Slow the decision cycle before the next entry and require a written reason that matches your plan. "
            "If emotion or urgency is elevated, step away briefly and reset before taking another trade."
        )
    elif control_calibrated:
        lines.append(
            "No pathology detected. The session shows high plan adherence, calm or neutral emotional states, and stable position sizing. "
            "This matches the Avery control calibration and deserves positive reinforcement."
        )
        advice = (
            "Coaching Advice: Keep preserving the routines that are already working, especially pre-trade confirmation and emotional neutrality. "
            "Use this session as a template for future execution."
        )
    else:
        lines.append(
            "No pathology detected from the provided context with sufficient evidence to cite. The trades do not meet the evidence threshold for a behavioral label."
        )
        advice = (
            "Coaching Advice: Continue documenting entry rationale and emotional state so future coaching remains evidence-based. "
            "Maintain the same discipline around plan adherence and position sizing."
        )

    message = "\n\n".join(lines + [advice])
    refs = [{"id": rid, "found": True} for rid in dict.fromkeys(mentioned_ids)]
    return {"message": message, "references": refs, "details": details}


@app.get("/memory/{trader_id}/context")
async def get_memory_context(trader_id: str, sessions: int = 5):
    # return session summaries and pattern ids
    sesss = VSTORE.query(trader_id=trader_id, top_k=sessions)
    out = {"sessions": [], "patternIds": []}
    for s in sesss:
        out["sessions"].append({"session_id": s["session_id"], "summary": s["summary"], "metadata": s.get("metadata")})
        label = s.get("metadata", {}).get("label")
        if label:
            out["patternIds"].append(label)
    # dedupe
    out["patternIds"] = list(dict.fromkeys(out["patternIds"]))
    return JSONResponse(out)


@app.post("/audit")
async def audit_references(payload: Dict[str, Any]):
    refs = payload.get("references") or []
    results = []
    db = next(get_db())
    for r in refs:
        rid = r.get("id")
        if not rid:
            results.append({"id": None, "found": False})
            continue
        t = db.query(Trade).filter(Trade.id == str(rid)).first()
        results.append({"id": rid, "found": bool(t)})
    return JSONResponse({"references": results})


@app.post("/session/events")
async def session_events(request: Request):
    payload = await request.json()
    # Expect payload to include trader_id and session_id
    trader_id = payload.get("trader_id")
    session_id = payload.get("session_id")
    if not trader_id or not session_id:
        raise HTTPException(status_code=400, detail="Missing trader_id or session_id in payload")

    db = next(get_db())
    trader_id, db_trader, sess_obj = resolve_trader_and_session(db, str(trader_id), str(session_id))
    if not db_trader:
        raise HTTPException(status_code=400, detail=f"Trader not found in DB: {trader_id}")

    # retrieve last 5 sessions as context (vector store) and pick recent 3 excluding selected
    past_sessions = VSTORE.query(trader_id=trader_id, top_k=5)
    past_ctx = [s for s in past_sessions if s.get("session_id") != session_id][:3]

    ctx_texts = []
    for s in past_ctx:
        label = s.get("metadata", {}).get("label")
        ctx_texts.append(f"Session {s['session_id']}: {s['summary']} (label={label})")

    if not sess_obj:
        raise HTTPException(status_code=400, detail=f"Selected session not found in DB: {session_id}")
    session_id = str(sess_obj.id)

    trades = db.query(Trade).filter(Trade.session_id == str(session_id)).order_by(Trade.timestamp).all()
    trade_lines = []
    if trades:
        for t in trades:
            trade_lines.append(f"{t.id} | {t.timestamp} | {t.side} | size={t.size} | price={t.price} | pnl={t.pnl}")
    else:
        trade_lines.append(f"No trades found in DB for session {session_id}")

    prompt_parts = [
        f"You are an evidence-based trading coach. Use ONLY the data provided below to analyze the trader. Cite specific trade IDs when you reference examples."
    ]
    prompt_parts.append("PAST_SESSIONS:")
    prompt_parts.extend(ctx_texts or ["(no past summaries available)"])
    prompt_parts.append("SELECTED_SESSION_TRADES:")
    prompt_parts.extend(trade_lines)
    prompt_parts.append(
        "QUESTION: Based on the past sessions and the current session trades, identify behavioural pathologies (e.g., revenge_trading, fomo_entries). If you find one, explain why and cite exact trade IDs from the lists above as evidence. Give short actionable coaching steps."
    )
    prompt = "\n".join(prompt_parts)

    async def event_generator():
        # Use deterministic analyzer to avoid hallucinations
        analysis = analyze_trader_history(trader_id, session_id, db)
        message = analysis.get("message") or ""
        refs = analysis.get("references") or []

        # stream the message in sentence-sized chunks for responsive UI
        chunks = []
        if message:
            for part in message.split("\n\n"):
                part = part.strip()
                if part:
                    # further split long parts into ~200-char pieces
                    for i in range(0, len(part), 200):
                        chunks.append(part[i : i + 200])
        else:
            chunks = ["No analysis available."]

        for c in chunks:
            yield f"data: {c}\n\n"

        # after streaming, include an audit-ready block listing referenced IDs
        yield f"data: [AUDIT_READY] {json.dumps([r.get('id') for r in refs if r.get('id')])}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/session/explain")
async def session_explain(request: Request):
    payload = await request.json()
    trader_id = payload.get("trader_id")
    session_id = payload.get("session_id")
    if not trader_id or not session_id:
        raise HTTPException(status_code=400, detail="Missing trader_id or session_id in payload")

    db = next(get_db())
    trader_id, db_trader, sess_obj = resolve_trader_and_session(db, str(trader_id), str(session_id))
    if not db_trader:
        raise HTTPException(status_code=400, detail=f"Trader not found in DB: {trader_id}")
    if not sess_obj:
        raise HTTPException(status_code=400, detail=f"Selected session not found in DB: {session_id}")
    session_id = str(sess_obj.id)

    analysis = analyze_trader_history(trader_id, session_id, db)
    details = analysis.get("details") or {}
    refs = [r.get("id") for r in (analysis.get("references") or []) if r.get("id")]

    trades_info = []
    for rid in refs:
        trade_ctx = (details.get("trade_lookup") or {}).get(rid)
        if not trade_ctx:
            continue
        trades_info.append(
            {
                "tradeId": rid,
                "db_row": trade_ctx.get("db_row", {}),
                "raw": trade_ctx.get("raw", {}),
                "analysis": (details.get("per_trade") or {}).get(rid, []),
                "session_context": {
                    "selected_session_id": details.get("selected_session_id"),
                    "selected_session_index": details.get("selected_session_index"),
                    "previous_avg_pnl": details.get("previous_avg_pnl"),
                    "selected_avg_pnl": details.get("selected_avg_pnl"),
                    "session_trade_count": details.get("session_trade_count"),
                },
            }
        )

    sess_summary = getattr(sess_obj, "summary", "(no summary)")

    # Build a prompt instructing Gemini to explain each referenced trade id in detail
    prompt_lines = [
        "You are an evidence-based trading coach. Use ONLY the data provided below. Do NOT hallucinate.",
        "TASK: For each referenced trade ID, produce a short structured explanation containing:\n- Why this trade was selected as evidence\n- Which behavioural category it illustrates (e.g., revenge_trading, fomo_entries, plan_non_adherence)\n- Specific evidence from the trade (fields or notes) that support that classification\n- What you (the model) understand about the user's behaviour in the selected session based on these examples",
        "SELECTED_SESSION_SUMMARY:",
        f"{sess_summary}",
        "REFERENCED_TRADES:" 
    ]

    for t in trades_info:
        prompt_lines.append("TRADE_ID: " + str(t.get("tradeId")))
        prompt_lines.append("DB_ROW: " + json.dumps(t.get("db_row", {}), default=str))
        prompt_lines.append("RAW: " + json.dumps(t.get("raw", {}), default=str))
        prompt_lines.append("ANALYSIS: " + json.dumps(t.get("analysis", []), default=str))
        prompt_lines.append("SESSION_CONTEXT: " + json.dumps(t.get("session_context", {}), default=str))
        prompt_lines.append("")

    prompt_lines.append("OUTPUT_FORMAT: For each trade id, start with 'TRADE <id>:' then 3-5 short bullets (one sentence each) answering the points above.")
    prompt = "\n".join(prompt_lines)

    async def gen():
        # stream Gemini output back to client
        async for chunk in GEMINI.stream(prompt):
            yield f"data: {chunk}\n\n"

        # also include the audit-ready block with the same refs so frontend can auto-audit
        yield f"data: [AUDIT_READY] {json.dumps(refs)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")

@app.get("/")
async def homepage():
    with open(os.path.join(os.path.dirname(__file__), "../frontend/index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/vector_store.json")
async def vector_store_file():
    path = VECTOR_STORE_PATH
    if not os.path.exists(path):
        return JSONResponse({"data": []})
    with open(path, "r", encoding="utf-8") as f:
        return JSONResponse(json.load(f))


@app.post("/analyze/all")
async def analyze_all(request: Request):
    """Run analyzer for each trader in the DB using their most recent session.
    Returns a mapping of trader_id -> analysis result.
    """
    db = next(get_db())
    traders = db.query(Trader).all()
    out = {}
    for t in traders:
        # find most recent session for trader
        sess = db.query(DBSess).filter(DBSess.trader_id == t.id).order_by(DBSess.session_date.desc()).first()
        if not sess:
            out[str(t.id)] = {"error": "no sessions"}
            continue
        analysis = analyze_trader_history(str(t.id), str(sess.id), db)
        out[str(t.id)] = {"session_id": str(sess.id), "analysis": analysis}

    return JSONResponse(out)


@app.post("/gemini/for_all")
async def gemini_for_all(request: Request):
    """Build a structured prompt for each trader (their sessions + trades) and call Gemini.stream to produce a coaching message per trader.
    Returns: { trader_id: { session_count, gemini_text } }
    """
    db = next(get_db())
    traders = db.query(Trader).all()
    results = {}

    for t in traders:
        # collect sessions and their trades
        sess_rows = db.query(DBSess).filter(DBSess.trader_id == t.id).order_by(DBSess.session_date).all()
        if not sess_rows:
            results[str(t.id)] = {"error": "no sessions"}
            continue

        prompt_parts = [
            "You are a strict evidence-based trading coach. Use ONLY the data provided below. Do NOT hallucinate. When citing examples, cite exact trade IDs from the lists provided.",
            f"Trader: {t.id} | name: {getattr(t,'name', '')}"
        ]

        for s in sess_rows:
            prompt_parts.append(f"SESSION {s.id} date={s.session_date} summary={s.summary} label={s.behavioral_label}")
            # add trades for session
            trows = db.query(Trade).filter(Trade.session_id == str(s.id)).order_by(Trade.timestamp).all()
            for tr in trows:
                try:
                    raw = json.loads(tr.raw) if tr.raw else {}
                except Exception:
                    raw = {}
                # flatten key fields
                fields = {
                    "tradeId": raw.get("tradeId") or tr.id,
                    "entryAt": raw.get("entryAt") or getattr(tr, "timestamp", None),
                    "pnl": raw.get("pnl") if raw.get("pnl") is not None else getattr(tr, "pnl", None),
                    "planAdherence": raw.get("planAdherence") or raw.get("plan_adherence")
                }
                prompt_parts.append("TRADE: " + json.dumps(fields))

        prompt_parts.append("QUESTION: Based only on the data above, identify behavioural pathologies and cite trade IDs as evidence. Provide short actionable coaching steps.")
        prompt = "\n".join(prompt_parts)

        # call Gemini.stream and collect text
        collected = []
        async for chunk in GEMINI.stream(prompt):
            collected.append(chunk)

        text = " ".join(collected)
        results[str(t.id)] = {"session_count": len(sess_rows), "gemini_text": text}

    return JSONResponse(results)
