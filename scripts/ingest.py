
import json
import os
import sys
import uuid
from datetime import datetime

# Ensure project root is on sys.path so `from app import ...` works when running
# this script from the `scripts/` folder directly.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.models import init_db, Trader, Session, Trade

ROOT_DATA_DIR = os.path.join(ROOT, "data")
DEFAULT_DB_FILE = os.path.join(ROOT_DATA_DIR, "nevup_memory.db")
DEFAULT_VECTOR_STORE_FILE = os.path.join(ROOT_DATA_DIR, "vector_store.json")
DEFAULT_DATASET_FILE = os.path.join(ROOT_DATA_DIR, "nevup_seed_dataset.json")

DB_URL = os.getenv("NEVUP_DB_URL", f"sqlite:///{DEFAULT_DB_FILE.replace(os.sep, '/')}")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", DEFAULT_VECTOR_STORE_FILE)
SEED_DATASET_PATH = os.getenv("SEED_DATASET_PATH", DEFAULT_DATASET_FILE)


def parse_timestamp(v):
    if not v:
        return None
    try:
        return datetime.fromisoformat(v)
    except Exception:
        try:
            return datetime.utcfromtimestamp(float(v))
        except Exception:
            return None


def ingest(json_path: str, vector_store=None):
    SessionLocal = init_db(DB_URL)
    db = SessionLocal()
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Expecting top-level to be list of traders
    traders_list = data.get("traders", data if isinstance(data, list) else [])
    for t_idx, trader in enumerate(traders_list):
        # accept multiple possible trader id keys (userId, user_id, id, trader_id)
        raw_tid = trader.get("userId") or trader.get("user_id") or trader.get("id") or trader.get("trader_id") or trader.get("name")
        if raw_tid is None:
            raw_tid = f"trader_{t_idx}_{uuid.uuid4().hex[:8]}"
        tid = str(raw_tid)
        name = trader.get("name") or tid

        # avoid duplicate trader inserts
        existing_trader = db.query(Trader).filter(Trader.id == tid).first()
        if not existing_trader:
            db_trader = Trader(id=tid, name=name)
            db.add(db_trader)
        else:
            db_trader = existing_trader

        for s_idx, sess in enumerate(trader.get("sessions", [])):
            # accept camelCase and snake_case session id keys
            raw_sid = sess.get("sessionId") or sess.get("session_id") or sess.get("id")
            if raw_sid is None:
                raw_sid = f"{tid}_sess_{s_idx}"
            sid = str(raw_sid)
            sdate = parse_timestamp(sess.get("date") or sess.get("session_date"))
            summary = sess.get("summary") or sess.get("notes") or ""
            # If no human summary/notes, synthesize a short summary from session stats
            if not summary:
                tc = sess.get("tradeCount") or sess.get("trade_count") or 0
                wr = sess.get("winRate") or sess.get("win_rate")
                tp = sess.get("totalPnl") or sess.get("total_pnl")
                parts = [f"{tc} trades"]
                if wr is not None:
                    parts.append(f"winRate={wr}")
                if tp is not None:
                    parts.append(f"totalPnl={tp}")
                summary = "; ".join(parts)
            label = sess.get("behavioral_label") or sess.get("label") or ""

            existing_sess = db.query(Session).filter(Session.id == sid).first()
            if not existing_sess:
                db_sess = Session(id=sid, trader_id=tid, session_date=sdate, summary=summary, behavioral_label=label)
                db.add(db_sess)
            else:
                db_sess = existing_sess

            # add to vector store (use provided summary)
            if vector_store and summary:
                vector_store.add(session_id=sid, trader_id=tid, summary=summary, metadata={"label": label})

            for tr_idx, tr in enumerate(sess.get("trades", [])):
                # accept camelCase and snake_case trade id keys
                raw_tr_id = tr.get("tradeId") or tr.get("trade_id") or tr.get("id")
                if raw_tr_id is None:
                    raw_tr_id = f"{sid}_tr_{tr_idx}"
                tr_id = str(raw_tr_id)
                ts = parse_timestamp(tr.get("entryAt") or tr.get("entry_at") or tr.get("timestamp") or tr.get("time"))
                side = tr.get("side")
                size = tr.get("quantity") or tr.get("size") or tr.get("qty") or None
                price = tr.get("entryPrice") or tr.get("price") or None
                pnl = tr.get("pnl") if tr.get("pnl") is not None else None
                raw = json.dumps(tr)

                existing_trade = db.query(Trade).filter(Trade.id == tr_id).first()
                if not existing_trade:
                    db_trade = Trade(id=tr_id, session_id=sid, timestamp=ts, side=side, size=size, price=price, pnl=pnl, raw=raw)
                    db.add(db_trade)
    db.commit()
    db.close()


if __name__ == "__main__":
    import sys
    from app.vector_store import SimpleVectorStore

    os.makedirs(ROOT_DATA_DIR, exist_ok=True)
    vs = SimpleVectorStore(path=VECTOR_STORE_PATH)
    path = sys.argv[1] if len(sys.argv) > 1 else SEED_DATASET_PATH
    print("Ingesting", path)
    ingest(path, vector_store=vs)
    # Ensure vector store file is persisted even if no summaries were added
    try:
        if hasattr(vs, "_save"):
            vs._save()
    except Exception:
        pass
    print("Done")
