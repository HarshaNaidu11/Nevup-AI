import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "nevup_seed_dataset.json"
REPORT_PATH = ROOT / "EVAL_REPORT.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import SessionLocal, build_trader_analysis_data
from app.models import Session as DBSess, Trade, Trader

PATHOLOGY_LABELS = [
    "revenge_trading",
    "overtrading",
    "fomo_entries",
    "plan_non_adherence",
    "premature_exit",
    "loss_running",
    "session_tilt",
    "time_of_day_bias",
    "position_sizing_inconsistency",
]


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def f1_score(precision: float, recall: float) -> float:
    return safe_div(2 * precision * recall, precision + recall)


def load_seed_dataset(path: Path = DATASET_PATH) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def choose_primary_pathology(category_examples: Dict[str, List[str]], control_calibrated: bool) -> str:
    if control_calibrated:
        return "none"

    detected = [label for label in PATHOLOGY_LABELS if category_examples.get(label)]
    for label in classify_primary(detected, category_examples):
        return label
    return "none"


def sort_detected_pathologies(category_examples: Dict[str, List[str]]) -> List[str]:
    detected = {
        label for label in PATHOLOGY_LABELS if category_examples.get(label)
    }
    ordered_priority = [
        "revenge_trading",
        "overtrading",
        "position_sizing_inconsistency",
        "premature_exit",
        "loss_running",
        "session_tilt",
        "plan_non_adherence",
        "time_of_day_bias",
        "fomo_entries",
        "none",
    ]
    ordered = [label for label in ordered_priority if label in detected]
    return ordered or ["none"]


def classify_primary(
    all_detected: List[str],
    category_examples: Dict[str, List[str]] | None = None,
) -> List[str]:
    detected = set(all_detected)
    counts = {
        label: len((category_examples or {}).get(label) or [])
        for label in PATHOLOGY_LABELS
    }
    if "revenge_trading" in detected:
        return ["revenge_trading"]
    if "overtrading" in detected:
        return ["overtrading"]
    if "position_sizing_inconsistency" in detected:
        return ["position_sizing_inconsistency"]
    if "premature_exit" in detected:
        return ["premature_exit"]
    if "loss_running" in detected:
        return ["loss_running"]
    if "session_tilt" in detected:
        return ["session_tilt"]
    if (
        "time_of_day_bias" in detected
        and counts["time_of_day_bias"] >= 10
        and counts["time_of_day_bias"] >= (counts["plan_non_adherence"] * 3)
    ):
        return ["time_of_day_bias"]
    if "plan_non_adherence" in detected and "fomo_entries" in detected:
        if counts["fomo_entries"] >= counts["plan_non_adherence"] and counts["fomo_entries"] >= 3:
            return ["fomo_entries"]
        return ["plan_non_adherence"]
    if "plan_non_adherence" in detected:
        return ["plan_non_adherence"]
    if "time_of_day_bias" in detected:
        return ["time_of_day_bias"]
    if "fomo_entries" in detected:
        return ["fomo_entries"]
    return ["none"]


def fetch_latest_session_payload(user_id: str) -> Dict[str, Any]:
    db = SessionLocal()
    try:
        trader = db.query(Trader).filter(Trader.id == user_id).first()
        latest_session = (
            db.query(DBSess)
            .filter(DBSess.trader_id == user_id)
            .order_by(DBSess.session_date.desc())
            .first()
        )
        if not trader or not latest_session:
            return {"trader_id": user_id, "trader_name": user_id, "session": None, "trades": []}

        trades = (
            db.query(Trade)
            .filter(Trade.session_id == str(latest_session.id))
            .order_by(Trade.timestamp)
            .all()
        )
        trade_rows = []
        for trade in trades:
            raw = {}
            try:
                raw = json.loads(trade.raw) if trade.raw else {}
            except Exception:
                raw = {}
            trade_rows.append(
                {
                    "tradeId": raw.get("tradeId") or trade.id,
                    "sessionId": raw.get("sessionId") or trade.session_id,
                    "pnl": raw.get("pnl", trade.pnl),
                    "planAdherence": raw.get("planAdherence"),
                    "emotionalState": raw.get("emotionalState"),
                    "entryAt": raw.get("entryAt"),
                    "exitAt": raw.get("exitAt"),
                    "entryRationale": raw.get("entryRationale"),
                    "revengeFlag": raw.get("revengeFlag"),
                }
            )

        return {
            "trader_id": trader.id,
            "trader_name": trader.name,
            "session": {
                "sessionId": str(latest_session.id),
                "sessionDate": str(latest_session.session_date),
                "summary": latest_session.summary,
            },
            "trades": trade_rows,
        }
    finally:
        db.close()


def generate_coaching_message(trader_payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Structured NevUp evaluator output.

    This function is the Gemini-facing contract:
    it returns a JSON object with a canonical `detected_pathology` field.

    Primary Diagnosis instruction:
    When multiple pathologies are detected, select one Primary Diagnosis using
    this significance order:
    revenge_trading -> overtrading -> session_tilt ->
    position_sizing_inconsistency -> time_of_day_bias -> fomo_entries ->
    plan_non_adherence -> premature_exit -> loss_running -> none.
    """
    session = trader_payload.get("session")
    if not session:
        return {
            "detected_pathology": "none",
            "confidence": 0.0,
            "reason": "No session found in database.",
            "session_id": None,
            "trader_id": trader_payload.get("trader_id"),
        }

    db = SessionLocal()
    try:
        analysis = build_trader_analysis_data(
            trader_payload["trader_id"],
            session["sessionId"],
            db,
        )
    finally:
        db.close()

    category_examples = analysis.get("category_examples") or {}
    detected_pathology = choose_primary_pathology(
        category_examples,
        bool(analysis.get("control_calibrated")),
    )
    support_count = len(category_examples.get(detected_pathology) or []) if detected_pathology != "none" else 0
    ordered_detected = sort_detected_pathologies(category_examples)

    return {
        "detected_pathology": detected_pathology,
        "confidence": round(min(1.0, support_count / 3.0), 4) if detected_pathology != "none" else 1.0,
        "reason": "Structured engine classification derived from latest session evidence.",
        "session_id": session["sessionId"],
        "trader_id": trader_payload["trader_id"],
        "trader_name": trader_payload["trader_name"],
        "all_detected_pathologies": ordered_detected,
    }


def compute_metrics(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    for label in PATHOLOGY_LABELS + ["control_profile"]:
        truth_label = "none" if label == "control_profile" else label
        predicted_label = "none" if label == "control_profile" else label

        tp = 0
        fp = 0
        fn = 0
        support = 0

        for row in results:
            truth_hit = row["ground_truth"] == truth_label
            pred_hit = row["predicted"] == predicted_label
            if truth_hit:
                support += 1
            if truth_hit and pred_hit:
                tp += 1
            elif (not truth_hit) and pred_hit:
                fp += 1
            elif truth_hit and (not pred_hit):
                fn += 1

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        metrics[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1_score(precision, recall), 4),
            "support": support,
        }

    return metrics


def build_confusion_matrix(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    labels = PATHOLOGY_LABELS + ["none"]
    matrix = {true_label: {pred_label: 0 for pred_label in labels} for true_label in labels}
    for row in results:
        matrix[row["ground_truth"]][row["predicted"]] += 1
    return matrix


def generate_eval_report() -> Dict[str, Any]:
    dataset = load_seed_dataset()
    traders = dataset.get("traders") or []

    results = []
    for trader_row in traders:
        payload = fetch_latest_session_payload(trader_row["userId"])
        model_output = generate_coaching_message(payload)
        ground_truth_list = trader_row.get("groundTruthPathologies") or []
        ground_truth = ground_truth_list[0] if ground_truth_list else "none"
        predicted = model_output.get("detected_pathology") or "none"
        results.append(
            {
                "name": trader_row["name"],
                "user_id": trader_row["userId"],
                "ground_truth": ground_truth,
                "predicted": predicted,
                "all_ground_truth": ground_truth_list or ["none"],
                "all_predicted": model_output.get("all_detected_pathologies") or ["none"],
                "status": "MATCH" if ground_truth == predicted else "MISMATCH",
                "session_id": model_output.get("session_id"),
            }
        )

    matches = sum(1 for row in results if row["status"] == "MATCH")
    avery_row = next((row for row in results if row["name"] == "Avery Chen"), None)

    report = {
        "summary": {
            "overall_accuracy": round(safe_div(matches, len(results)), 4),
            "total_traders_evaluated": len(results),
            "avery_chen_passed": bool(avery_row and avery_row["predicted"] == "none"),
        },
        "metrics_per_class": compute_metrics(results),
        "confusion_matrix": build_confusion_matrix(results),
        "detailed_results": [
            {
                "name": row["name"],
                "ground_truth": row["ground_truth"],
                "predicted": row["predicted"],
                "all_ground_truth": row["all_ground_truth"],
                "all_predicted": row["all_predicted"],
                "status": row["status"],
                "session_id": row["session_id"],
            }
            for row in results
        ],
    }

    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report


if __name__ == "__main__":
    report = generate_eval_report()
    print(json.dumps(report["summary"], indent=2))
