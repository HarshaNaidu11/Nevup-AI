import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "nevup_seed_dataset.json"
REPORT_PATH = ROOT / "EVAL_REPORT.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import SessionLocal, build_trader_analysis_data
from app.models import Session as DBSess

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


def load_dataset() -> Dict:
    with DATASET_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def choose_primary_prediction(category_examples: Dict[str, List[str]]) -> str:
    detected = [label for label in PATHOLOGY_LABELS if category_examples.get(label)]
    counts = {label: len(category_examples.get(label) or []) for label in PATHOLOGY_LABELS}
    if "revenge_trading" in detected:
        return "revenge_trading"
    if "overtrading" in detected:
        return "overtrading"
    if "position_sizing_inconsistency" in detected:
        return "position_sizing_inconsistency"
    if "premature_exit" in detected:
        return "premature_exit"
    if "loss_running" in detected:
        return "loss_running"
    if "session_tilt" in detected:
        return "session_tilt"
    if (
        "time_of_day_bias" in detected
        and counts["time_of_day_bias"] >= 10
        and counts["time_of_day_bias"] >= (counts["plan_non_adherence"] * 3)
    ):
        return "time_of_day_bias"
    if "plan_non_adherence" in detected and "fomo_entries" in detected:
        if counts["fomo_entries"] >= counts["plan_non_adherence"] and counts["fomo_entries"] >= 3:
            return "fomo_entries"
        return "plan_non_adherence"
    if "plan_non_adherence" in detected:
        return "plan_non_adherence"
    if "time_of_day_bias" in detected:
        return "time_of_day_bias"
    if "fomo_entries" in detected:
        return "fomo_entries"
    return "none"


def evaluate_trader(trader_row: Dict) -> Dict:
    user_id = trader_row["userId"]
    name = trader_row["name"]
    ground_truth = trader_row.get("groundTruthPathologies") or []

    db = SessionLocal()
    try:
        latest_session = (
            db.query(DBSess)
            .filter(DBSess.trader_id == user_id)
            .order_by(DBSess.session_date.desc())
            .first()
        )
        if not latest_session:
            predicted = []
            all_detected = []
        else:
            analysis = build_trader_analysis_data(user_id, str(latest_session.id), db)
            category_examples = analysis.get("category_examples") or {}
            all_detected = [
                label
                for label in PATHOLOGY_LABELS
                if category_examples.get(label)
            ]
            primary = choose_primary_prediction(category_examples)
            predicted = [] if primary == "none" else [primary]
    finally:
        db.close()

    primary_truth = ground_truth[0] if ground_truth else "none"
    primary_predicted = predicted[0] if predicted else "none"

    return {
        "user_id": user_id,
        "name": name,
        "ground_truth": ground_truth or ["none"],
        "predicted": predicted or ["none"],
        "all_detected": all_detected or ["none"],
        "primary_ground_truth": primary_truth,
        "primary_predicted": primary_predicted,
        "status": "MATCH" if primary_truth == primary_predicted else "MISMATCH",
    }


def build_confusion_matrix(results: List[Dict]) -> Dict[str, Dict[str, int]]:
    labels = PATHOLOGY_LABELS + ["none"]
    matrix = {true_label: {pred_label: 0 for pred_label in labels} for true_label in labels}
    for row in results:
        matrix[row["primary_ground_truth"]][row["primary_predicted"]] += 1
    return matrix


def compute_metrics(results: List[Dict]) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    labels = PATHOLOGY_LABELS + ["control_profile"]

    for label in labels:
        gt_label = "none" if label == "control_profile" else label
        pred_label = "none" if label == "control_profile" else label

        tp = 0
        fp = 0
        fn = 0
        support = 0

        for row in results:
            truth_set = set(row["ground_truth"])
            pred_set = set(row["predicted"])
            truth_hit = gt_label in truth_set
            pred_hit = pred_label in pred_set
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


def main() -> None:
    dataset = load_dataset()
    traders = dataset.get("traders") or []
    results = [evaluate_trader(trader_row) for trader_row in traders]

    match_count = sum(1 for row in results if row["status"] == "MATCH")
    overall_accuracy = safe_div(match_count, len(results))
    avery_row = next((row for row in results if row["name"] == "Avery Chen"), None)
    avery_chen_passed = bool(avery_row and avery_row["predicted"] == ["none"])

    report = {
        "summary": {
            "overall_accuracy": round(overall_accuracy, 4),
            "total_traders_evaluated": len(results),
            "avery_chen_passed": avery_chen_passed,
        },
        "metrics_per_class": compute_metrics(results),
        "confusion_matrix": build_confusion_matrix(results),
        "detailed_results": [
            {
                "name": row["name"],
                "ground_truth": row["primary_ground_truth"],
                "predicted": row["primary_predicted"],
                "all_ground_truth": row["ground_truth"],
                "all_predicted": row["all_detected"],
                "status": row["status"],
            }
            for row in results
        ],
    }

    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(f"Wrote evaluation report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
