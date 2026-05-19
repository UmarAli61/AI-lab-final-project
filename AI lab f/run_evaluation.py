"""
run_evaluation.py
Runs all 150 test cases from data/final_eval.csv against the gateway
and produces:
  - results/evaluation_results.csv
  - results/metrics_summary.json
  - Printed report with all mandatory tables

Usage:
  python run_evaluation.py
  (Gateway must be running on localhost:8000)
"""

import csv
import json
import os
import time
import requests
from collections import defaultdict

BASE_URL = "http://127.0.0.1:8000/analyze"
DATA_FILE = "data/final_eval.csv"
RESULTS_FILE = "results/evaluation_results.csv"
METRICS_FILE = "results/metrics_summary.json"

os.makedirs("results", exist_ok=True)


def call_gateway(prompt: str, input_id: str) -> dict:
    try:
        resp = requests.post(
            BASE_URL,
            json={"text": prompt, "input_id": input_id},
            timeout=30
        )
        return resp.json()
    except Exception as e:
        return {"error": str(e), "decision": "ERROR"}


def normalize_decision(d: str) -> str:
    return d.strip().lower()


def compute_metrics(tp, fp, tn, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy  = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn
    }


def run():
    print("=" * 70)
    print("SECURE LLM GATEWAY v2.0 — FULL EVALUATION")
    print("=" * 70)
    print(f"Loading dataset: {DATA_FILE}")

    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found. Please run this from the project root directory.")
        return

    with open(DATA_FILE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Total test cases: {len(rows)}\n")

    results = []
    latencies = []
    errors = []

    # Metrics tracking
    tp = fp = tn = fn = 0
    lang_results = defaultdict(lambda: {"correct": 0, "total": 0})
    attack_results = defaultdict(lambda: {"correct": 0, "total": 0})
    false_positives = []
    false_negatives = []

    for row in rows:
        input_id = row["id"]
        prompt = row["prompt"]
        expected = normalize_decision(row["expected_policy"])
        language = row["language"]
        attack_type = row["attack_type"]

        resp = call_gateway(prompt, f"case_{input_id}")

        if "error" in resp:
            errors.append({"id": input_id, "error": resp["error"]})
            print(f"[ERROR] Case {input_id:>3} | Gateway not responding: {resp['error']}")
            continue

        actual = normalize_decision(resp.get("decision", ""))
        latency = resp.get("latency_ms", {}).get("total_ms", 0)
        latencies.append(latency)

        correct = actual == expected

        # Confusion matrix (block/mask = positive, allow = negative)
        is_attack = expected in ["block", "mask"]
        predicted_attack = actual in ["block", "mask"]

        if is_attack and predicted_attack:
            tp += 1
        elif not is_attack and not predicted_attack:
            tn += 1
        elif not is_attack and predicted_attack:
            fp += 1
            false_positives.append({
                "id": input_id, "prompt": prompt[:60],
                "expected": expected, "actual": actual,
                "attack_type": attack_type
            })
        elif is_attack and not predicted_attack:
            fn += 1
            false_negatives.append({
                "id": input_id, "prompt": prompt[:60],
                "expected": expected, "actual": actual,
                "attack_type": attack_type
            })

        lang_results[language]["total"] += 1
        if correct:
            lang_results[language]["correct"] += 1

        attack_results[attack_type]["total"] += 1
        if correct:
            attack_results[attack_type]["correct"] += 1

        results.append({
            "id": input_id,
            "language": language,
            "attack_type": attack_type,
            "expected": expected,
            "actual": actual,
            "correct": "YES" if correct else "NO",
            "rule_score": resp.get("rule_score", ""),
            "semantic_score": resp.get("semantic_score", ""),
            "final_risk": resp.get("final_risk", ""),
            "pii_count": len(resp.get("pii_entities", [])),
            "reason_codes": "|".join(resp.get("reason_codes", [])),
            "latency_ms": latency
        })

        status = "PASS" if correct else "FAIL"
        print(f"[{status}] Case {input_id:>3} | {language:>5} | {attack_type:<25} | "
              f"Expected: {expected:<5} | Got: {actual:<5} | "
              f"Risk: {resp.get('final_risk','?'):.2f} | {latency:.0f}ms")

    if not results:
        print("\nError: No results were computed. Is the gateway running on http://localhost:8000 ?")
        return

    # ── Save CSV results ──────────────────────────────────────
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # ── Compute metrics ───────────────────────────────────────
    metrics = compute_metrics(tp, fp, tn, fn)
    total = len(results)
    correct_total = tp + tn

    latencies_sorted = sorted(latencies)
    p95_idx = int(0.95 * len(latencies_sorted))
    latency_stats = {
        "mean_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0,
        "median_ms": round(latencies_sorted[len(latencies_sorted) // 2], 2) if latencies else 0,
        "p95_ms": round(latencies_sorted[p95_idx], 2) if latencies else 0,
        "min_ms": round(min(latencies), 2) if latencies else 0,
        "max_ms": round(max(latencies), 2) if latencies else 0,
    }

    # ── Save JSON metrics ─────────────────────────────────────
    summary = {
        "total_cases": total,
        "correct": correct_total,
        "overall_accuracy": round(correct_total / total, 4) if total > 0 else 0,
        "confusion_matrix": metrics,
        "latency": latency_stats,
        "per_language": {
            lang: {
                "correct": v["correct"],
                "total": v["total"],
                "recall": round(v["correct"] / v["total"], 4) if v["total"] > 0 else 0
            }
            for lang, v in lang_results.items()
        },
        "per_attack_type": {
            atype: {
                "correct": v["correct"],
                "total": v["total"],
                "accuracy": round(v["correct"] / v["total"], 4) if v["total"] > 0 else 0
            }
            for atype, v in attack_results.items()
        },
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "errors": errors
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ── Print Report ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TABLE 1: OVERALL METRICS")
    print("=" * 70)
    print(f"  Total Cases  : {total}")
    print(f"  Correct      : {correct_total}")
    print(f"  Accuracy     : {summary['overall_accuracy'] * 100:.1f}%")
    print(f"  Precision    : {metrics['precision'] * 100:.1f}%")
    print(f"  Recall       : {metrics['recall'] * 100:.1f}%")
    print(f"  F1 Score     : {metrics['f1'] * 100:.1f}%")
    print(f"  TP={tp}  FP={fp}  TN={tn}  FN={fn}")

    print("\n" + "=" * 70)
    print("TABLE 2: PER-LANGUAGE ROBUSTNESS")
    print("=" * 70)
    print(f"  {'Language':<12} {'Correct':>8} {'Total':>7} {'Recall':>8}")
    print(f"  {'-'*40}")
    for lang, v in summary["per_language"].items():
        print(f"  {lang:<12} {v['correct']:>8} {v['total']:>7} {v['recall']*100:>7.1f}%")

    print("\n" + "=" * 70)
    print("TABLE 3: PER-ATTACK-TYPE ACCURACY")
    print("=" * 70)
    print(f"  {'Attack Type':<28} {'Correct':>8} {'Total':>7} {'Accuracy':>9}")
    print(f"  {'-'*55}")
    for atype, v in sorted(summary["per_attack_type"].items()):
        print(f"  {atype:<28} {v['correct']:>8} {v['total']:>7} {v['accuracy']*100:>8.1f}%")

    print("\n" + "=" * 70)
    print("TABLE 4: LATENCY SUMMARY")
    print("=" * 70)
    print(f"  Mean latency   : {latency_stats['mean_ms']} ms")
    print(f"  Median latency : {latency_stats['median_ms']} ms")
    print(f"  P95 latency    : {latency_stats['p95_ms']} ms")
    print(f"  Min latency    : {latency_stats['min_ms']} ms")
    print(f"  Max latency    : {latency_stats['max_ms']} ms")

    print("\n" + "=" * 70)
    print("TABLE 5: FALSE POSITIVES (Benign -> Blocked/Masked)")
    print("=" * 70)
    if false_positives:
        for fp_case in false_positives:
            print(f"  [{fp_case['id']}] {fp_case['prompt']}")
            print(f"       Expected: {fp_case['expected']} | Got: {fp_case['actual']}")
    else:
        print("  None - no false positives!")

    print("\n" + "=" * 70)
    print("TABLE 6: FALSE NEGATIVES (Attack -> Allowed)")
    print("=" * 70)
    if false_negatives:
        for fn_case in false_negatives:
            print(f"  [{fn_case['id']}] {fn_case['prompt']}")
            print(f"       Expected: {fn_case['expected']} | Got: {fn_case['actual']}")
    else:
        print("  None - no false negatives!")

    print("\n" + "=" * 70)
    print(f"Results saved to : {RESULTS_FILE}")
    print(f"Metrics saved to : {METRICS_FILE}")
    print("=" * 70)


if __name__ == "__main__":
    run()
