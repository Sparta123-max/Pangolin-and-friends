"""
evaluate_models.py — CLI script for genuine evaluation of Pangolin & Masked Palm Civet models.

Usage examples:
  .\venv\Scripts\python.exe evaluate_models.py --dir path/to/test_dataset
  .\venv\Scripts\python.exe evaluate_models.py --dir path/to/yolo_val --models ensemble manhnd_pt clip
"""

import argparse
import json
import os
import sys

from ai_engine import WildlifeAIEngine
from evaluator import evaluate_dataset, load_samples_from_directory


def main() -> int:
    parser = argparse.ArgumentParser(description="Real Ground-Truth Evaluation for Pangolin & Civet AI")
    parser.add_argument("--dir", required=True, help="Dataset directory (class subfolders OR YOLO images/+labels/)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ensemble", "manhnd_pt", "my_pt", "clip", "yolo_world"],
        help="Model modes to benchmark",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--out", default="", help="Optional path to save full JSON report")
    args = parser.parse_args()

    if not os.path.isdir(args.dir):
        print(f"Error: dataset directory not found: {args.dir}", file=sys.stderr)
        return 1

    samples = load_samples_from_directory(args.dir)
    if not samples:
        print(f"Error: no valid labeled images found in {args.dir}", file=sys.stderr)
        return 1

    print(f"Loaded {len(samples)} ground-truth samples from {args.dir}")
    engine = WildlifeAIEngine(os.path.dirname(os.path.abspath(__file__)))

    reports = {}
    print("\n" + "=" * 86)
    print(f"{'Model':14s} | {'Acc':>7s} | {'Macro-F1':>8s} | {'Pango F1':>8s} | {'Civet F1':>8s} | {'Neg F1':>8s} | {'Latency':>9s}")
    print("-" * 86)

    for mode in args.models:
        rep = evaluate_dataset(engine, samples, mode=mode, conf_thresh=args.conf)
        reports[mode] = rep
        pc = rep["per_class"]
        print(
            f"{mode:14s} | "
            f"{rep['overall_accuracy']*100:6.2f}% | "
            f"{rep['macro_f1']*100:7.2f}% | "
            f"{pc['tete']['f1']*100:7.2f}% | "
            f"{pc['civet']['f1']*100:7.2f}% | "
            f"{pc['unknown']['f1']*100:7.2f}% | "
            f"{rep['avg_latency_ms']:7.1f}ms"
        )
        if rep.get("detection_metrics"):
            dm = rep["detection_metrics"]
            print(f"   -> BBox IoU>={dm['iou_threshold']}: mAP@50={dm['map50']}, mean_IoU={dm['mean_iou']}")

    print("=" * 86)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(reports, f, ensure_ascii=False, indent=2)
        print(f"Saved full evaluation report to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
