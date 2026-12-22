"""
evaluator.py — Real Ground-Truth Evaluation Engine for Pangolin & Masked Palm Civet Models.

Computes genuine classification & bounding-box detection metrics:
- Overall Accuracy, Macro Precision / Recall / F1
- Per-class TP, FP, FN, TN, Precision, Recall, F1, Support, Mean Confidence
- 3x3 Confusion Matrix (Pangolin / Civet / Negative)
- Optional IoU@0.50 Detection Precision, Recall, Mean IoU, AP@50 & mAP@50 when GT boxes exist
- Per-image Audit List (every TP / FP / FN / TN / Misclassified case)
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ai_engine import WildlifeAIEngine, canonical_type, compute_iou

EVAL_CLASSES = ["tete", "civet", "unknown"]
CLASS_LABELS_VI = {
    "tete": "Tê Tê (Pangolin)",
    "civet": "Cầy Vòi Mốc (Masked Palm Civet)",
    "unknown": "Âm tính / Không có (Negative)",
}


def normalize_gt_label(raw: str) -> str:
    low = (raw or "").strip().lower()
    if any(k in low for k in ("pangolin", "tete", "te_te", "tê tê", "0")):
        if low == "0" or any(k in low for k in ("pangolin", "tete", "te_te", "tê tê")):
            return "tete"
    if any(k in low for k in ("civet", "masked", "cay_voi", "cầy")):
        return "civet"
    if low == "1":
        return "civet"
    return "unknown"


def parse_yolo_txt_labels(txt_content: str, img_w: int, img_h: int, class_names: Optional[Dict[int, str]] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Parse YOLO annotation text (class_id cx cy w h normalized 0..1) into pixel GT boxes.
    Returns (dominant_gt_label, gt_boxes).
    """
    boxes: List[Dict[str, Any]] = []
    for line in (txt_content or "").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        except ValueError:
            continue

        if class_names and cls_id in class_names:
            ctype = canonical_type(class_names[cls_id])
        else:
            ctype = "tete" if cls_id == 0 else ("civet" if cls_id == 1 else "unknown")

        x1 = max(0.0, (cx - bw / 2.0) * img_w)
        y1 = max(0.0, (cy - bh / 2.0) * img_h)
        x2 = min(float(img_w), (cx + bw / 2.0) * img_w)
        y2 = min(float(img_h), (cy + bh / 2.0) * img_h)
        if x2 > x1 and y2 > y1:
            boxes.append({"type": ctype, "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]})

    if not boxes:
        return ("unknown", [])
    # Dominant label = largest box or first target species
    tete_boxes = [b for b in boxes if b["type"] == "tete"]
    civet_boxes = [b for b in boxes if b["type"] == "civet"]
    if tete_boxes and not civet_boxes:
        return ("tete", boxes)
    if civet_boxes and not tete_boxes:
        return ("civet", boxes)
    if tete_boxes or civet_boxes:
        largest = max(boxes, key=lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
        return (largest["type"], boxes)
    return ("unknown", boxes)


def _compute_ap(recalls: List[float], precisions: List[float]) -> float:
    """101-point COCO/VOC all-point interpolated Average Precision."""
    if not recalls:
        return 0.0
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return float(ap)


def evaluate_dataset(
    engine: WildlifeAIEngine,
    samples: List[Dict[str, Any]],
    mode: str = "ensemble",
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    """
    Evaluate a list of samples:
      sample = {
        "filename": str,
        "image_bgr": np.ndarray,
        "gt_label": "tete" | "civet" | "unknown",
        "gt_boxes": optional list of {"type": ..., "box": [x1,y1,x2,y2]}
      }
    """
    t_start = time.perf_counter()
    confusion: Dict[str, Dict[str, int]] = {
        gt: {pred: 0 for pred in EVAL_CLASSES} for gt in EVAL_CLASSES
    }
    per_image_results: List[Dict[str, Any]] = []
    latencies: List[float] = []

    # Detection-level accumulators (for samples with gt_boxes or negative samples)
    has_any_gt_boxes = any(bool(s.get("gt_boxes")) for s in samples)
    det_preds_by_cls: Dict[str, List[Tuple[float, int, str]]] = {"tete": [], "civet": []}
    det_gt_count_by_cls: Dict[str, int] = {"tete": 0, "civet": 0}
    det_matched_ious: List[float] = []

    for idx, sample in enumerate(samples):
        fn = sample.get("filename") or f"sample_{idx+1}"
        img = sample.get("image_bgr")
        gt_label = normalize_gt_label(sample.get("gt_label", "unknown"))
        gt_boxes = sample.get("gt_boxes") or []

        res = engine.predict(img, mode=mode, conf_thresh=conf_thresh)
        pred_label = res.get("type", "unknown")
        if pred_label not in EVAL_CLASSES:
            pred_label = "unknown"
        conf = float(res.get("confidence", 0.0))
        latency = float(res.get("latency_ms", 0.0))
        latencies.append(latency)

        confusion[gt_label][pred_label] += 1
        correct = pred_label == gt_label

        if gt_label == "unknown" and pred_label == "unknown":
            outcome = "TN"
        elif gt_label != "unknown" and pred_label == gt_label:
            outcome = "TP"
        elif gt_label == "unknown" and pred_label != "unknown":
            outcome = "FP"
        elif gt_label != "unknown" and pred_label == "unknown":
            outcome = "FN"
        else:
            outcome = "CLASS_SWAP"

        # Detection BBox evaluation when gt_boxes exist
        sample_max_iou = None
        if has_any_gt_boxes:
            for cls_name in ("tete", "civet"):
                cls_gt = [g["box"] for g in gt_boxes if g.get("type") == cls_name]
                det_gt_count_by_cls[cls_name] += len(cls_gt)
                matched = [False] * len(cls_gt)

                cls_preds = sorted(
                    [d for d in res.get("detections", []) if d.get("type") == cls_name],
                    key=lambda d: d.get("confidence", 0.0),
                    reverse=True,
                )
                for p in cls_preds:
                    best_iou = 0.0
                    best_gi = -1
                    for gi, gb in enumerate(cls_gt):
                        if matched[gi]:
                            continue
                        iou = compute_iou(p["box"], gb)
                        if iou > best_iou:
                            best_iou = iou
                            best_gi = gi
                    if sample_max_iou is None or best_iou > sample_max_iou:
                        sample_max_iou = round(best_iou, 4)
                    if best_gi >= 0 and best_iou >= iou_thresh:
                        matched[best_gi] = True
                        det_preds_by_cls[cls_name].append((float(p["confidence"]), 1, fn))
                        det_matched_ious.append(best_iou)
                    else:
                        det_preds_by_cls[cls_name].append((float(p["confidence"]), 0, fn))

        per_image_results.append({
            "index": idx + 1,
            "filename": fn,
            "gt_label": gt_label,
            "gt_label_vi": CLASS_LABELS_VI[gt_label],
            "pred_label": pred_label,
            "pred_label_vi": CLASS_LABELS_VI[pred_label],
            "correct": correct,
            "outcome": outcome,
            "confidence": round(conf, 4),
            "latency_ms": round(latency, 1),
            "detections": res.get("detections", []),
            "clip_info": res.get("clip_info"),
            "max_iou": sample_max_iou,
        })

    total = len(samples)
    correct_total = sum(confusion[c][c] for c in EVAL_CLASSES)
    overall_accuracy = (correct_total / total) if total > 0 else 0.0

    # Target-only accuracy (among samples whose GT is Pangolin or Civet)
    target_gt_total = sum(
        confusion[c][p] for c in ("tete", "civet") for p in EVAL_CLASSES
    )
    target_gt_correct = confusion["tete"]["tete"] + confusion["civet"]["civet"]
    target_recall_overall = (target_gt_correct / target_gt_total) if target_gt_total > 0 else 0.0

    # Per-class metrics
    per_class: Dict[str, Dict[str, Any]] = {}
    macro_p_list: List[float] = []
    macro_r_list: List[float] = []
    macro_f1_list: List[float] = []

    for cls_name in EVAL_CLASSES:
        tp = confusion[cls_name][cls_name]
        fn_cnt = sum(confusion[cls_name][p] for p in EVAL_CLASSES if p != cls_name)
        fp_cnt = sum(confusion[g][cls_name] for g in EVAL_CLASSES if g != cls_name)
        tn_cnt = total - tp - fn_cnt - fp_cnt
        support = tp + fn_cnt

        precision = (tp / (tp + fp_cnt)) if (tp + fp_cnt) > 0 else 0.0
        recall = (tp / support) if support > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        specificity = (tn_cnt / (tn_cnt + fp_cnt)) if (tn_cnt + fp_cnt) > 0 else 0.0

        confs_cls = [
            r["confidence"] for r in per_image_results
            if r["pred_label"] == cls_name and r["confidence"] > 0
        ]
        mean_conf = (sum(confs_cls) / len(confs_cls)) if confs_cls else 0.0

        if support > 0:
            macro_p_list.append(precision)
            macro_r_list.append(recall)
            macro_f1_list.append(f1)

        per_class[cls_name] = {
            "label": cls_name,
            "label_vi": CLASS_LABELS_VI[cls_name],
            "tp": tp,
            "fp": fp_cnt,
            "fn": fn_cnt,
            "tn": tn_cnt,
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "specificity": round(specificity, 4),
            "mean_conf": round(mean_conf, 4),
        }

    macro_precision = (sum(macro_p_list) / len(macro_p_list)) if macro_p_list else 0.0
    macro_recall = (sum(macro_r_list) / len(macro_r_list)) if macro_r_list else 0.0
    macro_f1 = (sum(macro_f1_list) / len(macro_f1_list)) if macro_f1_list else 0.0

    # Detection BBox metrics (if GT boxes provided)
    detection_metrics = None
    if has_any_gt_boxes:
        det_by_cls = {}
        aps = []
        for cls_name in ("tete", "civet"):
            preds = sorted(det_preds_by_cls[cls_name], key=lambda x: x[0], reverse=True)
            gt_cnt = det_gt_count_by_cls[cls_name]
            tp_cum = 0
            fp_cum = 0
            recalls = []
            precisions = []
            for _, is_tp, _ in preds:
                if is_tp:
                    tp_cum += 1
                else:
                    fp_cum += 1
                recalls.append(tp_cum / gt_cnt if gt_cnt > 0 else 0.0)
                precisions.append(tp_cum / (tp_cum + fp_cum))
            ap50 = _compute_ap(recalls, precisions) if gt_cnt > 0 else None
            if ap50 is not None:
                aps.append(ap50)
            det_p = (tp_cum / (tp_cum + fp_cum)) if (tp_cum + fp_cum) > 0 else 0.0
            det_r = (tp_cum / gt_cnt) if gt_cnt > 0 else 0.0
            det_f1 = (2 * det_p * det_r / (det_p + det_r)) if (det_p + det_r) > 0 else 0.0
            det_by_cls[cls_name] = {
                "gt_boxes": gt_cnt,
                "tp": tp_cum,
                "fp": fp_cum,
                "precision": round(det_p, 4),
                "recall": round(det_r, 4),
                "f1": round(det_f1, 4),
                "ap50": round(ap50, 4) if ap50 is not None else None,
            }
        detection_metrics = {
            "iou_threshold": iou_thresh,
            "map50": round(sum(aps) / len(aps), 4) if aps else None,
            "mean_iou": round(sum(det_matched_ious) / len(det_matched_ious), 4) if det_matched_ious else None,
            "per_class": det_by_cls,
        }

    total_time_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    avg_latency_ms = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

    return {
        "model": mode,
        "conf_thresh": conf_thresh,
        "total_samples": total,
        "correct_samples": correct_total,
        "overall_accuracy": round(overall_accuracy, 4),
        "target_accuracy": round(target_recall_overall, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "avg_latency_ms": avg_latency_ms,
        "total_time_ms": total_time_ms,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "detection_metrics": detection_metrics,
        "samples": per_image_results,
    }


def load_samples_from_directory(dataset_dir: str) -> List[Dict[str, Any]]:
    """
    Load real test samples from either:
      1) Class-named subfolders: dataset_dir/{pangolin|tete, civet|masked_palm_civet, negative|background}/*
      2) YOLO images/ + labels/ structure
    """
    samples: List[Dict[str, Any]] = []
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    images_sub = os.path.join(dataset_dir, "images")
    labels_sub = os.path.join(dataset_dir, "labels")
    if os.path.isdir(images_sub) and os.path.isdir(labels_sub):
        for fname in sorted(os.listdir(images_sub)):
            if os.path.splitext(fname)[1].lower() not in exts:
                continue
            img_path = os.path.join(images_sub, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            lbl_path = os.path.join(labels_sub, os.path.splitext(fname)[0] + ".txt")
            gt_label, gt_boxes = ("unknown", [])
            if os.path.isfile(lbl_path):
                with open(lbl_path, "r", encoding="utf-8", errors="ignore") as f:
                    gt_label, gt_boxes = parse_yolo_txt_labels(f.read(), w, h)
            samples.append({
                "filename": fname,
                "image_bgr": img,
                "gt_label": gt_label,
                "gt_boxes": gt_boxes,
            })
        return samples

    # Otherwise scan class subfolders
    for entry in sorted(os.listdir(dataset_dir)):
        sub = os.path.join(dataset_dir, entry)
        if not os.path.isdir(sub):
            continue
        gt_label = normalize_gt_label(entry)
        for fname in sorted(os.listdir(sub)):
            if os.path.splitext(fname)[1].lower() not in exts:
                continue
            img = cv2.imread(os.path.join(sub, fname))
            if img is None:
                continue
            samples.append({
                "filename": f"{entry}/{fname}",
                "image_bgr": img,
                "gt_label": gt_label,
                "gt_boxes": [],
            })
    return samples
