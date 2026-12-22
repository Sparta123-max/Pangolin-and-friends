"""
ai_engine.py — High-Accuracy Multi-Model Inference Engine for Pangolin & Masked Palm Civet.

Supports individual model modes (for honest ablation & benchmarking) AND the production
High-Accuracy Ensemble (YOLO26n `manhnd_best_model.pt` + YOLOv8 `my_model/best.pt` +
CLAHE low-light enhancement + local OpenAI CLIP `ViT-B-32` crop-level semantic verification).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO, YOLOWorld

try:
    import clip as openai_clip
except ImportError:
    openai_clip = None


TARGET_CLASSES = ["pangolin", "masked palm civet"]
CLASS_VI_MAP = {
    "pangolin": "Tê Tê",
    "masked palm civet": "Cầy Vòi Mốc",
    "masked_palm_civet": "Cầy Vòi Mốc",
    "tete": "Tê Tê",
    "te_te": "Tê Tê",
    "civet": "Cầy Vòi Mốc",
    "cay_voi_moc": "Cầy Vòi Mốc",
    "negative": "Không phát hiện",
}


def canonical_type(cls_name: str) -> str:
    low = (cls_name or "").lower().strip()
    if any(k in low for k in ("pangolin", "tete", "te_te", "tê tê")):
        return "tete"
    if any(k in low for k in ("civet", "masked", "cay_voi", "cầy")):
        return "civet"
    return "unknown"


def canonical_name(ctype: str) -> str:
    if ctype == "tete":
        return "pangolin"
    if ctype == "civet":
        return "masked palm civet"
    return "negative"


def compute_iou(b1: List[float], b2: List[float]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0.0 else 0.0


def enhance_low_light(img_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return CLAHE + mild gamma enhanced BGR image and original mean L brightness."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_l = float(np.mean(l_chan))

    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge([l_eq, a_chan, b_chan])
    out = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Gentle gamma lift for very dark trap-cam frames
    if mean_l < 75.0:
        if mean_l < 30.0:
            gamma = 1.75
        elif mean_l < 50.0:
            gamma = 1.40
        else:
            gamma = 1.20
        inv_g = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_g) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, table)

    return out, mean_l


class WildlifeAIEngine:
    """Thread-safe holder & dispatcher for all Pangolin / Civet recognition models."""

    def __init__(self, root_path: str) -> None:
        self.root_path = root_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._lock = threading.Lock()

        self.manhnd_model = None
        self.my_model = None
        self.yolo_world_model = None
        self.clip_model = None
        self.clip_preprocess = None
        self.clip_proto = None  # shape [3, D]: [pangolin, masked_palm_civet, negative]

        self._load_models()

    def _load_models(self) -> None:
        manhnd_path = os.path.join(self.root_path, "static", "onxx_model", "manhnd_best_model.pt")
        if os.path.exists(manhnd_path):
            try:
                self.manhnd_model = YOLO(manhnd_path)
                print("[AI] Loaded manhnd_best_model.pt:", self.manhnd_model.names)
            except Exception as e:
                print(f"[AI] Warning loading manhnd_best_model.pt: {e}")

        my_path = os.path.join(self.root_path, "static", "my_model", "best.pt")
        if os.path.exists(my_path):
            try:
                self.my_model = YOLO(my_path)
                print("[AI] Loaded my_model/best.pt:", self.my_model.names)
            except Exception as e:
                print(f"[AI] Warning loading my_model/best.pt: {e}")

        world_path = os.path.join(self.root_path, "yolov8s-worldv2.pt")
        if os.path.exists(world_path):
            try:
                self.yolo_world_model = YOLOWorld(world_path)
                self.yolo_world_model.set_classes(TARGET_CLASSES)
                print("[AI] Loaded yolov8s-worldv2.pt")
            except Exception as e:
                print(f"[AI] Warning loading yolov8s-worldv2.pt: {e}")

        clip_weights = os.path.join(self.root_path, "weights", "clip", "ViT-B-32.pt")
        if openai_clip is not None and os.path.exists(clip_weights):
            try:
                self.clip_model, self.clip_preprocess = openai_clip.load(clip_weights, device=self.device)
                self.clip_model.eval()
                self._build_clip_prototypes()
                print(f"[AI] Loaded local CLIP ViT-B-32 on {self.device}")
            except Exception as e:
                print(f"[AI] Warning loading local CLIP: {e}")
                self.clip_model = None

    def _build_clip_prototypes(self) -> None:
        """Build symmetric prompt embeddings for Pangolin, Masked Palm Civet, and Negative."""
        pango_prompts = [
            "a photo of a pangolin",
            "a camera trap photo of a pangolin in a forest",
            "a close-up photo of a pangolin",
            "a scaly anteater pangolin with overlapping armor scales",
            "a pangolin curled up or walking on moss and leaves",
        ]
        civet_prompts = [
            "a photo of a masked palm civet",
            "a camera trap photo of a masked palm civet in a forest",
            "a close-up photo of a masked palm civet",
            "a palm civet mammal with white facial mask stripe and long tail",
            "a masked palm civet walking or climbing on moss and branches",
        ]
        neg_prompts = [
            "a photo of empty forest leaves, moss, trees, or soil with no animal",
            "an empty woodland scene without any mammal or wildlife",
            "a photo of a human person, poacher, or toy human figure",
            "empty plants, ferns, and dirt only",
        ]

        tokens = openai_clip.tokenize(pango_prompts + civet_prompts + neg_prompts).to(self.device)
        with torch.no_grad():
            feats = self.clip_model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            n1 = len(pango_prompts)
            n2 = len(civet_prompts)
            proto = torch.stack([
                feats[0:n1].mean(dim=0),
                feats[n1 : n1 + n2].mean(dim=0),
                feats[n1 + n2 :].mean(dim=0),
            ])
            self.clip_proto = proto / proto.norm(dim=-1, keepdim=True)

    def available_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": "ensemble",
                "name": "High-Accuracy Ensemble (YOLO + CLAHE + CLIP)",
                "ready": bool(self.manhnd_model or self.my_model or self.clip_model),
                "description": "Kết hợp manhnd_best_model.pt, my_model/best.pt, tăng sáng CLAHE và kiểm chứng ngữ nghĩa CLIP ViT-B-32 trên từng bounding box.",
            },
            {
                "id": "manhnd_pt",
                "name": "manhnd_best_model.pt (YOLO26n)",
                "ready": self.manhnd_model is not None,
                "description": "Mô hình YOLO26n PyTorch 2 lớp (pangolin, masked_palm_civet) chạy đơn lẻ.",
            },
            {
                "id": "my_pt",
                "name": "my_model/best.pt (YOLOv8 Pangolin)",
                "ready": self.my_model is not None,
                "description": "Mô hình YOLOv8 huấn luyện cục bộ (chỉ lớp pangolin).",
            },
            {
                "id": "clip",
                "name": "CLIP ViT-B-32 (Zero-Shot)",
                "ready": self.clip_model is not None,
                "description": "Phân loại ngữ nghĩa đa mẫu câu Pangolin / Masked Palm Civet / Negative.",
            },
            {
                "id": "yolo_world",
                "name": "YOLO-World v2 (Open-Vocab)",
                "ready": self.yolo_world_model is not None,
                "description": "Nhận diện từ vựng mở yolov8s-worldv2.pt.",
            },
        ]

    def _clip_probs(self, bgr_images: List[np.ndarray]) -> Tuple[float, float, float]:
        """Average CLIP prototype probabilities [pangolin, civet, negative] over 1+ BGR crops."""
        if self.clip_model is None or self.clip_proto is None or not bgr_images:
            return (0.0, 0.0, 1.0)
        tensors = []
        for im in bgr_images:
            if im is None or im.size == 0:
                continue
            pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            tensors.append(self.clip_preprocess(pil))
        if not tensors:
            return (0.0, 0.0, 1.0)
        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            imf = self.clip_model.encode_image(batch)
            imf = imf / imf.norm(dim=-1, keepdim=True)
            avg_feat = imf.mean(dim=0, keepdim=True)
            avg_feat = avg_feat / avg_feat.norm(dim=-1, keepdim=True)
            probs = (100.0 * avg_feat @ self.clip_proto.T).softmax(dim=-1)[0].tolist()
        return (float(probs[0]), float(probs[1]), float(probs[2]))

    def _run_yolo(self, model: Any, img_bgr: np.ndarray, conf: float, tag: str) -> List[Dict[str, Any]]:
        if model is None:
            return []
        out: List[Dict[str, Any]] = []
        with self._lock:
            results = model(img_bgr, conf=conf, verbose=False)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                c = float(box.conf[0])
                cls_id = int(box.cls[0])
                raw_name = str(r.names[cls_id]) if hasattr(r, "names") and cls_id in r.names else str(cls_id)
                if tag == "my_pt":
                    ctype = "tete"
                else:
                    ctype = canonical_type(raw_name)
                    if ctype == "unknown" and tag == "manhnd_pt":
                        ctype = "tete" if cls_id == 0 else ("civet" if cls_id == 1 else "unknown")
                cname = canonical_name(ctype)
                out.append({
                    "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "confidence": round(c, 4),
                    "class": cname,
                    "label_vi": CLASS_VI_MAP.get(cname, cname),
                    "type": ctype,
                    "raw_source": tag,
                })
        return out

    def _nms_candidates(self, candidates: List[Dict[str, Any]], iou_thresh: float = 0.50) -> List[Dict[str, Any]]:
        candidates.sort(key=lambda d: d["confidence"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for cand in candidates:
            duplicate = False
            for prev in kept:
                if compute_iou(cand["box"], prev["box"]) >= iou_thresh:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        return kept

    def predict(
        self,
        img_bgr: np.ndarray,
        mode: str = "ensemble",
        conf_thresh: float = 0.25,
    ) -> Dict[str, Any]:
        """Run inference in the requested mode and return structured detections + scores."""
        t0 = time.perf_counter()
        if img_bgr is None or img_bgr.size == 0:
            return {
                "success": False,
                "type": "unknown",
                "confidence": 0.0,
                "detections": [],
                "allScores": [],
                "latency_ms": 0.0,
                "model": mode,
            }

        h, w = img_bgr.shape[:2]
        detections: List[Dict[str, Any]] = []
        clip_full = None

        if mode == "manhnd_pt":
            detections = self._run_yolo(self.manhnd_model, img_bgr, conf=conf_thresh, tag="manhnd_pt")
            for d in detections:
                d["source"] = "manhnd_best_model.pt"

        elif mode == "my_pt":
            detections = self._run_yolo(self.my_model, img_bgr, conf=conf_thresh, tag="my_pt")
            for d in detections:
                d["source"] = "my_model/best.pt"

        elif mode == "yolo_world":
            detections = self._run_yolo(self.yolo_world_model, img_bgr, conf=min(conf_thresh, 0.15), tag="yolo_world")
            for d in detections:
                d["source"] = "yolov8s-worldv2.pt"

        elif mode == "clip":
            enh_img, _ = enhance_low_light(img_bgr)
            p_pango, p_civet, p_neg = self._clip_probs([img_bgr, enh_img])
            clip_full = {"pangolin": round(p_pango, 4), "civet": round(p_civet, 4), "negative": round(p_neg, 4)}
            best_c = "tete" if p_pango >= p_civet else "civet"
            best_p = max(p_pango, p_civet)
            if best_p >= max(conf_thresh, 0.45) and best_p > p_neg:
                cname = canonical_name(best_c)
                detections.append({
                    "box": [round(w * 0.1, 1), round(h * 0.1, 1), round(w * 0.9, 1), round(h * 0.9, 1)],
                    "confidence": round(best_p, 4),
                    "class": cname,
                    "label_vi": CLASS_VI_MAP[cname],
                    "type": best_c,
                    "source": "CLIP ViT-B-32",
                })

        else:
            # DEFAULT HIGH-ACCURACY ENSEMBLE:
            # 1) Low-light adaptive enhancement + multi-detector proposals
            enh_img, mean_l = enhance_low_light(img_bgr)
            is_dark = mean_l < 95.0

            manh_dets = self._run_yolo(self.manhnd_model, img_bgr, conf=0.18, tag="manhnd_pt")
            if is_dark or not manh_dets:
                manh_enh = self._run_yolo(self.manhnd_model, enh_img, conf=0.18, tag="manhnd_pt")
                manh_dets.extend(manh_enh)

            my_dets = self._run_yolo(self.my_model, enh_img if is_dark else img_bgr, conf=0.20, tag="my_pt")
            if is_dark:
                my_dets.extend(self._run_yolo(self.my_model, img_bgr, conf=0.22, tag="my_pt"))

            raw_candidates = self._nms_candidates(manh_dets + my_dets, iou_thresh=0.50)

            # Full-image CLIP prior for context & fallback
            p_full_pango, p_full_civet, p_full_neg = self._clip_probs([img_bgr, enh_img])
            clip_full = {
                "pangolin": round(p_full_pango, 4),
                "civet": round(p_full_civet, 4),
                "negative": round(p_full_neg, 4),
                "brightness_L": round(mean_l, 1),
            }

            # 2) Crop-level CLIP semantic verification for every candidate box
            verified: List[Dict[str, Any]] = []
            for cand in raw_candidates:
                x1, y1, x2, y2 = cand["box"]
                bw, bh = x2 - x1, y2 - y1
                if bw < 8 or bh < 8:
                    continue

                if self.clip_model is not None:
                    px, py = bw * 0.14, bh * 0.14
                    cx1 = max(0, int(x1 - px))
                    cy1 = max(0, int(y1 - py))
                    cx2 = min(w, int(x2 + px))
                    cy2 = min(h, int(y2 + py))
                    crop_orig = img_bgr[cy1:cy2, cx1:cx2]
                    crop_enh = enh_img[cy1:cy2, cx1:cx2]

                    cp_pango, cp_civet, cp_neg = self._clip_probs([crop_orig, crop_enh])
                    # Blend crop CLIP (dominant) with full-image context
                    box_area_ratio = (bw * bh) / float(max(1, w * h))
                    w_full = 0.20 if box_area_ratio > 0.15 else 0.12
                    p_pango = (1.0 - w_full) * cp_pango + w_full * p_full_pango
                    p_civet = (1.0 - w_full) * cp_civet + w_full * p_full_civet
                    p_neg = (1.0 - w_full) * cp_neg + w_full * p_full_neg

                    # Suppress clear background / human / non-animal false positives
                    if p_neg >= 0.65 and p_neg > (p_pango + p_civet):
                        continue

                    y_type = cand["type"]
                    y_conf = cand["confidence"]
                    raw_src = cand["raw_source"]

                    if raw_src == "manhnd_pt":
                        p_yolo_cls = p_pango if y_type == "tete" else p_civet
                        other_type = "civet" if y_type == "tete" else "tete"
                        p_other_cls = p_civet if y_type == "tete" else p_pango

                        # Strong semantic disagreement -> correct class using CLIP crop evidence
                        if p_other_cls >= 0.72 and p_yolo_cls <= 0.15:
                            final_type = other_type
                            final_conf = 0.55 * p_other_cls + 0.25 * y_conf
                            src_note = "Ensemble(YOLO26n+CLIP-reclass)"
                        elif p_yolo_cls >= 0.40:
                            final_type = y_type
                            final_conf = 0.55 * y_conf + 0.45 * p_yolo_cls
                            src_note = "Ensemble(YOLO26n+CLIP)"
                        elif y_conf >= 0.65 and p_neg < 0.45:
                            # Trust strong specialized detector if not rejected as background
                            final_type = y_type
                            final_conf = 0.75 * y_conf + 0.25 * max(p_pango, p_civet)
                            src_note = "Ensemble(YOLO26n)"
                        else:
                            # Weak YOLO & uncertain CLIP -> suppress noisy box
                            continue
                    else:
                        # Box proposed by 1-class Pangolin model (my_pt):
                        # CLIP rejects non-animals (e.g. human/background) and catches obvious civet mis-proposals
                        if p_neg >= 0.58:
                            continue
                        if p_civet >= 0.78 and p_civet > p_pango * 2.0 and y_conf < 0.45:
                            final_type = "civet"
                            final_conf = 0.60 * p_civet + 0.20 * y_conf
                            src_note = "Ensemble(YOLOv8+CLIP-Civet)"
                        elif p_pango >= 0.30 or (y_conf >= 0.45 and p_neg < 0.45):
                            final_type = "tete"
                            final_conf = 0.50 * y_conf + 0.50 * max(p_pango, 1.0 - p_neg)
                            src_note = "Ensemble(YOLOv8+CLIP)"
                        else:
                            continue

                    cname = canonical_name(final_type)
                    if final_conf < conf_thresh:
                        continue
                    verified.append({
                        "box": cand["box"],
                        "confidence": round(min(0.99, final_conf), 4),
                        "class": cname,
                        "label_vi": CLASS_VI_MAP[cname],
                        "type": final_type,
                        "source": src_note,
                        "details": {
                            "yolo_conf": round(y_conf, 3),
                            "yolo_raw": raw_src,
                            "clip_crop": {"pango": round(cp_pango, 3), "civet": round(cp_civet, 3), "neg": round(cp_neg, 3)},
                        },
                    })
                else:
                    # CLIP unavailable fallback
                    if cand["confidence"] >= conf_thresh:
                        cand["source"] = cand["raw_source"]
                        verified.append(cand)

            detections = self._nms_candidates(verified, iou_thresh=0.45)

            # 3) Full-image CLIP recovery fallback if YOLO found 0 valid boxes
            if not detections and self.clip_model is not None:
                best_type = "tete" if p_full_pango >= p_full_civet else "civet"
                best_p = max(p_full_pango, p_full_civet)
                if best_p >= 0.62 and best_p > p_full_neg + 0.20:
                    cname = canonical_name(best_type)
                    detections.append({
                        "box": [round(w * 0.12, 1), round(h * 0.12, 1), round(w * 0.88, 1), round(h * 0.88, 1)],
                        "confidence": round(best_p * 0.90, 4),
                        "class": cname,
                        "label_vi": CLASS_VI_MAP[cname],
                        "type": best_type,
                        "source": "Ensemble(CLIP-Fallback)",
                        "details": {"clip_full": clip_full},
                    })

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        top_type = detections[0]["type"] if detections else "unknown"
        max_conf = detections[0]["confidence"] if detections else 0.0

        all_scores = [
            {"className": f"{d['label_vi']} ({d['class']})", "probability": d["confidence"]}
            for d in detections
        ]
        if not all_scores and clip_full:
            all_scores = [
                {"className": "Tê Tê (pangolin)", "probability": clip_full["pangolin"]},
                {"className": "Cầy Vòi Mốc (masked palm civet)", "probability": clip_full["civet"]},
                {"className": "Nền / Không có loài mục tiêu", "probability": clip_full["negative"]},
            ]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "success": True,
            "type": top_type,
            "confidence": round(float(max_conf), 4),
            "detections": detections,
            "allScores": all_scores,
            "clip_info": clip_full,
            "image_size": [w, h],
            "latency_ms": latency_ms,
            "model": mode,
        }
