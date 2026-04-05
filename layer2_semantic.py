"""
TruthLens — Layer 2: Semantic Physics Analyst
Person 2's code (wassiLabsx/auto-claim-fraud-detection) integrated by Person 4.

Tools:
  Task 1 — DINOv2 + Mahalanobis: Does the damage look physically plausible?
  Task 2 — MobileSAM: How severe is the damage area vs. vehicle area?
  Task 3 — CLIP: Does the image match the claimant's text description?
"""

import os
import glob
import numpy as np
import torch
from PIL import Image
from base_model import ClaimReport


# ─────────────────────────────────────────────────────────────────────────────
# Shared model cache — load once, reuse across calls
# ─────────────────────────────────────────────────────────────────────────────
_dinov2_processor = None
_dinov2_model = None
_clip_processor = None
_clip_model = None
_sam_model = None

BASELINE_DIR = "baseline_data"
BASELINE_FILE = os.path.join(BASELINE_DIR, "baseline_embeddings.npy")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 1: DINOv2 + Mahalanobis Outlier Detection  (Person 2 — task1_dinov2.py)
# ─────────────────────────────────────────────────────────────────────────────
def _load_dinov2():
    global _dinov2_processor, _dinov2_model
    if _dinov2_model is None:
        from transformers import AutoImageProcessor, AutoModel
        print("  [Layer 2] Loading DINOv2 model...")
        _dinov2_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        _dinov2_model = AutoModel.from_pretrained("facebook/dinov2-small")
        _dinov2_model.eval()
    return _dinov2_processor, _dinov2_model


def _get_dinov2_embedding(image_path: str) -> np.ndarray:
    processor, model = _load_dinov2()
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :].squeeze().numpy()


def _load_baseline(query_embedding: np.ndarray):
    if os.path.exists(BASELINE_FILE):
        baseline = np.load(BASELINE_FILE)
        print(f"  [Layer 2] Loaded {baseline.shape[0]} baseline embeddings.")
        return baseline, "OK"
    print("  [Layer 2] ⚠ No baseline file — using mock baseline (fraud detection limited).")
    noise = np.random.normal(0, 0.05, (50, len(query_embedding)))
    return query_embedding + noise, "MOCK"


def _mahalanobis_score(query: np.ndarray, baseline: np.ndarray) -> float:
    from scipy.spatial.distance import mahalanobis
    mean_vec = np.mean(baseline, axis=0)
    cov = np.cov(baseline.T) + np.eye(baseline.shape[1]) * 1e-4
    cov_inv = np.linalg.inv(cov)
    distance = mahalanobis(query, mean_vec, cov_inv)
    score = 1.0 - np.exp(-distance / 25.0)
    return round(float(score), 4)


def analyze_dinov2(image_path: str) -> dict:
    try:
        query_emb = _get_dinov2_embedding(image_path)
        baseline, status = _load_baseline(query_emb)
        outlier_score = _mahalanobis_score(query_emb, baseline)

        if outlier_score < 0.3:
            label = "NORMAL — visually consistent with real crashes"
        elif outlier_score < 0.6:
            label = "SUSPICIOUS — moderate visual anomaly detected"
        else:
            label = "HIGH RISK — strong visual outlier, possible staging"

        return {
            "outlier_score": outlier_score,
            "interpretation": label,
            "status": status
        }
    except Exception as e:
        print(f"  [Layer 2] DINOv2 error: {e}")
        return {"outlier_score": 0.0, "interpretation": f"SKIPPED: {e}", "status": "ERROR"}


# ─────────────────────────────────────────────────────────────────────────────
# TASK 2: MobileSAM Damage Severity  (Person 2 — task2_sam.py)
# ─────────────────────────────────────────────────────────────────────────────
def analyze_sam(image_path: str) -> dict:
    try:
        import cv2
        from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator

        global _sam_model
        if _sam_model is None:
            checkpoint = "mobile_sam.pt"
            if not os.path.exists(checkpoint):
                print(f"  [Layer 2] ⚠ '{checkpoint}' not found — SAM returning mock score.")
                return {"severity": 0.3, "damage_ratio": 0.3,
                        "interpretation": "MOCK — mobile_sam.pt checkpoint not found", "status": "MOCK"}
            print("  [Layer 2] Loading MobileSAM model...")
            _sam_model = sam_model_registry["vit_t"](checkpoint=checkpoint)
            _sam_model.eval()

        from PIL import Image, ImageOps
        import numpy as np
        
        image_pil = Image.open(image_path)
        image_pil = ImageOps.exif_transpose(image_pil).convert("RGB")
        image = np.array(image_pil)

        mask_generator = SamAutomaticMaskGenerator(
            _sam_model, points_per_side=16,
            pred_iou_thresh=0.70, stability_score_thresh=0.70
        )
        masks = mask_generator.generate(image)

        if len(masks) < 2:
            return {"severity": 0.0, "damage_ratio": 0.0,
                    "interpretation": "UNKNOWN — not enough segments", "status": "OK"}

        total_pixels = image.shape[0] * image.shape[1]
        foreground = [m for m in masks if m["area"] < total_pixels * 0.70]
        if not foreground:
            foreground = sorted(masks, key=lambda m: m["area"], reverse=True)

        sorted_masks = sorted(foreground, key=lambda m: m["area"], reverse=True)
        car_area = sorted_masks[0]["area"]
        damage_area = sum(m["area"] for m in sorted_masks[1:])
        total = car_area + damage_area
        severity = round(damage_area / total, 4) if total > 0 else 0.0

        if severity < 0.10:
            label = "MINOR — small dent or scratch"
        elif severity < 0.30:
            label = "MODERATE — significant panel damage"
        elif severity < 0.60:
            label = "SEVERE — major structural damage"
        else:
            label = "TOTAL LOSS — extreme damage"

        return {"severity": severity, "damage_ratio": severity,
                "interpretation": label, "status": "OK"}

    except ImportError:
        print("  [Layer 2] mobile_sam not installed — SAM returning score 0.0.")
        return {"severity": 0.0, "damage_ratio": 0.0,
                "interpretation": "SKIPPED — mobile_sam package not installed", "status": "MOCK"}
    except Exception as e:
        print(f"  [Layer 2] SAM error: {e}")
        return {"severity": 0.0, "damage_ratio": 0.0,
                "interpretation": f"ERROR: {e}", "status": "ERROR"}


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3: CLIP Text-Image Consistency  (Person 2 — task3_clip.py)
# ─────────────────────────────────────────────────────────────────────────────
def _load_clip():
    global _clip_processor, _clip_model
    if _clip_model is None:
        from transformers import CLIPProcessor, CLIPModel
        print("  [Layer 2] Loading CLIP model...")
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        _clip_model.eval()
    return _clip_processor, _clip_model


ENABLE_CLIP_MODEL = False  # Set to True when you are ready to download the 600MB model!

def analyze_clip(image_path: str, claim_text: str) -> dict:
    if not ENABLE_CLIP_MODEL:
        print("  [Layer 2] ⚠ Skipping CLIP (600MB model) to save time. Returning MOCK match score.")
        return {"consistency_score": 0.85, "interpretation": "MOCK — CLIP Check Disabled", "status": "MOCK"}

    try:
        processor, model = _load_clip()
        image = Image.open(image_path).convert("RGB")
        inputs = processor(text=[claim_text], images=image,
                           return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
        logit = outputs.logits_per_image.squeeze().item()
        similarity = logit / 100.0
        score = float(np.clip((similarity + 1) / 2, 0, 1))
        score = round(score, 4)

        if score >= 0.80:
            label = "HIGH — claim text matches image well"
        elif score >= 0.60:
            label = "MODERATE — partial match, some inconsistency"
        elif score >= 0.40:
            label = "LOW — noticeable mismatch"
        else:
            label = "MISMATCH — claim text contradicts the image"

        return {"consistency_score": score, "interpretation": label, "status": "OK"}
    except Exception as e:
        print(f"  [Layer 2] CLIP error: {e}")
        return {"consistency_score": 1.0, "interpretation": f"SKIPPED: {e}", "status": "ERROR"}


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE ENTRY POINT — called by main_engine.py
# ─────────────────────────────────────────────────────────────────────────────
def analyze_physics(report: ClaimReport) -> ClaimReport:
    image_path = report.claim_image_path
    claim_text = report.claim_text

    print("  [Layer 2] Running DINOv2 outlier detection...")
    dinov2_result = analyze_dinov2(image_path)

    print("  [Layer 2] Running SAM damage segmentation...")
    sam_result = analyze_sam(image_path)

    print("  [Layer 2] Running CLIP text-image consistency...")
    clip_result = analyze_clip(image_path, claim_text)

    # Weighted fraud score
    dinov2_score      = dinov2_result["outlier_score"]
    clip_fraud_score  = 1.0 - clip_result["consistency_score"]  # low match = high fraud

    # Fix: Do not add `sam_severity` to the fraud score! Severe physical damage 
    # shouldn't inherently make the claim MORE likely to be fraudulent.
    layer2_score = (
        (dinov2_score     * 0.60) +
        (clip_fraud_score * 0.40)
    )

    report.layer2_score = round(min(layer2_score, 1.0), 4)
    report.layer2_details = {
        "dinov2_outlier_score":   dinov2_result["outlier_score"],
        "dinov2_interpretation":  dinov2_result["interpretation"],
        "sam_severity":           sam_result["severity"],
        "sam_interpretation":     sam_result["interpretation"],
        "clip_consistency":       clip_result["consistency_score"],
        "clip_interpretation":    clip_result["interpretation"],
    }

    return report
