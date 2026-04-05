import os
import json
import numpy as np
import cv2
from PIL import Image, ImageChops, ImageStat
import imagehash
import argparse
from PIL import ImageEnhance

import uuid
from base_model import ClaimReport

def analyze_fft(image_path):
    """
    Analyzes the frequency spectrum of the image to detect AI generation artifacts.
    Returns: Float 0-1 (higher implies stronger AI characteristics)
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    # Compute FFT
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
    
    # Analyze high-frequency characteristics
    h, w = magnitude_spectrum.shape
    r = min(h, w) // 4
    # Create mask for high frequencies (block out the center low-freq circle)
    Y, X = np.ogrid[:h, :w]
    center_y, center_x = h // 2, w // 2
    mask = ((X - center_x) ** 2 + (Y - center_y) ** 2) > r ** 2
    
    high_freq_spectrum = magnitude_spectrum[mask]
    
    # Calculate variance of high frequencies as a simple artifact metric
    if len(high_freq_spectrum) == 0:
        return 0.0
        
    variance = np.var(high_freq_spectrum)
    
    # Normalize variance to a 0-1 score (adjusted for Facebook/Messenger compression)
    variance_min = 250.0
    variance_max = 600.0
    
    score = (variance - variance_min) / (variance_max - variance_min)
    return float(np.clip(score, 0.0, 1.0))

def analyze_ela(image_path, quality_resave=90):
    """
    Error Level Analysis to detect Photoshop/editing modifications.
    Returns: Float 0-1 (higher implies higher likelihood of editing/splicing)
    """
    original = Image.open(image_path).convert('RGB')
    
    # Save temporarily to a lower quality JPEG to expose compression differences
    temp_path = f"temp_ela_{uuid.uuid4().hex}.jpg"
    original.save(temp_path, "JPEG", quality=quality_resave)
    
    resaved = Image.open(temp_path)
    
    # Calculate difference
    diff = ImageChops.difference(original, resaved)
    
    # Enhance difference to see it clearer (optional, but good for scoring)
    extrema = diff.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    if max_diff == 0:
        max_diff = 1
    scale = 255.0 / max_diff
    enhancer = ImageEnhance.Brightness(diff)
    diff = enhancer.enhance(scale)
    
    # Clean up
    if os.path.exists(temp_path):
        os.remove(temp_path)
    
    # Evaluate score:
    stat = ImageStat.Stat(diff)
    std_dev = max(stat.stddev)
    
    # Normalize (adjusted for social media heavy JPEG artifacts)
    std_min = 40.0
    std_max = 120.0
    
    score = (std_dev - std_min) / (std_max - std_min)
    return float(np.clip(score, 0.0, 1.0))

def analyze_phash(image_path, db_path="fraud_db.json"):
    """
    Computes perceptual hash to detect duplicates in a database.
    Returns: Float 0-1 (1.0 = exact duplicate found, 0.0 = totally unique)
    """
    if not os.path.exists(db_path):
        # No DB, cannot find duplicates
        return 0.0
        
    with open(db_path, "r") as f:
        fraud_db = json.load(f)
        
    if not fraud_db:
        return 0.0
        
    img = Image.open(image_path).convert('RGB')
    current_hash = imagehash.phash(img)
    
    min_distance = float('inf')
    
    for filename, hash_str in fraud_db.items():
        db_hash = imagehash.hex_to_hash(hash_str)
        distance = current_hash - db_hash
        if distance < min_distance:
            min_distance = distance
            
    # Normalize distance to score.
    max_threshold = 15.0
    if min_distance > max_threshold:
        return 0.0
        
    score = 1.0 - (min_distance / max_threshold)
    return float(np.clip(score, 0.0, 1.0))

def generate_report(image_path, db_path="fraud_db.json"):
    """
    Person 1's original function: Combines all Layer 1 forensics into a unified report and score.
    """
    try:
        fft_score = analyze_fft(image_path)
        ela_score = analyze_ela(image_path)
        phash_score = analyze_phash(image_path, db_path)
    except Exception as e:
        print(f"Error in Layer 1 Analysis: {e}")
        return {
            "verdict": "Error processing image",
            "fraud_score": 0.0,
            "details": {"error": str(e), "phash_duplicate_score": 0.0}
        }
    
    # Weighted fusion
    if phash_score > 0.8:
        final_fraud_score = phash_score
    else:
        final_fraud_score = (fft_score * 0.4) + (ela_score * 0.6)
        
    final_fraud_score = float(np.clip(final_fraud_score, 0.0, 1.0))
    
    return {
        "verdict": "Synthetic/Edited" if final_fraud_score > 0.5 else "Likely Authentic",
        "fraud_score": round(final_fraud_score, 4),
        "details": {
            "fft_ai_artifact_score": round(fft_score, 4),
            "ela_tampering_score": round(ela_score, 4),
            "phash_duplicate_score": round(phash_score, 4)
        }
    }


# =========================================================================
# THE CTO ADAPTER: Connecting Person 1's logic to your Verdict Engine Interface
# =========================================================================
def analyze_pixels(report: ClaimReport) -> ClaimReport:
    """
    Entry point for the TruthLens Pipeline!
    """
    # 1. Run Person 1's logic
    result = generate_report(report.claim_image_path)
    
    # 2. Map to our unified architecture ClaimReport object
    report.layer1_score = result["fraud_score"]
    report.layer1_details = result["details"]
    
    # 3. Pull out the specific `phash_match` boolean your Verdict Engine looks for
    phash_score = result["details"].get("phash_duplicate_score", 0.0)
    report.layer1_details["phash_match"] = bool(phash_score >= 0.8)
    
    return report
