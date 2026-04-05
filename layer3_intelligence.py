"""
ARBITER Temporal & Geospatial Forensics Agent — by Person 3 (azizhraghi)
Integrated into TruthLens pipeline by Person 4.
"""

import io
import os
import base64
from datetime import datetime
from PIL import Image
import piexif

from base_model import ClaimReport


def run_temporal_analysis(image: Image.Image, claim_date: str = None,
                           claim_location: str = None) -> dict:
    exif_data = _extract_exif(image)
    timestamp_result = _analyze_timestamp(exif_data, claim_date)
    gps_result = _analyze_gps(exif_data, claim_location)
    metadata_result = _analyze_metadata_integrity(exif_data, image)

    scores = [timestamp_result["fraud_score"],
              gps_result["fraud_score"],
              metadata_result["fraud_score"]]
    combined_score = max(scores) * 0.6 + sum(scores) / len(scores) * 0.4

    flags = []
    if timestamp_result["fraud_score"] > 0.4:
        flags.append(timestamp_result.get("flag", "Timestamp anomaly"))
    if gps_result["fraud_score"] > 0.4:
        flags.append(gps_result.get("flag", "GPS anomaly"))
    if metadata_result["fraud_score"] > 0.4:
        flags.append(metadata_result.get("flag", "Metadata stripped"))

    return {
        "fraud_score": round(min(combined_score, 1.0), 3),
        "label": _score_label(combined_score),
        "flags": flags,
        "timestamp": timestamp_result,
        "gps": gps_result,
        "metadata_integrity": metadata_result,
        "raw_exif_summary": _summarize_exif(exif_data),
        "method": "EXIF DateTimeOriginal + GPS + Metadata integrity analysis"
    }


def _extract_exif(image: Image.Image) -> dict:
    result = {
        "datetime_original": None,
        "datetime_digitized": None,
        "gps_lat": None,
        "gps_lon": None,
        "make": None,
        "model": None,
        "software": None,
        "has_exif": False,
        "has_gps": False,
    }
    try:
        exif_bytes = image.info.get("exif", b"")
        if not exif_bytes:
            return result
        exif_dict = piexif.load(exif_bytes)
        result["has_exif"] = True
        exif_ifd = exif_dict.get("Exif", {})
        dt_orig = exif_ifd.get(piexif.ExifIFD.DateTimeOriginal)
        if dt_orig:
            result["datetime_original"] = dt_orig.decode() if isinstance(dt_orig, bytes) else str(dt_orig)
        ifd0 = exif_dict.get("0th", {})
        make = ifd0.get(piexif.ImageIFD.Make)
        model = ifd0.get(piexif.ImageIFD.Model)
        software = ifd0.get(piexif.ImageIFD.Software)
        result["make"] = make.decode().strip('\x00') if isinstance(make, bytes) else str(make) if make else None
        result["model"] = model.decode().strip('\x00') if isinstance(model, bytes) else str(model) if model else None
        result["software"] = software.decode().strip('\x00') if isinstance(software, bytes) else str(software) if software else None
        gps_ifd = exif_dict.get("GPS", {})
        if gps_ifd:
            result["has_gps"] = True
            lat = _convert_gps(gps_ifd.get(piexif.GPSIFD.GPSLatitude),
                               gps_ifd.get(piexif.GPSIFD.GPSLatitudeRef, b'N'))
            lon = _convert_gps(gps_ifd.get(piexif.GPSIFD.GPSLongitude),
                               gps_ifd.get(piexif.GPSIFD.GPSLongitudeRef, b'E'))
            result["gps_lat"] = lat
            result["gps_lon"] = lon
    except Exception:
        pass
    return result


def _convert_gps(coord, ref) -> float:
    if not coord:
        return None
    try:
        degrees = coord[0][0] / coord[0][1]
        minutes = coord[1][0] / coord[1][1] / 60
        seconds = coord[2][0] / coord[2][1] / 3600
        decimal = degrees + minutes + seconds
        ref_str = ref.decode() if isinstance(ref, bytes) else str(ref)
        if ref_str in ['S', 'W']:
            decimal = -decimal
        return round(decimal, 6)
    except Exception:
        return None


def _analyze_timestamp(exif_data: dict, claim_date: str = None) -> dict:
    if not exif_data["has_exif"]:
        return {
            "fraud_score": 0.25, # Lowered from 0.65 to accommodate Facebook/WhatsApp
            "flag": "No EXIF data — metadata stripped (common in social media)",
            "datetime_original": None,
            "interpretation": "Absence of EXIF suggests social media sharing or scrubbing"
        }
    if not exif_data["datetime_original"]:
        return {
            "fraud_score": 0.5,
            "flag": "DateTimeOriginal missing from EXIF",
            "datetime_original": None,
            "interpretation": "Photo capture timestamp is unavailable"
        }
    dt_str = exif_data["datetime_original"]
    fraud_score = 0.0
    flag = None
    interpretation = f"Photo taken: {dt_str}"
    try:
        photo_dt = datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
        if claim_date:
            claim_dt = datetime.strptime(claim_date, "%Y-%m-%d")
            days_diff = (claim_dt - photo_dt).days
            if days_diff < 0:
                fraud_score = 0.8
                flag = f"Photo timestamp is {abs(days_diff)} days AFTER claim date"
                interpretation = "Image appears to postdate the reported incident"
            elif days_diff > 30:
                fraud_score = 0.75
                flag = f"Photo taken {days_diff} days before claimed incident — possible pre-existing damage"
                interpretation = "This photo may show pre-existing damage"
            elif days_diff > 7:
                fraud_score = 0.35
                flag = f"Photo taken {days_diff} days before claim submission"
                interpretation = "Minor temporal discrepancy"
        else:
            now = datetime.now()
            age_days = (now - photo_dt).days
            if age_days > 365:
                fraud_score = 0.4
                flag = f"Photo is {age_days} days old — possibly recycled"
    except ValueError:
        fraud_score = 0.3
        interpretation = "Could not parse timestamp format"
    return {
        "fraud_score": round(fraud_score, 3),
        "flag": flag,
        "datetime_original": dt_str,
        "interpretation": interpretation
    }


def _analyze_gps(exif_data: dict, claim_location: str = None) -> dict:
    if not exif_data["has_gps"]:
        return {
            "fraud_score": 0.3,
            "flag": "No GPS data in image",
            "coordinates": None,
            "interpretation": "Cannot verify incident location"
        }
    lat = exif_data["gps_lat"]
    lon = exif_data["gps_lon"]
    if lat is None or lon is None:
        return {
            "fraud_score": 0.3,
            "flag": "GPS data present but coordinates invalid",
            "coordinates": None,
            "interpretation": "GPS tags found but unreadable"
        }
    coords_str = f"{lat:.4f}, {lon:.4f}"
    fraud_score = 0.0
    flag = None
    interpretation = f"Image captured at: {coords_str}"
    if abs(lat) < 0.01 and abs(lon) < 0.01:
        fraud_score = 0.8
        flag = "GPS coordinates are 0,0 — likely spoofed"
        interpretation = "Null Island coordinates detected"
    return {
        "fraud_score": round(fraud_score, 3),
        "flag": flag,
        "coordinates": {"lat": lat, "lon": lon},
        "coordinates_str": coords_str,
        "interpretation": interpretation
    }


def _analyze_metadata_integrity(exif_data: dict, image: Image.Image) -> dict:
    score = 0.0
    flags = []
    if not exif_data["has_exif"]:
        score += 0.2
        flags.append("No EXIF data detected (possible social media download)")
    suspicious_software = ["photoshop", "gimp", "lightroom", "midjourney",
                           "stable diffusion", "dall-e", "adobe", "canva"]
    sw = (exif_data.get("software") or "").lower()
    for s in suspicious_software:
        if s in sw:
            score += 0.6
            flags.append(f"Editing software detected: {exif_data['software']}")
            break
    if exif_data["has_exif"] and not exif_data["make"]:
        score += 0.25
        flags.append("Camera make/model missing")
    return {
        "fraud_score": round(min(score, 1.0), 3),
        "flag": "; ".join(flags) if flags else None,
        "has_exif": exif_data["has_exif"],
        "camera": f"{exif_data.get('make', '')} {exif_data.get('model', '')}".strip() or None,
        "software": exif_data.get("software"),
        "interpretation": "Metadata intact" if score < 0.2 else "; ".join(flags)
    }


def _summarize_exif(exif_data: dict) -> dict:
    return {
        "has_exif": exif_data["has_exif"],
        "has_gps": exif_data["has_gps"],
        "capture_time": exif_data.get("datetime_original"),
        "camera": f"{exif_data.get('make') or ''} {exif_data.get('model') or ''}".strip() or "Unknown",
        "software": exif_data.get("software", "None")
    }


def _score_label(score: float) -> str:
    if score >= 0.75:
        return "HIGH_RISK"
    elif score >= 0.45:
        return "MEDIUM_RISK"
    elif score >= 0.2:
        return "LOW_RISK"
    else:
        return "CLEAN"


# =========================================================================
# REVERSE IMAGE SEARCH — Detect images stolen from Google/news sites
# =========================================================================
def reverse_image_search(image_path: str) -> dict:
    """
    Uses Google Vision API Web Detection to check if the image
    already exists somewhere on the internet.
    Requires GOOGLE_VISION_API_KEY in environment variables.
    Returns a fraud_score and a list of matching URLs.
    """
    api_key = os.environ.get("GOOGLE_VISION_API_KEY")
    if not api_key:
        return {
            "fraud_score": 0.0,
            "status": "SKIPPED — No GOOGLE_VISION_API_KEY set",
            "matching_urls": [],
            "pages_found": 0
        }

    try:
        import urllib.request
        import json

        # Read and base64-encode the image
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

        # Build the Vision API request payload
        payload = json.dumps({
            "requests": [{
                "image": {"content": image_b64},
                "features": [{"type": "WEB_DETECTION", "maxResults": 10}]
            }]
        }).encode("utf-8")

        url = f"https://vision.googleapis.com/v1/images:annotate?key={api_key}"
        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read())

        web = result["responses"][0].get("webDetection", {})
        full_matches = web.get("fullMatchingImages", [])
        partial_matches = web.get("partialMatchingImages", [])
        pages = web.get("pagesWithMatchingImages", [])

        matching_urls = [m["url"] for m in full_matches]
        partial_urls = [m["url"] for m in partial_matches[:3]]
        page_urls = [p["url"] for p in pages[:3]]

        # Score logic: full match = definite recycled, partial = suspicious
        if len(full_matches) > 0:
            fraud_score = 1.0  # Exact image found online = instant red flag
            status = f"RECYCLED — Exact image found on {len(full_matches)} URL(s) online"
        elif len(partial_matches) > 2:
            fraud_score = 0.75
            status = f"SUSPICIOUS — Image visually similar to {len(partial_matches)} online images"
        elif len(pages) > 0:
            fraud_score = 0.5
            status = f"POSSIBLE RECYCLED — Image appears on {len(pages)} web page(s)"
        else:
            fraud_score = 0.0
            status = "CLEAN — No online matches found"

        return {
            "fraud_score": round(fraud_score, 3),
            "status": status,
            "matching_urls": matching_urls,
            "partial_urls": partial_urls,
            "page_urls": page_urls,
            "pages_found": len(pages)
        }

    except Exception as e:
        return {
            "fraud_score": 0.0,
            "status": f"ERROR — {str(e)}",
            "matching_urls": [],
            "pages_found": 0
        }


# =========================================================================
# THE CTO ADAPTER: Connecting Person 3's logic to the Verdict Engine
# =========================================================================
def check_provenance(report: ClaimReport) -> ClaimReport:
    """
    Entry point for the TruthLens Pipeline.
    Loads the image from disk, runs Person 3's temporal analysis +
    reverse image search, and maps the results into the ClaimReport interface.
    """
    try:
        from PIL import Image as PILImage
        image = PILImage.open(report.claim_image_path)
        result = run_temporal_analysis(image)
    except Exception as e:
        print(f"[Layer 3 Warning]: Could not open image for EXIF analysis: {e}")
        report.layer3_score = 0.5
        report.layer3_details = {"error": str(e), "exif_stripped": True, "gps_mismatch": False}
        return report

    # Run reverse image search
    print("  [Layer 3] Running reverse image search via Google Vision...")
    reverse_result = reverse_image_search(report.claim_image_path)

    # Combine temporal score with reverse image search score
    # If image is found online, that DOMINATES — override the score
    temporal_score = result["fraud_score"]
    reverse_score = reverse_result["fraud_score"]
    combined_score = max(temporal_score, reverse_score)  # worst signal wins

    report.layer3_score = round(min(combined_score, 1.0), 3)
    report.layer3_details = {
        "label": result["label"],
        "flags": result["flags"],
        "exif_stripped": not result["metadata_integrity"]["has_exif"],
        "gps_mismatch": result["gps"].get("fraud_score", 0) > 0.5,
        "timestamp_flag": result["timestamp"].get("flag"),
        "gps_flag": result["gps"].get("flag"),
        "metadata_flag": result["metadata_integrity"].get("flag"),
        "camera": result["metadata_integrity"].get("camera"),
        "software": result["metadata_integrity"].get("software"),
        "raw_exif": result["raw_exif_summary"],
        # Reverse image search results
        "reverse_search_status": reverse_result["status"],
        "reverse_search_score": reverse_score,
        "matching_urls": reverse_result.get("matching_urls", []),
        "page_urls": reverse_result.get("page_urls", []),
    }

    return report
