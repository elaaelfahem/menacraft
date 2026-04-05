import os
import json
import urllib.request
from dotenv import load_dotenv

load_dotenv()

def generate_forensic_autopsy(report):
    """
    Acts as the Layer 4 Prosecutor and Defender, analyzing the scores and providing physical logic.
    Expects a ClaimReport object.
    Now powered by Mistral AI.
    """
    system_prompt = """You are a Senior Digital Forensic Analyst specializing in insurance fraud. Your task is to analyze a claim based on four distinct data streams:
1. Pixel Integrity (Layer 1): FFT/ELA results indicating AI generation or Photoshop.
2. Semantic Physics (Layer 2): DINOv2 texture anomalies and SAM damage-to-vehicle ratios.
3. Contextual History (Layer 3): pHash matches, EXIF metadata, and GPS consistency.
4. User Claim: The text description provided by the claimant.

Your Role:
- Act as a Prosecutor: Find reasons why these signals suggest fraud. Use technical terms like "FFT Checkerboard Artifacts" or "Compression Histograms".
- Act as a Defender: Find legitimate reasons why these signals might be false positives (e.g., social media compression, low light).
- Final Verdict: Synthesize the evidence into a clear, bulleted 'Forensic Autopsy' format. Start the Forensic Autopsy section directly, explicitly noting the conclusion in your findings.
"""

    prompt = f"""
Claim Details:
[Claim Text]: "{report.claim_text}"

Score Data:
- Layer 1 Score (Pixel Integrity Risk): {report.layer1_score}
- Layer 2 Score (Semantic Physics Risk): {report.layer2_score}
- Layer 3 Score (Contextual History Risk): {report.layer3_score}

Layer Analytics Dictionary Responses:
- Layer 1 Details: {report.layer1_details}
- Layer 2 Details: {report.layer2_details}
- Layer 3 Details: {report.layer3_details}

Ensemble Verdict Calculated (Risk Score): {report.final_risk_score}/100
Ensemble Typology Calculated: {report.fraud_typology}

Based on these signals, construct a compelling Forensic Autopsy debating whether this is fraudulent.
"""

    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        return "[Error]: MISTRAL_API_KEY is missing from your .env file. Please add it to see the AI Autopsy."

    payload = json.dumps({
        "model": "mistral-large-latest",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
    }).encode('utf-8')
    
    req = urllib.request.Request(
        "https://api.mistral.ai/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        method="POST"
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read())
            return result["choices"][0]["message"]["content"]
    except Exception as e:
        err_msg = str(e)
        if hasattr(e, 'read'):
            err_msg += f" - {e.read().decode('utf-8')}"
        return f"[Error connecting to Mistral API]: {err_msg}"
