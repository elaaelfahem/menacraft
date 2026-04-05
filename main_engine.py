from base_model import ClaimReport
import layer4_explainability

# Importing teammate modules (currently using the mock files we created)
import layer1_forensics as p1
import layer2_semantic as p2
import layer3_intelligence as p3

class VerdictEngine:
    def __init__(self):
        # Configurable thresholds & weights
        self.weights = {
            'layer1': 0.4, # Forensics (Pixels) weight
            'layer2': 0.3, # Semantic Physics weight
            'layer3': 0.3  # Metadata & Context weight
        }

    def calculate_risk(self, report: ClaimReport) -> float:
        """
        Layer 5: Decision math combining signals from earlier layers.
        """
        # Absolute overrides / red flags (order matters — first match wins)
        if report.layer1_details.get('phash_match') == True:
            return 100.0  # Instant fraud: exact image in local fraud DB

        if report.layer3_details.get('reverse_search_score', 0.0) >= 1.0:
            return 100.0  # Instant fraud: exact image found on the internet

        if report.layer3_details.get('reverse_search_score', 0.0) >= 0.75:
            return 95.0   # Very strong signal: visually near-identical image online

        if report.layer3_details.get('exif_stripped') == True and report.layer1_score > 0.9:
            return 95.0  # Missing metadata + Fake pixels

        # Weighted Ensemble calculation
        base_risk = (
            (report.layer1_score * self.weights['layer1']) +
            (report.layer2_score * self.weights['layer2']) +
            (report.layer3_score * self.weights['layer3'])
        ) * 100

        return min(base_risk, 100.0)

    def classify_typology(self, report: ClaimReport) -> str:
        """
        Assigns a descriptive 'Fraud Typology' label.
        """
        if report.final_risk_score < 30:
            return "AUTHENTIC"

        if report.layer3_details.get('reverse_search_score', 0.0) >= 1.0:
            return "FRAUD: RECYCLED_IMAGE_FOUND_ONLINE"

        if report.layer3_details.get('reverse_search_score', 0.0) >= 0.75:
            return "FRAUD: VISUALLY_SIMILAR_IMAGE_ONLINE"

        if report.layer1_details.get('phash_match') == True:
            return "FRAUD: RECYCLED_IMAGE"

        if report.layer1_score > 0.8:
            return "FRAUD: AI_GENERATED_OR_EDITED"

        if report.layer2_score > 0.8:
            return "FRAUD: PHYSICAL_INCONSISTENCY"

        if report.layer3_score > 0.8:
            return "FRAUD: METADATA_MISMATCH"

        return "SUSPICIOUS: ANOMALIES_DETECTED"

    def determine_action(self, score: float) -> str:
        """
        Business Logic routing for recommended action.
        """
        if score > 70:
            return "REJECT"
        elif score > 30:
            return "FLAG_FOR_REVIEW"
        return "AUTO_APPROVE"

    def process_claim(self, claim_image: str, claim_text: str) -> ClaimReport:
        """
        The Master Pipeline - runs the components in sequence.
        """
        print(f"\n--- Starting TruthLens Pipeline for: '{claim_image}' ---")
        report = ClaimReport(claim_image_path=claim_image, claim_text=claim_text)
        
        # 1. LAYER 1: Forensics (Person 1)
        print("Layer 1: Analyzing Pixel Integrity (FFT/ELA)...")
        report = p1.analyze_pixels(report)
        
        # 2. LAYER 2: Semantics (Person 2)
        print("Layer 2: Analyzing Semantic Physics (DINOv2/SAM)...")
        report = p2.analyze_physics(report)
        
        # 3. LAYER 3: History (Person 3)
        print("Layer 3: Auditing Metadata (EXIF/GPS)...")
        report = p3.check_provenance(report)
        
        # 4. LAYER 5: Verdict Engine calculates initial risk
        print("Layer 5: Calculating VerdictMatrix Ensemble...")
        report.final_risk_score = self.calculate_risk(report)
        report.fraud_typology = self.classify_typology(report)
        report.recommended_action = self.determine_action(report.final_risk_score)
        
        # 5. LAYER 4: Explainability Agents
        print("Layer 4: Passing to LLM Prosecutor/Defender...")
        report.agent_summary = layer4_explainability.generate_forensic_autopsy(report)
        
        # Output the result
        print("\n===============================")
        print("      TRUTHLENS VERDICT        ")
        print("===============================")
        print(f"Risk Score:   {report.final_risk_score:.2f} / 100")
        print(f"Typology:     {report.fraud_typology}")
        print(f"Action:       {report.recommended_action}")
        print("===============================")
        print("\n[AI Forensic Autopsy Summary]:")
        print(report.agent_summary)
        print("===============================\n")
        
        return report

if __name__ == "__main__":
    engine = VerdictEngine()
    
    # Run the Test Bench setup with Demo 1
    engine.process_claim("demo_crash_ai_gen.jpg", "Hit a pole while reversing in the parking lot.")
