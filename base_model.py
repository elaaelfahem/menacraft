class ClaimReport:
    def __init__(self, claim_image_path: str, claim_text: str):
        self.claim_image_path = claim_image_path
        self.claim_text = claim_text
        
        # Layer 1: Forensic (Pixels) - 0.0 to 1.0 (1.0 = Fraud)
        self.layer1_score = 0.0 
        self.layer1_details = {} # Store specific metrics like 'phash_match': bool, 'fft_ratio': float
        
        # Layer 2: Semantic (Physics/Context) - 0.0 to 1.0
        self.layer2_score = 0.0
        self.layer2_details = {} # Store specific details like 'dinov2_outlier_score': float, 'sam_severity': float
        
        # Layer 3: Temporal/Intelligence (Metadata) - 0.0 to 1.0
        self.layer3_score = 0.0
        self.layer3_details = {} # Store specific flags like 'exif_stripped': bool, 'gps_mismatch': bool
        
        # Layer 4: Explainability (LLM Reasoning)
        self.agent_summary = ""
        
        # Layer 5: Final Verdict
        self.final_risk_score = 0.0  # 0 to 100
        self.fraud_typology = "UNKNOWN"
        self.recommended_action = "PENDING"
