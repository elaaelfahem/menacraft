import streamlit as st
import time
import os
import uuid
from main_engine import VerdictEngine

st.set_page_config(page_title="TruthLens | Forensic Claims Engine", page_icon="🕵️", layout="wide")

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .verdict-reject  { background: #2d0a0a; border: 1px solid #ff4444; border-radius: 8px; padding: 12px 20px; color: #ff4444; font-weight: 700; font-size: 1.1rem; text-align: center; }
    .verdict-flag    { background: #2d1f0a; border: 1px solid #ffaa00; border-radius: 8px; padding: 12px 20px; color: #ffaa00; font-weight: 700; font-size: 1.1rem; text-align: center; }
    .verdict-approve { background: #0a2d0a; border: 1px solid #00cc66; border-radius: 8px; padding: 12px 20px; color: #00cc66; font-weight: 700; font-size: 1.1rem; text-align: center; }
    .url-card { background: #1a1a2e; border-left: 3px solid #ff4444; border-radius: 4px; padding: 6px 12px; margin: 4px 0; font-size: 0.8rem; color: #aaa; word-break: break-all; }
    .layer-badge { display: inline-block; background: #16213e; border-radius: 4px; padding: 2px 8px; font-size: 0.75rem; color: #888; margin-bottom: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 🕵️ TruthLens")
st.markdown("##### 5-Layer Media Forensic Engine for Insurance Claims")
st.divider()

@st.cache_resource
def load_engine():
    return VerdictEngine()

engine = load_engine()

# ── Layout ───────────────────────────────────────────────────────────────────
col_input, col_output = st.columns([1, 1.2], gap="large")

with col_input:
    st.subheader("📋 Claim Submission")
    claim_text = st.text_area(
        "Driver's Statement",
        value="I was parked at the supermarket and someone backed into my bumper.",
        height=100
    )
    col_a, col_b = st.columns(2)
    with col_a:
        claim_date = st.text_input("Incident Date (YYYY-MM-DD)", placeholder="2026-04-01")
    with col_b:
        incident_type = st.selectbox("Incident Type", ["collision", "theft", "weather", "vandalism"])

    uploaded_file = st.file_uploader("Upload Claim Image", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        st.image(uploaded_file, caption="Submitted Evidence", use_container_width=True)

    submit_btn = st.button("🔍 Run TruthLens Analysis", type="primary", use_container_width=True)

with col_output:
    st.subheader("🔬 Forensic Pipeline Output")

    if submit_btn:
        if not uploaded_file:
            st.error("Please upload an image first.")
        else:
            with st.status("Running 5-Layer Forensic Pipeline...", expanded=True) as status:
                time.sleep(0.4)
                st.write("🔬 **Layer 1** — Pixel Forensics: FFT Frequency Analysis + ELA...")
                time.sleep(0.5)
                st.write("🚗 **Layer 2** — Semantic Physics: DINOv2 Outlier + SAM Severity...")
                time.sleep(0.5)
                st.write("📅 **Layer 3** — Temporal Audit: EXIF / GPS / Reverse Image Search...")
                time.sleep(0.8)
                st.write("⚖️ **Layer 5** — Verdict Matrix: Weighted Ensemble Score...")
                time.sleep(0.4)
                st.write("🤖 **Layer 4** — Agentic Debate: Prosecutor vs. Defender (Mistral)...")

                # Save uploaded file to disk temporarily
                temp_path = f"_tmp_claim_{uuid.uuid4().hex}_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                report = engine.process_claim(temp_path, claim_text)

                if os.path.exists(temp_path):
                    os.remove(temp_path)

                status.update(label="✅ Analysis Complete", state="complete", expanded=False)

            # ── Risk Score ────────────────────────────────────────────────
            st.markdown("### Verdict")
            m1, m2 = st.columns(2)
            m1.metric("🎯 Risk Score", f"{report.final_risk_score:.1f} / 100")
            m2.metric("🏷️ Fraud Typology", report.fraud_typology.replace("_", " "))

            if report.recommended_action == "REJECT":
                st.markdown('<div class="verdict-reject">🚫 ACTION: REJECT — Forward to Investigation Unit</div>', unsafe_allow_html=True)
            elif report.recommended_action == "FLAG_FOR_REVIEW":
                st.markdown('<div class="verdict-flag">⚠️ ACTION: FLAG FOR MANUAL REVIEW</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="verdict-approve">✅ ACTION: AUTO-APPROVE</div>', unsafe_allow_html=True)

            st.divider()

            # ── Layer Scores ──────────────────────────────────────────────
            st.markdown("### Layer Scores")
            lc1, lc2, lc3 = st.columns(3)
            lc1.metric("Layer 1 · Pixels", f"{report.layer1_score:.2f}")
            lc2.metric("Layer 2 · Physics", f"{report.layer2_score:.2f}")
            lc3.metric("Layer 3 · Metadata", f"{report.layer3_score:.2f}")

            # ── Reverse Image Search Results ──────────────────────────────
            reverse_status = report.layer3_details.get("reverse_search_status", "")
            if reverse_status and "SKIPPED" not in reverse_status:
                st.markdown("### 🌐 Reverse Image Search")
                if report.layer3_details.get("reverse_search_score", 0) >= 0.75:
                    st.error(f"**{reverse_status}**")
                else:
                    st.success(f"**{reverse_status}**")

                matching_urls = report.layer3_details.get("matching_urls", [])
                page_urls = report.layer3_details.get("page_urls", [])
                if matching_urls:
                    st.markdown("**Exact Matches Found Online:**")
                    for url in matching_urls[:5]:
                        st.markdown(f'<div class="url-card">🔗 {url}</div>', unsafe_allow_html=True)
                if page_urls:
                    st.markdown("**Pages Containing This Image:**")
                    for url in page_urls[:3]:
                        st.markdown(f'<div class="url-card">📄 {url}</div>', unsafe_allow_html=True)

            # ── Layer 3 EXIF Flags ────────────────────────────────────────
            exif_flags = report.layer3_details.get("flags", [])
            if exif_flags:
                st.markdown("### 📅 Metadata Flags")
                for flag in exif_flags:
                    st.warning(f"⚠️ {flag}")

            # ── AI Autopsy ────────────────────────────────────────────────
            st.markdown("### 🤖 AI Forensic Autopsy (Mistral)")
            st.info(report.agent_summary)

            # ── Raw Data Expander ─────────────────────────────────────────
            with st.expander("📦 Show Raw Layer Analytics"):
                st.json({
                    "Layer 1 Score": report.layer1_score,
                    "Layer 1 Details": report.layer1_details,
                    "Layer 2 Score": report.layer2_score,
                    "Layer 2 Details": report.layer2_details,
                    "Layer 3 Score": report.layer3_score,
                    "Layer 3 Details": report.layer3_details,
                })
