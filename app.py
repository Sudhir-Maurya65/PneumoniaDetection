"""
Pneumonia Detection — Streamlit Frontend
Sends chest X-ray images to the FastAPI backend and visualises results.
"""

import streamlit as st
import requests
from PIL import Image
import io
import time
import plotly.graph_objects as go

# ─── Config ───────────────────────────────────────────────────────────────────
API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="PneumoScan — AI Chest X-Ray Analysis",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

  html, body, [class*="css"] {
      font-family: 'DM Sans', sans-serif;
  }

  /* ── Dark clinical background ── */
  .stApp {
      background: #0b0f1a;
      color: #e2e8f0;
  }

  /* ── Top header bar ── */
  .app-header {
      background: linear-gradient(135deg, #0d1b2a 0%, #112240 100%);
      border-bottom: 1px solid #1e3a5f;
      padding: 2rem 2.5rem 1.5rem;
      margin: -1rem -1rem 2rem -1rem;
  }
  .app-title {
      font-family: 'Syne', sans-serif;
      font-size: 2.6rem;
      font-weight: 800;
      letter-spacing: -1px;
      color: #e2f0ff;
      margin: 0;
  }
  .app-title span { color: #38bdf8; }
  .app-subtitle {
      font-size: 0.95rem;
      color: #7ea8c9;
      margin-top: 0.3rem;
      font-weight: 300;
      letter-spacing: 0.5px;
  }

  /* ── Cards ── */
  .card {
      background: #111827;
      border: 1px solid #1f2d3d;
      border-radius: 14px;
      padding: 1.5rem;
      margin-bottom: 1.2rem;
  }
  .card-title {
      font-family: 'Syne', sans-serif;
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 2px;
      text-transform: uppercase;
      color: #38bdf8;
      margin-bottom: 0.8rem;
  }

  /* ── Result badges ── */
  .badge {
      display: inline-block;
      padding: 0.35rem 1rem;
      border-radius: 999px;
      font-family: 'Syne', sans-serif;
      font-size: 0.8rem;
      font-weight: 700;
      letter-spacing: 1.5px;
      text-transform: uppercase;
  }
  .badge-low    { background: #052e16; color: #4ade80; border: 1px solid #166534; }
  .badge-medium { background: #451a03; color: #fb923c; border: 1px solid #7c2d12; }
  .badge-high   { background: #450a0a; color: #f87171; border: 1px solid #7f1d1d; }

  /* ── Confidence bar ── */
  .conf-label { font-size: 0.8rem; color: #94a3b8; margin-bottom: 0.25rem; }
  .conf-bar-track {
      background: #1e293b;
      border-radius: 999px;
      height: 10px;
      overflow: hidden;
      margin-bottom: 0.6rem;
  }
  .conf-bar-fill {
      height: 100%;
      border-radius: 999px;
      transition: width 1s ease;
  }
  .bar-normal   { background: linear-gradient(90deg, #22c55e, #86efac); }
  .bar-pneumo   { background: linear-gradient(90deg, #ef4444, #fca5a5); }

  /* ── Info pill ── */
  .info-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: #172033;
      border: 1px solid #1e3a5f;
      border-radius: 999px;
      padding: 0.25rem 0.75rem;
      font-size: 0.78rem;
      color: #7ea8c9;
      margin-right: 0.4rem;
      margin-bottom: 0.4rem;
  }

  /* ── Upload area ── */
  .stFileUploader > div {
      background: #111827 !important;
      border: 2px dashed #1e3a5f !important;
      border-radius: 14px !important;
      transition: border-color 0.3s;
  }
  .stFileUploader > div:hover {
      border-color: #38bdf8 !important;
  }

  /* ── Buttons ── */
  .stButton > button {
      background: linear-gradient(135deg, #0369a1, #0ea5e9) !important;
      color: white !important;
      border: none !important;
      border-radius: 10px !important;
      padding: 0.6rem 2rem !important;
      font-family: 'Syne', sans-serif !important;
      font-weight: 700 !important;
      letter-spacing: 1px !important;
      font-size: 0.85rem !important;
      width: 100% !important;
      margin-top: 0.5rem;
      transition: opacity 0.2s !important;
  }
  .stButton > button:hover { opacity: 0.85 !important; }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
      background: #0d1521 !important;
      border-right: 1px solid #1e2d3d !important;
  }

  /* ── Metric ── */
  .metric-box {
      background: #0d1521;
      border: 1px solid #1e3a5f;
      border-radius: 10px;
      padding: 1rem 1.2rem;
      text-align: center;
  }
  .metric-value {
      font-family: 'Syne', sans-serif;
      font-size: 1.8rem;
      font-weight: 800;
      color: #38bdf8;
  }
  .metric-label {
      font-size: 0.75rem;
      color: #64748b;
      text-transform: uppercase;
      letter-spacing: 1px;
  }

  /* ── Warning / success alerts ── */
  .alert {
      padding: 1rem 1.2rem;
      border-radius: 10px;
      font-size: 0.92rem;
      margin-bottom: 1rem;
      line-height: 1.6;
  }
  .alert-warning {
      background: #1c0a02;
      border-left: 4px solid #f97316;
      color: #fed7aa;
  }
  .alert-success {
      background: #031a0b;
      border-left: 4px solid #22c55e;
      color: #bbf7d0;
  }
  .alert-info {
      background: #0c1f35;
      border-left: 4px solid #38bdf8;
      color: #bae6fd;
  }

  /* ── Section divider ── */
  hr { border-color: #1e2d3d !important; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def check_backend():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        return r.status_code == 200, r.json() if r.status_code == 200 else {}
    except Exception:
        return False, {}


def predict(img_bytes: bytes, filename: str):
    files = {"file": (filename, img_bytes, "image/jpeg")}
    r = requests.post(f"{API_BASE}/predict", files=files, timeout=60)
    r.raise_for_status()
    return r.json()


def confidence_bar(label: str, score: float):
    pct = int(score * 100)
    cls = "bar-pneumo" if "PNEUMONIA" in label.upper() else "bar-normal"
    return f"""
<div class="conf-label">{label.replace("_", " ").title()} — {pct}%</div>
<div class="conf-bar-track">
  <div class="conf-bar-fill {cls}" style="width:{pct}%"></div>
</div>
"""


def risk_badge(risk: str):
    cls_map = {"LOW": "badge-low", "MEDIUM": "badge-medium", "HIGH": "badge-high"}
    return f'<span class="badge {cls_map.get(risk, "badge-medium")}">{risk} RISK</span>'


def make_gauge(confidence: float, is_pneumonia: bool):
    color = "#ef4444" if is_pneumonia else "#22c55e"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(confidence * 100, 1),
        number={"suffix": "%", "font": {"size": 32, "color": "#e2e8f0", "family": "Syne"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#334155", "tickfont": {"color": "#64748b", "size": 11}},
            "bar": {"color": color},
            "bgcolor": "#0d1521",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "#111827"},
                {"range": [50, 75], "color": "#1a2332"},
                {"range": [75, 100], "color": "#1e2d3d"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.85, "value": confidence * 100},
        },
    ))
    fig.update_layout(
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#e2e8f0"},
        height=240,
        margin=dict(l=20, r=20, t=20, b=10),
    )
    return fig


# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <p class="app-title">🫁 Pneumo<span>Scan</span></p>
  <p class="app-subtitle">AI-Powered Chest X-Ray Analysis &nbsp;·&nbsp; Vision Transformer (ViT) &nbsp;·&nbsp; HuggingFace</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="card-title">⚙️ System Status</p>', unsafe_allow_html=True)

    backend_ok, health = check_backend()
    if backend_ok:
        st.success("API Online")
        device = health.get("device", "cpu").upper()
        model_loaded = health.get("model_loaded", False)
        st.markdown(f"""
        <div class="info-pill">🖥️ {device}</div>
        <div class="info-pill">{'✅ Model Ready' if model_loaded else '⏳ Loading…'}</div>
        """, unsafe_allow_html=True)
    else:
        st.error("API Offline — Start the backend first")
        st.code("uvicorn backend.main:app --reload", language="bash")

    st.markdown("---")
    st.markdown('<p class="card-title">🧠 Model Info</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-pill">🤗 HuggingFace Hub</div>
    <div class="info-pill">🏛️ ViT Architecture</div>
    <div class="info-pill">🎯 Chest X-Ray Trained</div>
    """, unsafe_allow_html=True)
    st.markdown("""
    **Model ID**
    ```
    nickmuchi/vit-finetuned-chest-xray-pneumonia
    ```
    **Classes**  
    `NORMAL` · `PNEUMONIA`
    """)

    st.markdown("---")
    st.markdown('<p class="card-title">⚠️ Disclaimer</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="alert alert-warning">
    This tool is for <strong>research and educational purposes only</strong>.
    It is <strong>not</strong> a substitute for professional medical diagnosis.
    Always consult a qualified physician.
    </div>
    """, unsafe_allow_html=True)


# ─── Main Layout ──────────────────────────────────────────────────────────────
col_upload, col_results = st.columns([1, 1.2], gap="large")

with col_upload:
    st.markdown('<div class="card"><p class="card-title">📤 Upload Chest X-Ray</p>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop a JPEG/PNG chest X-ray image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption=f"📷 {uploaded.name}", use_container_width=True)
        st.markdown(f"""
        <div style="margin-top:0.8rem;">
          <div class="info-pill">📁 {uploaded.name}</div>
          <div class="info-pill">📐 {img.width}×{img.height}px</div>
          <div class="info-pill">💾 {uploaded.size/1024:.1f} KB</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded:
        analyze = st.button("🔍 Analyse X-Ray", type="primary")
    else:
        st.markdown("""
        <div class="alert alert-info">
        Upload a chest X-ray image (frontal AP or PA view) to begin analysis.
        The AI model will classify the image as <strong>Normal</strong> or <strong>Pneumonia</strong>.
        </div>
        """, unsafe_allow_html=True)
        analyze = False

# ─── Results ──────────────────────────────────────────────────────────────────
with col_results:
    st.markdown('<div class="card"><p class="card-title">📊 Analysis Results</p>', unsafe_allow_html=True)

    if uploaded and analyze:
        if not backend_ok:
            st.error("❌ Backend is offline. Please start the FastAPI server.")
        else:
            with st.spinner("Running inference…"):
                try:
                    img_bytes = io.BytesIO()
                    img.save(img_bytes, format="JPEG", quality=95)
                    result = predict(img_bytes.getvalue(), uploaded.name)

                    label       = result["label"]
                    confidence  = result["confidence"]
                    all_scores  = result["all_scores"]
                    verdict     = result["verdict"]
                    risk_level  = result["risk_level"]
                    inf_time    = result["inference_time_ms"]
                    is_pneumonia = "PNEUMONIA" in label.upper()

                    # ── Verdict Banner ──
                    alert_cls = "alert-warning" if is_pneumonia else "alert-success"
                    st.markdown(f'<div class="alert {alert_cls}">{verdict}</div>', unsafe_allow_html=True)

                    # ── Metrics Row ──
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.markdown(f"""
                        <div class="metric-box">
                          <div class="metric-value">{int(confidence*100)}%</div>
                          <div class="metric-label">Confidence</div>
                        </div>""", unsafe_allow_html=True)
                    with m2:
                        st.markdown(f"""
                        <div class="metric-box">
                          <div class="metric-value" style="font-size:1.2rem;color:{'#f87171' if is_pneumonia else '#4ade80'}">
                            {'PNEUMONIA' if is_pneumonia else 'NORMAL'}
                          </div>
                          <div class="metric-label">Prediction</div>
                        </div>""", unsafe_allow_html=True)
                    with m3:
                        st.markdown(f"""
                        <div class="metric-box">
                          <div class="metric-value" style="font-size:1rem">{inf_time:.0f}ms</div>
                          <div class="metric-label">Inference Time</div>
                        </div>""", unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    # ── Gauge ──
                    st.plotly_chart(make_gauge(confidence, is_pneumonia), use_container_width=True)

                    # ── Class Scores ──
                    st.markdown('<p class="card-title" style="margin-top:0.5rem">CLASS PROBABILITIES</p>', unsafe_allow_html=True)
                    for item in all_scores:
                        st.markdown(confidence_bar(item["label"], item["score"]), unsafe_allow_html=True)

                    # ── Risk Badge ──
                    st.markdown(f'<p>Risk Level: {risk_badge(risk_level)}</p>', unsafe_allow_html=True)

                except requests.HTTPError as e:
                    st.error(f"API error: {e.response.text}")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")
    else:
        # Placeholder state
        st.markdown("""
        <div style="text-align:center;padding:3rem 1rem;color:#334155;">
          <div style="font-size:4rem;margin-bottom:1rem">🫁</div>
          <p style="font-family:'Syne',sans-serif;font-size:1.1rem;color:#475569">
            Upload an X-ray and click <strong>Analyse</strong> to see results here.
          </p>
          <p style="font-size:0.8rem;color:#334155;margin-top:0.5rem">
            The ViT model will return class probabilities, confidence score, and risk level.
          </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ─── How it Works ─────────────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown('<p class="card-title">🔬 How It Works</p>', unsafe_allow_html=True)

h1, h2, h3, h4 = st.columns(4)
for col, icon, title, body in [
    (h1, "📤", "Upload", "Provide a frontal chest X-ray (AP/PA view) in JPEG or PNG format."),
    (h2, "🔄", "Preprocess", "The image is resized and normalised to match ViT patch embeddings (224×224)."),
    (h3, "🧠", "Inference", "A Vision Transformer fine-tuned on 5,863 chest X-rays runs the classification."),
    (h4, "📊", "Results", "Confidence scores, risk level, and a clinical verdict are returned in milliseconds."),
]:
    with col:
        st.markdown(f"""
        <div class="card" style="text-align:center;">
          <div style="font-size:2rem">{icon}</div>
          <p style="font-family:'Syne',sans-serif;font-weight:700;color:#38bdf8;margin:0.5rem 0 0.3rem">{title}</p>
          <p style="font-size:0.82rem;color:#64748b;line-height:1.5">{body}</p>
        </div>
        """, unsafe_allow_html=True)