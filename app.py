import os
import tempfile
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="HelmetVision | Safety Helmet Detection",
    page_icon="🪖",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "best.pt"
MODEL_METRICS = {
    "Precision": 95.5,
    "Recall": 90.8,
    "mAP@50": 94.4,
}

# ------------------------------------------------------------------
# Custom CSS
# ------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

/* hide default streamlit chrome */
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1250px; }

/* app background */
.stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(255,170,0,0.10), transparent 40%),
        radial-gradient(circle at 85% 20%, rgba(0,153,255,0.10), transparent 40%),
        #0b1220;
    color: #e8edf7;
}

/* hero */
.hero {
    position: relative;
    overflow: hidden;
    padding: 3.2rem 2.5rem;
    border-radius: 28px;
    background: linear-gradient(135deg, #111b33 0%, #1a2a52 50%, #2b1f0a 100%);
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 20px 60px rgba(0,0,0,0.45);
    margin-bottom: 1.8rem;
}
.hero::before {
    content: "";
    position: absolute; top: -80px; right: -80px;
    width: 320px; height: 320px; border-radius: 50%;
    background: radial-gradient(circle, rgba(255,184,0,0.35), transparent 70%);
    animation: pulse 5s ease-in-out infinite;
}
.hero::after {
    content: "";
    position: absolute; bottom: -100px; left: -60px;
    width: 300px; height: 300px; border-radius: 50%;
    background: radial-gradient(circle, rgba(0,150,255,0.30), transparent 70%);
    animation: pulse 6s ease-in-out infinite reverse;
}
@keyframes pulse { 0%,100% { transform: scale(1); opacity: .8; } 50% { transform: scale(1.2); opacity: 1; } }
@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-12px); } }
@keyframes fadeUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }

.hero-inner { position: relative; z-index: 2; display: flex; align-items: center; justify-content: space-between; gap: 2rem; flex-wrap: wrap; }
.hero-text { animation: fadeUp .8s ease both; max-width: 680px; }
.badge {
    display: inline-block; padding: .35rem .9rem; border-radius: 999px;
    background: rgba(255,184,0,0.15); color: #ffb800; font-size: .8rem; font-weight: 600;
    border: 1px solid rgba(255,184,0,0.35); margin-bottom: 1rem; letter-spacing: .5px;
}
.hero h1 {
    font-size: 3.2rem; font-weight: 800; line-height: 1.1; margin: 0 0 .8rem 0;
    background: linear-gradient(90deg, #ffffff, #ffb800);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { font-size: 1.05rem; color: #b9c4dc; margin: 0; line-height: 1.7; }
.hero-emoji { font-size: 8rem; animation: float 3.5s ease-in-out infinite; filter: drop-shadow(0 15px 25px rgba(255,184,0,.35)); }

/* metric cards */
.metric-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px; padding: 1.3rem 1rem; text-align: center;
    backdrop-filter: blur(8px);
    transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
    animation: fadeUp .8s ease both;
}
.metric-card:hover { transform: translateY(-6px); border-color: #ffb800; box-shadow: 0 12px 30px rgba(255,184,0,.15); }
.metric-value { font-size: 2.1rem; font-weight: 800; color: #ffb800; }
.metric-label { font-size: .85rem; color: #9fb0d0; font-weight: 500; letter-spacing: .5px; }

.section-title { font-size: 1.5rem; font-weight: 700; margin: 2rem 0 1rem 0; color: #fff; }
.section-title span { color: #ffb800; }

/* result panels */
.panel-title {
    font-weight: 600; font-size: 1rem; color: #ffb800; margin-bottom: .6rem;
    padding-left: .6rem; border-left: 4px solid #ffb800;
}
.status-ok {
    padding: 1rem 1.3rem; border-radius: 16px;
    background: linear-gradient(90deg, rgba(0,200,120,.18), rgba(0,200,120,.05));
    border: 1px solid rgba(0,200,120,.4); color: #6dffb8; font-weight: 600;
}
.status-warn {
    padding: 1rem 1.3rem; border-radius: 16px;
    background: linear-gradient(90deg, rgba(255,90,90,.18), rgba(255,90,90,.05));
    border: 1px solid rgba(255,90,90,.4); color: #ff9d9d; font-weight: 600;
}

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 10px; background: rgba(255,255,255,0.04); padding: 8px; border-radius: 16px; }
.stTabs [data-baseweb="tab"] { border-radius: 12px; padding: 10px 22px; font-weight: 600; color: #b9c4dc; }
.stTabs [aria-selected="true"] { background: linear-gradient(90deg, #ffb800, #ff8a00) !important; color: #111 !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* top header / navbar */
header[data-testid="stHeader"] {
    background: rgba(11,18,32,0.85) !important;
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(255,255,255,0.06);
}
header[data-testid="stHeader"] *,
[data-testid="stToolbar"] *,
[data-testid="stToolbar"] button { color: #e8edf7 !important; }
[data-testid="stDecoration"] { background: linear-gradient(90deg, #ffb800, #ff8a00) !important; }

/* sidebar */
section[data-testid="stSidebar"] { background: #0e1730; border-right: 1px solid rgba(255,255,255,0.06); }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #ffb800 !important; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * { color: #dbe4f7 !important; }

/* general text + widget labels in main area */
.stApp label, .stApp [data-testid="stWidgetLabel"] *,
.stApp p, .stApp li { color: #e8edf7; }
[data-testid="stCaptionContainer"] { color: #9fb0d0 !important; }

/* uploader text */
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploaderDropzoneInstructions"] * { color: #b9c4dc !important; }
[data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #ffb800, #ff8a00) !important; color: #111 !important; border: none !important;
}
[data-testid="stFileUploader"] button * { color: #111 !important; }

/* info boxes */
[data-testid="stAlert"] { background: rgba(0,153,255,0.10); border: 1px solid rgba(0,153,255,0.3); border-radius: 14px; }
[data-testid="stAlert"] * { color: #cfe6ff !important; }

/* camera input */
[data-testid="stCameraInput"] * { color: #e8edf7; }

/* buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #ffb800, #ff8a00); color: #111; font-weight: 700;
    border: none; border-radius: 12px; padding: .6rem 1.6rem; transition: all .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(255,138,0,.4); color: #000; }

/* uploader */
[data-testid="stFileUploader"] section {
    background: rgba(255,255,255,0.03); border: 2px dashed rgba(255,184,0,.45); border-radius: 18px;
}
.footer { text-align: center; color: #6f7fa3; margin-top: 3rem; font-size: .85rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


if not os.path.exists(MODEL_PATH):
    st.error(f"Model file `{MODEL_PATH}` not found. Put best.pt next to app.py.")
    st.stop()

model = load_model()

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    conf = st.slider("Confidence threshold", 0.10, 0.95, 0.40, 0.05,
                     help="Higher = fewer but more certain detections")
    iou = st.slider("IoU threshold (NMS)", 0.10, 0.95, 0.50, 0.05,
                    help="Controls how overlapping boxes are merged")
    st.markdown("---")
    st.markdown("### 🧠 Model")
    st.caption("Architecture: **YOLOv8s**")
    st.caption("Input size: **640 × 640**")
    st.caption(f"Classes: **{', '.join(model.names.values())}**")
    st.markdown("---")
    st.caption("Tip: lower the confidence if the model misses helmets, raise it if you see false detections.")

# ------------------------------------------------------------------
# Hero
# ------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <div class="hero-inner">
    <div class="hero-text">
      <div class="badge">⚡ REAL-TIME AI • YOLOv8</div>
      <h1>HelmetVision</h1>
      <p>Smart safety helmet detection for construction sites and workplaces.
         Upload an image, a video, or use your camera and get instant, accurate detections.</p>
    </div>
    <div class="hero-emoji">🪖</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# Model performance cards
cols = st.columns(4)
for col, (name, val) in zip(cols, MODEL_METRICS.items()):
    col.markdown(
        f"""<div class="metric-card">
              <div class="metric-value">{val:.1f}%</div>
              <div class="metric-label">{name}</div>
            </div>""",
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-title">🚀 Try the <span>detector</span></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def run_detection(bgr_or_rgb_array):
    """Run YOLO on an array and return (results, annotated BGR image, inference ms)."""
    start = time.time()
    results = model.predict(bgr_or_rgb_array, conf=conf, iou=iou, imgsz=640, verbose=False)
    ms = (time.time() - start) * 1000
    return results[0], results[0].plot(), ms


def show_summary(result, ms):
    boxes = result.boxes
    n = len(boxes)
    avg_conf = float(boxes.conf.mean()) * 100 if n else 0.0

    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="metric-card"><div class="metric-value">{n}</div>'
                f'<div class="metric-label">DETECTIONS</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-value">{avg_conf:.0f}%</div>'
                f'<div class="metric-label">AVG CONFIDENCE</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="metric-value">{ms:.0f} ms</div>'
                f'<div class="metric-label">INFERENCE TIME</div></div>', unsafe_allow_html=True)

    st.write("")
    if n:
        ids, counts = np.unique(boxes.cls.cpu().numpy().astype(int), return_counts=True)
        summary = " • ".join(f"{model.names[int(i)]}: {c}" for i, c in zip(ids, counts))
        st.markdown(f'<div class="status-ok">✅ Detected → {summary}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-warn">⚠️ No helmets detected in this image. '
                    'Try lowering the confidence threshold.</div>', unsafe_allow_html=True)


def process_image(pil_img):
    arr = np.array(pil_img.convert("RGB"))
    result, annotated_bgr, ms = run_detection(arr)
    annotated_rgb = annotated_bgr[:, :, ::-1]

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel-title">Original</div>', unsafe_allow_html=True)
        st.image(pil_img)
    with right:
        st.markdown('<div class="panel-title">Detections</div>', unsafe_allow_html=True)
        st.image(annotated_rgb)

    st.write("")
    show_summary(result, ms)

    ok, buf = cv2.imencode(".png", annotated_bgr)
    if ok:
        st.download_button("⬇️ Download result image", buf.tobytes(),
                           file_name="helmet_detection.png", mime="image/png")


# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------
tab_img, tab_vid, tab_cam = st.tabs(["🖼️  Image", "🎬  Video", "📷  Camera"])

# ---------------- Image ----------------
with tab_img:
    up = st.file_uploader("Drop an image here", type=["jpg", "jpeg", "png"], key="img")
    if up:
        process_image(Image.open(up))
    else:
        st.info("Upload a photo of workers or a construction site to get started.")

# ---------------- Video ----------------
with tab_vid:
    vid = st.file_uploader("Drop a video here", type=["mp4", "avi", "mov", "mkv"], key="vid")
    skip = st.select_slider(
        "Speed vs accuracy (process every N-th frame)",
        options=[1, 2, 3, 5], value=2,
        help="1 = every frame (slowest, most accurate). Higher = faster processing.",
    )

    if vid:
        tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp_in.write(vid.read())
        tmp_in.close()

        if st.button("▶️ Start detection"):
            cap = cv2.VideoCapture(tmp_in.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

            out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            frame_box = st.empty()
            progress = st.progress(0, text="Processing video...")
            stat_box = st.empty()

            idx, max_det, last_annotated = 0, 0, None
            t0 = time.time()

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if idx % skip == 0 or last_annotated is None:
                    res = model.predict(frame, conf=conf, iou=iou, imgsz=640, verbose=False)[0]
                    last_annotated = res.plot()
                    max_det = max(max_det, len(res.boxes))
                    n_now = len(res.boxes)

                writer.write(last_annotated)

                if idx % 3 == 0:
                    frame_box.image(last_annotated, channels="BGR")
                    progress.progress(min(idx / total, 1.0),
                                      text=f"Processing... {idx}/{total} frames")
                    stat_box.markdown(
                        f'<div class="status-ok">Helmets in current frame: {n_now}</div>',
                        unsafe_allow_html=True,
                    )
                idx += 1

            cap.release()
            writer.release()
            progress.progress(1.0, text="Done ✅")

            elapsed = time.time() - t0
            c1, c2, c3 = st.columns(3)
            c1.markdown(f'<div class="metric-card"><div class="metric-value">{idx}</div>'
                        f'<div class="metric-label">FRAMES</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="metric-card"><div class="metric-value">{max_det}</div>'
                        f'<div class="metric-label">MAX IN ONE FRAME</div></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="metric-card"><div class="metric-value">{idx / max(elapsed, 1e-6):.1f}</div>'
                        f'<div class="metric-label">PROCESSING FPS</div></div>', unsafe_allow_html=True)

            st.write("")
            with open(out_path, "rb") as f:
                st.download_button("⬇️ Download annotated video", f.read(),
                                   file_name="helmet_detection.mp4", mime="video/mp4")
    else:
        st.info("Upload a short video (10–30 seconds works best on a normal laptop).")

# ---------------- Camera ----------------
with tab_cam:
    shot = st.camera_input("Take a photo")
    if shot:
        process_image(Image.open(shot))

st.markdown('<div class="footer">Built with YOLOv8 + Streamlit • HelmetVision</div>', unsafe_allow_html=True)