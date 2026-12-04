import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from PIL import Image
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="EmotionAI | YOLO11",
    page_icon="🧠",
    layout="wide"
)

# ================= CUSTOM CSS =================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#090D1B,#151C35,#211B3D);
    color: #F8FAFC;
}
[data-testid="stSidebar"] {
    background: #11182B;
}
.hero {
    padding: 30px;
    border-radius: 22px;
    text-align: center;
    background: linear-gradient(120deg,#28235B,#173B59);
    border: 1px solid #58618B;
    margin-bottom: 25px;
}
.hero h1 {
    font-size: 42px;
    font-weight: 850;
    background: linear-gradient(90deg,#00E5FF,#B76CFF,#FF65C3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { color: #C8D2E8; font-size: 17px; }
.card {
    background: linear-gradient(145deg,#202C49,#171E35);
    padding: 22px;
    border: 1px solid #414E70;
    border-radius: 17px;
    margin-bottom: 15px;
}
.card h3 { color: #A7B7D9; }
.card h2 { color: #43D9FF; }
div.stButton > button {
    background: linear-gradient(90deg,#5146E5,#A855F7);
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: bold;
    width: 100%;
    padding: 10px;
}
div.stButton > button:hover {
    border: 1px solid #8BE9FF;
    color: white;
}
[data-testid="stFileUploader"] {
    background: #19243B;
    border-radius: 14px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)

# ================= LOAD MODEL =================
@st.cache_resource
def load_model():
    return YOLO("best (2).pt")

model = load_model()

# ================= EXPRESSIONS =================
expressions = {
    "angry": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "happy": "😊",
    "neutral": "😐",
    "sad": "😢",
    "surprise": "😲"
}

descriptions = {
    "angry": "Angry facial-expression classification.",
    "disgust": "Disgust facial-expression classification.",
    "fear": "Fearful facial-expression classification.",
    "happy": "Happy facial-expression classification.",
    "neutral": "Neutral facial-expression classification.",
    "sad": "Sad facial-expression classification.",
    "surprise": "Surprised facial-expression classification."
}

# ================= DETECTION FUNCTION =================
def detect(frame):
    result = model.predict(
        frame,
        conf=0.10,
        imgsz=960,
        iou=0.7,
        verbose=False
    )[0]

    counts = {}

    for box in result.boxes:
        name = model.names[int(box.cls.item())]
        counts[name] = counts.get(name, 0) + 1

    return result.plot(), len(result.boxes), counts

# ================= WEBCAM PROCESSOR =================
class WebcamProcessor(VideoProcessorBase):
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        output, _, _ = detect(img)
        return frame.from_ndarray(output, format="bgr24")

# ================= SESSION STATE =================
if "result" not in st.session_state:
    st.session_state.result = None

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "🏠 Dashboard"

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("## 🧠 EmotionAI")
    st.caption("YOLO11 Computer Vision System")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🎭 Expression Categories",
            "✨ Explore Features",
            "📷 Image Detection",
            "🎬 Video Detection",
            "📹 Live Webcam",
            "ℹ️ About Project"
        ],
        key="selected_page"
    )

    st.markdown("---")
    st.caption("Python • YOLO11 • OpenCV • Streamlit")

# ================= HEADER =================
st.markdown("""
<div class="hero">
    <h1>🧠 EmotionAI</h1>
    <p>Facial Expression Recognition System powered by YOLO11</p>
    <p>Detect • Analyze • Visualize</p>
</div>
""", unsafe_allow_html=True)

# =================================================
# 1. DASHBOARD
# =================================================
if page == "🏠 Dashboard":

    st.subheader("Welcome to EmotionAI")
    st.write(
        "An intelligent computer vision application "
        "for facial expression detection."
    )

    st.markdown("""
    <div class="card">
        <h2>🎯 Problem Statement</h2>
        <p>
        Facial expressions provide important visual information
        about human emotions. However, identifying and analyzing
        facial expressions manually can be difficult, time-consuming
        and inconsistent, especially when multiple people appear
        in an image or video.
        </p>
        <p>
        The objective of this project is to develop an AI-powered
        Facial Expression Recognition System using YOLO11 that
        automatically detects multiple faces and classifies their
        expressions from images, videos and live webcam streams.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🚀 Project Objectives")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="card">
            <h3>🔍 Face Detection</h3>
            <p>Detect multiple faces in images and video frames.</p>
            <h3>🎭 Expression Classification</h3>
            <p>Recognize seven expression categories.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
            <h3>⚡ Real-Time Analysis</h3>
            <p>Perform expression detection through a webcam.</p>
            <h3>📊 Result Visualization</h3>
            <p>Display detected expressions with bounding boxes and counts.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🛠 Technologies Used")

    st.markdown("""
    <div class="card">
        Python &nbsp; | &nbsp; YOLO11 &nbsp; | &nbsp;
        OpenCV &nbsp; | &nbsp; Streamlit &nbsp; | &nbsp; NumPy
    </div>
    """, unsafe_allow_html=True)

# =================================================
# 2. EXPRESSION CATEGORIES
# =================================================
elif page == "🎭 Expression Categories":

    st.subheader("🎭 Facial Expression Categories")
    st.write(
        "Explore the seven expression classes recognized "
        "by the trained YOLO11 model."
    )

    cols = st.columns(4)

    for i, (name, emoji) in enumerate(expressions.items()):
        with cols[i % 4]:
            st.markdown(f"""
            <div class="card" style="text-align:center; min-height:170px;">
                <h1>{emoji}</h1>
                <h3>{name.title()}</h3>
                <p>{descriptions[name]}</p>
            </div>
            """, unsafe_allow_html=True)

# =================================================
# 3. EXPLORE FEATURES
# =================================================
elif page == "✨ Explore Features":

    st.subheader("✨ Explore Features")
    st.write("Choose an AI detection feature to explore.")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
            <h1>📷</h1>
            <h3>Image Detection</h3>
            <p>Upload photographs and identify facial expressions.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explore Image Detection"):
            st.session_state.selected_page = "📷 Image Detection"
            st.rerun()

    with c2:
        st.markdown("""
        <div class="card">
            <h1>🎬</h1>
            <h3>Video Detection</h3>
            <p>Analyze videos frame by frame.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explore Video Detection"):
            st.session_state.selected_page = "🎬 Video Detection"
            st.rerun()

    with c3:
        st.markdown("""
        <div class="card">
            <h1>📹</h1>
            <h3>Live Webcam</h3>
            <p>Detect expressions using a live camera.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explore Live Webcam"):
            st.session_state.selected_page = "📹 Live Webcam"
            st.rerun()

# =================================================
# 4. IMAGE DETECTION
# =================================================
elif page == "📷 Image Detection":

    st.subheader("📷 Image Analysis")
    st.write("Upload an image to identify facial expressions.")

    file = st.file_uploader(
        "Upload your image",
        type=["jpg", "jpeg", "png"]
    )

    if file:
        img = Image.open(file).convert("RGB")
        st.image(img, caption="Original Image", width=450)

        if st.button("✨ Analyze Image"):

            with st.spinner("AI is analyzing the image..."):
                output, total, counts = detect(np.array(img))

            st.session_state.result = {
                "type": "Image",
                "output": cv2.cvtColor(
                    output, cv2.COLOR_BGR2RGB
                ),
                "total": total,
                "counts": counts
            }

            st.success("Image analysis completed!")

# =================================================
# 5. VIDEO DETECTION
# =================================================
elif page == "🎬 Video Detection":

    st.subheader("🎬 Video Analysis")
    st.write("Upload a video to detect facial expressions.")

    file = st.file_uploader(
        "Upload your video",
        type=["mp4", "avi", "mov"]
    )

    if file and st.button("▶ Process Video"):

        inp = tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp4"
        )
        out = tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp4"
        )

        inp.write(file.read())
        inp.close()
        out.close()

        cap = cv2.VideoCapture(inp.name)

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        ) or 1

        writer = cv2.VideoWriter(
            out.name,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        counts = {}
        max_faces = 0
        processed = 0
        progress = st.progress(0)

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                result = model.predict(
                    frame,
                    conf=0.10,
                    imgsz=960,
                    iou=0.7,
                    verbose=False
                )[0]

                writer.write(result.plot())

                max_faces = max(
                    max_faces, len(result.boxes)
                )

                for box in result.boxes:
                    name = model.names[int(box.cls.item())]
                    counts[name] = counts.get(name, 0) + 1

                processed += 1
                progress.progress(
                    min(processed / total_frames, 1.0)
                )

        finally:
            cap.release()
            writer.release()

        try:
            with open(out.name, "rb") as f:
                video_bytes = f.read()

            st.session_state.result = {
                "type": "Video",
                "video": video_bytes,
                "total": max_faces,
                "frames": processed,
                "counts": counts
            }

            st.success("Video analysis completed!")

        finally:
            os.remove(inp.name)
            os.remove(out.name)

# =================================================
# 6. LIVE WEBCAM
# =================================================
elif page == "📹 Live Webcam":

    st.subheader("📹 Real-Time Expression Detection")

    st.info(
        "Allow camera permission in your browser "
        "to start live detection."
    )

    webrtc_streamer(
        key="emotion-live",
        video_processor_factory=WebcamProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

# =================================================
# 7. ABOUT PROJECT
# =================================================
elif page == "ℹ️ About Project":

    st.subheader("ℹ️ About the Project")

    st.markdown("""
    <div class="card">
        <h2>🎯 Project Overview</h2>
        <p>
        EmotionAI is a computer vision application that uses
        a trained YOLO11 model to detect faces and classify
        facial expressions in images, videos and live webcam streams.
        </p>
        <h2>🛠 Technologies Used</h2>
        <p>Python | YOLO11 | OpenCV | Streamlit | NumPy | Pillow</p>
        <h2>🎭 Expression Classes</h2>
        <p>Angry, Disgust, Fear, Happy, Neutral, Sad and Surprise.</p>
        <h2>⚙️ Model</h2>
        <p>Custom-trained YOLO11 model (best.pt).</p>
    </div>
    """, unsafe_allow_html=True)

# =================================================
# FINAL DETECTION RESULTS
# =================================================
st.markdown("---")
st.subheader("📊 Latest Detection Results")

r = st.session_state.result

if r:

    a, b = st.columns(2)

    a.metric(
        "Faces Detected / Maximum in Frame",
        r["total"]
    )

    b.metric("Detection Type", r["type"])

    if r["type"] == "Image":

        st.image(
            r["output"],
            caption="AI Detection Output",
            use_container_width=True
        )

    else:

        st.video(r["video"])

        st.metric("Frames Processed", r["frames"])

        st.download_button(
            "⬇ Download Processed Video",
            r["video"],
            "emotion_detection.mp4",
            mime="video/mp4"
        )

    if r["counts"]:

        st.markdown("### 🎭 Expression Analytics")

        chart_data = {
            f"{expressions.get(k, '🙂')} {k.title()}": v
            for k, v in r["counts"].items()
        }

        st.bar_chart(chart_data)

        st.table([
            {
                "Expression": k.title(),
                "Detections": v
            }
            for k, v in r["counts"].items()
        ])

    else:
        st.warning("No faces detected.")

else:
    st.info(
        "Your detection results will appear here "
        "after image or video analysis."
    )

# ================= FOOTER =================
st.markdown("---")

st.markdown("""
<center style="color:#9CAAC5;">
    🧠 <b>EmotionAI</b> | Powered by YOLO11
    <br>
    Developed using Python, OpenCV and Streamlit
</center>
""", unsafe_allow_html=True)
