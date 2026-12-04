import streamlit as st
import cv2
import av
import numpy as np
import tempfile
import os

from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Facial Expression Recognition",
    page_icon="😊",
    layout="wide"
)

st.title("😊 Facial Expression Recognition System")

st.write(
    "A multi-face facial expression recognition system "
    "using YOLO11."
)

st.markdown("---")


# --------------------------------------------------
# 2. PROBLEM STATEMENT
# --------------------------------------------------

st.header("📌 Problem Statement")

st.write("""
Understanding human facial expressions is important in
human-computer interaction, education and customer experience.

Manual identification of facial expressions can be difficult
and time-consuming, especially when multiple people are present.

This project aims to develop an automated facial expression
recognition system using YOLO11.

The system detects multiple faces and classifies their
facial expressions from uploaded images, uploaded videos,
and live webcam input.
""")


# --------------------------------------------------
# 3. PROJECT OBJECTIVES
# --------------------------------------------------

st.header("🎯 Project Objectives")

st.markdown("""
- Detect multiple faces in images and videos.
- Recognize seven facial expression categories.
- Draw bounding boxes around detected faces.
- Display expression labels and confidence scores.
- Support image, video and live webcam input.
- Perform real-time facial expression detection.
""")


# --------------------------------------------------
# 4. TECHNOLOGIES USED
# --------------------------------------------------

st.header("🛠️ Technologies Used")

col1, col2, col3, col4 = st.columns(4)

col1.info("Python")
col2.info("YOLO11")
col3.info("OpenCV")
col4.info("Streamlit")

st.markdown("---")


# --------------------------------------------------
# 5. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return YOLO("best (2).pt")


model = load_model()


# --------------------------------------------------
# 6. PREDICTION FUNCTION
# --------------------------------------------------

def predict_image(image):

    results = model.predict(
        image,
        conf=0.10,
        imgsz=960,
        iou=0.7,
        verbose=False
    )

    output = results[0].plot()

    boxes = results[0].boxes
    total_faces = len(boxes)

    expression_counts = {}
    predictions = []

    for box in boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        expression = results[0].names[class_id]

        expression_counts[expression] = (
            expression_counts.get(expression, 0) + 1
        )

        predictions.append({
            "Expression": expression,
            "Confidence": f"{confidence * 100:.2f}%"
        })

    return output, total_faces, expression_counts, predictions


# --------------------------------------------------
# 7. INPUT OPTIONS
# --------------------------------------------------

st.header("🔍 Choose Detection Method")

tab1, tab2, tab3 = st.tabs(
    ["📷 Upload Photo", "🎬 Upload Video", "📹 Live Webcam"]
)


# --------------------------------------------------
# 8. PHOTO UPLOAD
# --------------------------------------------------

with tab1:

    st.subheader("Upload Photo")

    uploaded_image = st.file_uploader(
        "Choose a photo",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image is not None:

        image_array = cv2.imdecode(
            np.frombuffer(
                uploaded_image.getvalue(),
                dtype=np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        if image_array is None:

            st.error("Unable to read this image.")

        else:

            st.image(
                cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB),
                caption="Uploaded Photo",
                use_container_width=True
            )

            if st.button("Detect Expressions", key="image_button"):

                with st.spinner("Detecting facial expressions..."):

                    output, total_faces, counts, predictions = (
                        predict_image(image_array)
                    )

                st.session_state["photo_result"] = {
                    "output": output,
                    "total_faces": total_faces,
                    "counts": counts,
                    "predictions": predictions
                }

                st.success("Photo detection completed!")


# --------------------------------------------------
# 9. VIDEO UPLOAD
# --------------------------------------------------

with tab2:

    st.subheader("Upload Video")

    uploaded_video = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov"],
        key="video_upload"
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button("Detect Expressions in Video"):

            input_path = None
            output_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as input_file:

                    input_file.write(uploaded_video.getvalue())
                    input_path = input_file.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():

                    st.error("Unable to open uploaded video.")

                else:

                    fps = cap.get(cv2.CAP_PROP_FPS)

                    if fps <= 0:
                        fps = 25.0

                    width = int(
                        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                    )

                    height = int(
                        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                    )

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".mp4"
                    ) as output_file:

                        output_path = output_file.name

                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                    writer = cv2.VideoWriter(
                        output_path,
                        fourcc,
                        fps,
                        (width, height)
                    )

                    progress = st.progress(0)
                    status = st.empty()

                    total_frames = int(
                        cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    frame_count = 0
                    all_expression_counts = {}
                    max_faces = 0

                    while True:

                        ret, frame = cap.read()

                        if not ret:
                            break

                        output, total_faces, counts, predictions = (
                            predict_image(frame)
                        )

                        max_faces = max(max_faces, total_faces)

                        for expression, count in counts.items():

                            all_expression_counts[expression] = (
                                all_expression_counts.get(expression, 0)
                                + count
                            )

                        cv2.putText(
                            output,
                            f"Faces Detected: {total_faces}",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2
                        )

                        writer.write(output)

                        frame_count += 1

                        if total_frames > 0:

                            progress.progress(
                                min(frame_count / total_frames, 1.0)
                            )

                        status.write(
                            f"Processing frame: {frame_count}"
                        )

                    cap.release()
                    writer.release()

                    if os.path.exists(output_path):

                        with open(output_path, "rb") as video_file:
                            video_bytes = video_file.read()

                        st.session_state["video_result"] = {
                            "video": video_bytes,
                            "counts": all_expression_counts,
                            "max_faces": max_faces,
                            "frames": frame_count
                        }

                        st.success("Video processing completed!")

            except Exception as e:

                st.error(f"Video processing error: {e}")

            finally:

                if input_path and os.path.exists(input_path):
                    os.remove(input_path)

                if output_path and os.path.exists(output_path):
                    os.remove(output_path)


# --------------------------------------------------
# 10. LIVE WEBCAM
# --------------------------------------------------

with tab3:

    st.subheader("Live Facial Expression Detection")

    st.info(
        "Click START and allow browser camera permission "
        "to begin live detection."
    )

    class YOLOVideoProcessor(VideoProcessorBase):

        def __init__(self):

            self.model = model

        def recv(self, frame):

            img = frame.to_ndarray(format="bgr24")

            results = self.model.predict(
                img,
                conf=0.10,
                imgsz=960,
                iou=0.7,
                verbose=False
            )

            output = results[0].plot()

            total_faces = len(results[0].boxes)

            cv2.putText(
                output,
                f"Faces Detected: {total_faces}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            return av.VideoFrame.from_ndarray(
                output,
                format="bgr24"
            )

    webrtc_streamer(
        key="facial-expression-webcam",
        video_processor_factory=YOLOVideoProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )


# --------------------------------------------------
# 11. FINAL DETECTION RESULTS
# --------------------------------------------------

st.markdown("---")

st.header("📊 Final Detection Results")


# PHOTO RESULTS

if "photo_result" in st.session_state:

    result = st.session_state["photo_result"]

    st.subheader("📷 Photo Detection Results")

    st.metric(
        "Total Faces Detected",
        result["total_faces"]
    )

    st.image(
        cv2.cvtColor(
            result["output"],
            cv2.COLOR_BGR2RGB
        ),
        caption="Final Photo Detection",
        use_container_width=True
    )

    if result["predictions"]:

        st.write("Expression Predictions")

        st.dataframe(
            result["predictions"],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning("No faces detected in the photo.")

    if result["counts"]:

        st.write("Expression-wise Face Count")

        st.bar_chart(result["counts"])


# VIDEO RESULTS

if "video_result" in st.session_state:

    result = st.session_state["video_result"]

    st.markdown("---")

    st.subheader("🎬 Video Detection Results")

    st.metric(
        "Maximum Faces Detected in One Frame",
        result["max_faces"]
    )

    st.write(
        f"Total frames processed: {result['frames']}"
    )

    st.video(result["video"])

    st.download_button(
        "Download Processed Video",
        data=result["video"],
        file_name="facial_expression_result.mp4",
        mime="video/mp4"
    )

    if result["counts"]:

        st.write("Expression Detection Count Across Frames")

        st.bar_chart(result["counts"])

    else:

        st.warning("No faces were detected in the video.")


# WEBCAM NOTE

if "photo_result" not in st.session_state and "video_result" not in st.session_state:

    st.info(
        "Upload a photo or video and click Detect to see "
        "the final results here. Live webcam predictions "
        "are displayed in the webcam section."
    )


# --------------------------------------------------
# 12. MODEL INFORMATION
# --------------------------------------------------

st.markdown("---")

st.header("🤖 Model Information")

st.write("""
**Model:** YOLO11

**Task:** Object Detection

**Input:** Images, videos and live camera frames

**Output:** Face bounding boxes, expression labels
and confidence scores.

**Expression Classes:**

Angry | Disgust | Fear | Happy | Neutral | Sad | Surprise
""")


# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Facial Expression Recognition System | "
    "Developed using Python, YOLO11, OpenCV and Streamlit"
)
