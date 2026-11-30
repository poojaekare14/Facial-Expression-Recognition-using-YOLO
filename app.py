
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io
from pathlib import Path

# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Facial Expression Recognition",
    page_icon="😊",
    layout="wide"
)

# --------------------------------
# Application Title
# --------------------------------

st.title("😊 Facial Expression Recognition System")

st.write(
    "An AI-based application to recognize human facial expressions "
    "using a custom-trained YOLO11n model."
)

st.divider()

# --------------------------------
# Problem Statement
# --------------------------------

st.header("📌 Problem Statement")

st.write("""
Human facial expressions play an important role in understanding
emotions and human behavior. Identifying facial expressions manually
can be difficult and time-consuming, especially when analyzing
multiple faces.

The objective of this project is to develop an automated Facial
Expression Recognition System using Deep Learning and YOLO.

The system detects faces in an uploaded image and identifies their
corresponding facial expressions with confidence scores.
""")

st.divider()

# --------------------------------
# Load YOLO Model
# --------------------------------

@st.cache_resource
def load_model():

    model_path = Path("C:\\Users\\DELL\\OneDrive\\Desktop\\YOLO_Streamlit_APP\\best (1).pt")

    if not model_path.exists():
        raise FileNotFoundError("best.pt file not found.")

    return YOLO(str(model_path))


# --------------------------------
# Sidebar Settings
# --------------------------------

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.6,
    step=0.05
)

st.sidebar.write("Model: YOLO11n")
st.sidebar.write("Task: Facial Expression Recognition")

# --------------------------------
# Image Upload
# --------------------------------

st.header("📤 Upload Facial Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Original Image")

        st.image(
            image,
            use_container_width=True
        )

    # --------------------------------
    # Prediction
    # --------------------------------

    if st.button(
        "Recognize Facial Expression",
        type="primary"
    ):

        try:

            model = load_model()

            with st.spinner("Analyzing facial expressions..."):

                img = np.array(image)

                results = model.predict(
                    img,
                    conf=confidence,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]

            # --------------------------------
            # Detection Output
            # --------------------------------

            output = result.plot()

            output = output[:, :, ::-1]

            with col2:

                st.subheader("Detection Result")

                st.image(
                    output,
                    use_container_width=True
                )

            st.divider()

            # --------------------------------
            # Prediction Details
            # --------------------------------

            st.header("📊 Prediction Results")

            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:

                total_faces = len(boxes)

                avg_confidence = float(
                    boxes.conf.mean().item()
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Faces Detected",
                    total_faces
                )

                col2.metric(
                    "Average Confidence",
                    f"{avg_confidence:.2%}"
                )

                st.divider()

                # Individual Predictions

                st.subheader("Facial Expression Details")

                for i, box in enumerate(boxes):

                    class_id = int(box.cls.item())

                    expression = model.names[class_id]

                    score = float(box.conf.item())

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )

                    st.markdown(
                        f"### Face {i+1}: {expression}"
                    )

                    st.write(
                        f"Confidence Score: {score:.2%}"
                    )

                    cropped_face = image.crop(
                        (x1, y1, x2, y2)
                    )

                    st.image(
                        cropped_face,
                        caption=f"Detected Expression: {expression}",
                        width=220
                    )

                    st.divider()

            else:

                st.warning(
                    "No facial expressions detected. "
                    "Please try another image."
                )

            # --------------------------------
            # Download Result
            # --------------------------------

            buffer = io.BytesIO()

            Image.fromarray(output).save(
                buffer,
                format="PNG"
            )

            st.download_button(
                label="Download Detection Result",
                data=buffer.getvalue(),
                file_name="facial_expression_result.png",
                mime="image/png"
            )

        except Exception as e:

            st.error(f"Error: {e}")

else:

    st.info("Please upload a facial image to begin detection.")
