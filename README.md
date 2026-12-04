
# 🧠 Facial Expression Recognition Using YOLO11

An AI-powered Facial Expression Recognition System built using **YOLO11, OpenCV, and Streamlit**. This application detects multiple faces and classifies their facial expressions from images, videos, and live webcam streams.

## 🎯 Problem Statement

Facial expressions provide important visual information about human emotions. However, identifying and analyzing facial expressions manually can be difficult, time-consuming, and inconsistent, especially when multiple people appear in an image or video.

The objective of this project is to develop an AI-powered Facial Expression Recognition System using YOLO11 that automatically detects multiple faces and classifies their expressions from images, videos, and live webcam streams.

## 🚀 Project Objectives

- Detect multiple faces in images and video frames.
- Classify facial expressions into seven categories.
- Perform real-time facial expression detection using a webcam.
- Display detected faces with bounding boxes and predicted expression labels.
- Develop an interactive and user-friendly application using Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO11 | Face detection and expression classification |
| OpenCV | Image and video processing |
| Streamlit | Interactive web application |
| NumPy | Numerical and array operations |
| Pillow (PIL) | Image loading and handling |
| Streamlit-WebRTC | Live webcam streaming |

## 🎭 Expression Categories

The trained YOLO11 model recognizes seven facial expression categories:

| Expression | Emoji |
|---|---|
| Angry | 😠 |
| Disgust | 🤢 |
| Fear | 😨 |
| Happy | 😊 |
| Neutral | 😐 |
| Sad | 😢 |
| Surprise | 😲 |

## ✨ Explore Features

The application provides three main detection features under the **Explore Features** section.

### 1. 📷 Image Detection

- Upload images in JPG, JPEG, or PNG format.
- Detect multiple faces.
- Classify facial expressions.
- Display bounding boxes and predicted labels.
- View detection results.

### 2. 🎬 Video Detection

- Upload videos in MP4, AVI, or MOV format.
- Process videos frame by frame.
- Detect faces and classify expressions.
- Display the processed video.
- Download the processed video.

### 3. 📹 Live Webcam Detection

- Access the webcam through the browser.
- Perform real-time facial expression detection.
- Detect multiple faces in camera frames.
- Display predicted expressions with bounding boxes.

## ⚙️ Project Workflow

```text
                 START
                   |
                   v
           User Input Selection
                   |
        +----------+----------+
        |          |          |
        v          v          v
      Image      Video     Live Webcam
        |          |          |
        v          v          v
     Read Image  Read Video  Capture Frames
        |          |          |
        +----------+----------+
                   |
                   v
              YOLO11 Model
                   |
                   v
             Face Detection
                   |
                   v
       Expression Classification
                   |
                   v
          Draw Bounding Boxes
          and Prediction Labels
                   |
                   v
            Display Results
                   |
                   v
                  END
```

### Workflow Explanation

1. **Input Collection:** User selects image upload, video upload, or live webcam.
2. **Input Processing:** Images, video frames, or webcam frames are processed using the respective libraries.
3. **YOLO11 Model:** The input is passed to the trained YOLO11 model.
4. **Face Detection:** The model detects faces and their locations.
5. **Expression Classification:** Detected faces are classified into seven expression categories.
6. **Result Visualization:** Bounding boxes and predicted expression labels are displayed.
7. **Output:** The user can view image results, watch processed videos, download videos, or see live predictions.

## 📂 Project Structure

```text
Facial-Expression-Recognition-Using-YOLO/
│
├── app.py
├── best (2).pt
├── requirements.txt
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/poojaekare14/Facial-Expression-Recognition-Using-YOLO.git
```

### 2. Navigate to the Project Folder

```bash
cd Facial-Expression-Recognition-Using-YOLO
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🎯 Expected Output

- Facial expression detection in uploaded images.
- Frame-by-frame facial expression detection in videos.
- Real-time facial expression detection through webcam.
- Bounding boxes with predicted expression labels.
- Downloadable processed video output.

## 👩‍💻 Author

**Pooja Ekare**

GitHub: [poojaekare14](https://github.com/poojaekare14)

**Project:** Facial Expression Recognition Using YOLO11

---

⭐ If you find this project interesting, consider giving the repository a star!

