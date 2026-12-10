# Hand Gesture Recognition for Touchless Interfaces

**A Computer Vision and Deep Learning Based Academic Project**

## 1. Project Overview

Hand Gesture Recognition for Touchless Interfaces is an academic project developed to explore the use of Artificial Intelligence, Computer Vision, and Deep Learning for enabling contactless human-computer interaction.

The system uses a webcam to capture real-time hand movements, identifies hand landmarks using MediaPipe, and recognizes predefined hand gestures using a trained deep learning model.

The recognized gestures can be used to perform computer interaction tasks without requiring physical contact with a keyboard or mouse.

This project demonstrates how hand gesture recognition can be integrated with computer vision techniques to create a simple and interactive touchless interface.

## 2. Project Objectives

The primary objectives of this project are:

- To develop a real-time hand gesture recognition system using computer vision.
- To detect and track hand movements through webcam input.
- To identify hand landmarks using MediaPipe.
- To implement deep learning techniques for gesture classification.
- To enable basic computer interaction through recognized hand gestures.
- To explore the practical applications of AI-based touchless interfaces.

## 3. Key Features

- **Real-Time Hand Detection:** Captures and detects hand movements using a webcam.
- **Hand Landmark Tracking:** Identifies important hand landmarks using MediaPipe.
- **Gesture Classification:** Recognizes predefined hand gestures using a trained deep learning model.
- **Touchless Interaction:** Enables computer interaction without direct physical contact.
- **Gesture-Based Control:** Integrates PyAutoGUI for computer control through recognized gestures.
- **Dataset Collection:** Includes functionality for collecting hand gesture image data.
- **Model Training:** Provides scripts for training and evaluating gesture recognition models.
- **Model Comparison:** Includes functionality to experiment with and compare different models.

## 4. Supported Hand Gestures

The dataset used in the project contains four predefined gesture categories:

| Gesture | Description |
|---|---|
| Fist | A closed hand gesture |
| Open Palm | An open hand with fingers extended |
| Thumbs Up | A gesture with the thumb raised |
| Two Fingers | A gesture with two fingers extended |

## 5. Technologies and Tools Used

| Technology | Application |
|---|---|
| Python | Core development and implementation |
| OpenCV | Real-time image processing and webcam access |
| MediaPipe | Hand detection and landmark tracking |
| TensorFlow | Deep learning model development |
| Keras | Neural network model training and loading |
| NumPy | Numerical operations and data processing |
| PyAutoGUI | Gesture-based computer interaction |
| Matplotlib | Visualization of training results |

## 6. System Methodology

The project follows a sequence of image acquisition, hand detection, landmark extraction, gesture recognition, and computer interaction.

### Step 1: Image Acquisition

The webcam captures live video frames that serve as input to the gesture recognition system.

### Step 2: Hand Detection

OpenCV processes the captured frames, while MediaPipe identifies the presence of a hand in the video stream.

### Step 3: Hand Landmark Tracking

MediaPipe detects and tracks 21 key landmarks on the hand, providing information about finger positions and hand structure.

### Step 4: Gesture Recognition

The captured hand information is processed by the trained deep learning model to identify the corresponding gesture.

### Step 5: Touchless Computer Interaction

Based on the recognized gesture, the application can trigger corresponding computer interaction actions through PyAutoGUI.

## 7. Project Architecture

The overall workflow of the system is illustrated below:

```text
             Webcam Input
                  |
                  v
         Video Frame Acquisition
                  |
                  v
       Image Processing (OpenCV)
                  |
                  v
        Hand Detection (MediaPipe)
                  |
                  v
        Hand Landmark Extraction
                  |
                  v
        Gesture Recognition Model
                  |
                  v
          Gesture Classification
                  |
                  v
         Computer Interaction
                  |
                  v
           Touchless Interface
```

## 8. Project Screenshots

The following screenshots demonstrate the real-time gesture recognition interface and model training performance.

### 8.1 Real-Time Hand Gesture Recognition

The system detects hand landmarks through the webcam and displays the corresponding recognized gesture and finger positions.

**Volume Up**

![Volume Up Gesture](hand_gesture_screenshots/gesture-volume-up.webp)

**Volume Down**

![Volume Down Gesture](hand_gesture_screenshots/gesture-volume-down.webp)

**Play/Pause**

![Play Pause Gesture](hand_gesture_screenshots/gesture-play-pause.webp)

**Next Song**

![Next Song Gesture](hand_gesture_screenshots/gesture-next-song.webp)

**Open App**

![Open App Gesture](hand_gesture_screenshots/gesture-open-app.webp)

### 8.2 Model Training Performance

The following graphs illustrate the training and validation accuracy and loss across multiple epochs.

**Model Accuracy**

![Model Accuracy](hand_gesture_screenshots/model-accuracy.webp)

**Model Loss**

![Model Loss](hand_gesture_screenshots/model-loss.webp)

## 9. Project Structure

```text
Hand-Gesture-Recognition/
│
├── dataset/
│   ├── fist/
│   ├── open_palm/
│   ├── thumbs_up/
│   └── two_fingers/
│
├── hand_gesture_screenshots/
│   ├── gesture-volume-up.webp
│   ├── gesture-volume-down.webp
│   ├── gesture-play-pause.webp
│   ├── gesture-next-song.webp
│   ├── gesture-open-app.webp
│   ├── model-accuracy.webp
│   └── model-loss.webp
│
├── main.py
├── ai_gesture_control.py
├── collect_data.py
├── train_model.py
├── train_model_new.py
├── compare_models.py
├── dip_cv_demo.py
│
├── gesture_model.h5
├── requirements.txt
├── .gitignore
└── README.md
```

### Description of Important Files

| File | Description |
|---|---|
| `main.py` | Main application for real-time hand gesture recognition. |
| `ai_gesture_control.py` | Implements AI-based gesture control functionality. |
| `collect_data.py` | Used for collecting hand gesture image data. |
| `train_model.py` | Contains the initial model training implementation. |
| `train_model_new.py` | Contains an updated model training implementation. |
| `compare_models.py` | Used for experimenting with and comparing models. |
| `dip_cv_demo.py` | Demonstrates digital image processing and computer vision operations. |
| `gesture_model.h5` | Saved trained gesture recognition model. |

## 10. Installation and Setup

### Prerequisites

- Python 3.x
- Visual Studio Code or another Python IDE
- Webcam
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sameer-Honnatti/Hand-Gesture-Recognition.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Hand-Gesture-Recognition
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Required Dependencies

```bash
pip install -r requirements.txt
```

## 11. How to Run the Project

1. Connect a webcam to your computer.
2. Open the project folder in Visual Studio Code.
3. Ensure the required dependencies are installed.
4. Execute the main application:

```bash
python main.py
```

5. Allow webcam access when prompted.
6. Show the supported hand gestures in front of the camera.
7. The application will detect the hand, recognize the gesture, and process the corresponding interaction.

**Note:** The trained model file is included in the repository. The application also requires a working webcam and compatible Python dependencies.

## 12. Applications

The concepts explored in this project can be applied in:

- Touchless Human-Computer Interaction
- Gesture-Based Computer Control
- Contactless User Interfaces
- Accessibility-Oriented Applications
- Smart Device Interaction
- Computer Vision-Based Automation

## 13. Limitations

- The system currently supports a limited number of predefined gestures.
- Recognition performance may vary depending on lighting conditions and camera quality.
- Hand visibility and positioning can influence detection accuracy.
- The current implementation is designed as an academic prototype rather than a production-ready application.

## 14. Future Enhancements

- Expand the system to recognize additional hand gestures.
- Improve recognition performance under different lighting conditions.
- Introduce more advanced gesture-based computer controls.
- Explore improved deep learning architectures.
- Extend the system towards smart home and IoT-based applications.
- Develop a more interactive graphical user interface.

## 15. Learning Outcomes

This project provided practical exposure to:

- Computer Vision and real-time image processing.
- Hand detection and landmark tracking using MediaPipe.
- Deep Learning and gesture classification using TensorFlow.
- Dataset collection and model training.
- Integration of AI models with computer applications.
- Development of Python-based AI applications.

## 16. Author

**Sameer Honnatti**

Artificial Intelligence and Data Science

Nitte Meenakshi Institute of Technology (NMIT)

**GitHub:** [Sameer-Honnatti](https://github.com/Sameer-Honnatti)

---

*Developed as part of an academic internal project to explore practical applications of Artificial Intelligence, Deep Learning, and Computer Vision.*