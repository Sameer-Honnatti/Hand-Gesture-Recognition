# Hand Gesture Recognition for Touchless Interfaces

A real-time hand gesture recognition system that enables users to interact with a computer through hand gestures without physically touching input devices. The project combines Computer Vision, Deep Learning, and gesture-based control to provide a touchless interaction experience.

## Overview

This project focuses on developing an intelligent touchless interface using hand gesture recognition. It uses a webcam to capture hand movements, MediaPipe to detect hand landmarks, and Deep Learning techniques to recognize predefined gestures.

The recognized gestures can be used to perform computer interaction tasks, making the system a step towards more natural and contactless human-computer interaction.

## Features

- **Real-Time Hand Detection:** Detects and tracks hand movements using a webcam.
- **Hand Landmark Detection:** Identifies key hand landmarks using MediaPipe.
- **Gesture Recognition:** Recognizes predefined hand gestures using a trained deep learning model.
- **Touchless Interaction:** Enables computer interaction through hand gestures.
- **Gesture-Based Control:** Uses PyAutoGUI to support gesture-based system control.
- **Computer Vision Processing:** Applies OpenCV for image processing and real-time video handling.
- **Model Training and Evaluation:** Includes scripts for training and comparing gesture recognition models.

## Supported Hand Gestures

The system uses the following gesture categories:

| Gesture | Description |
|---|---|
| Fist | Closed hand gesture |
| Open Palm | Fully opened hand |
| Thumbs Up | Thumb raised gesture |
| Two Fingers | Two-finger gesture |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and webcam access |
| MediaPipe | Hand detection and landmark tracking |
| TensorFlow / Keras | Deep learning and gesture classification |
| NumPy | Numerical computations |
| PyAutoGUI | Computer interaction and automation |
| Matplotlib | Model training visualization |

## Project Structure

```text
Hand-Gesture-Recognition/
│
├── dataset/
│   ├── fist/
│   ├── open_palm/
│   ├── thumbs_up/
│   └── two_fingers/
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

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Hand-Gesture-Recognition.git
```

### 2. Navigate to the Project Directory

```bash
cd Hand-Gesture-Recognition
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## How to Run

Connect a webcam to your computer and execute:

```bash
python main.py
```

The application will access the webcam, detect hand landmarks, recognize gestures, and process the corresponding interactions.

To explore other project functionalities, the following scripts are also available:

- `ai_gesture_control.py` – Gesture-based computer control.
- `collect_data.py` – Hand gesture dataset collection.
- `train_model.py` – Model training.
- `train_model_new.py` – Updated model training.
- `compare_models.py` – Model comparison.
- `dip_cv_demo.py` – Digital image processing and computer vision demonstration.

## Machine Learning Model

The project uses a trained deep learning model for hand gesture classification.

**Model File:** `gesture_model.h5`

The model is used alongside computer vision techniques to recognize predefined hand gestures from real-time input.

## Applications

- Touchless Human-Computer Interaction
- Smart Device Control
- Accessibility Solutions
- Contactless User Interfaces
- Gesture-Based Automation

## Future Enhancements

- Support for additional hand gestures.
- Improved recognition accuracy under different lighting conditions.
- Integration with smart home devices.
- Enhanced gesture-based desktop navigation.
- Development of a more interactive user interface.

## Learning Outcomes

Through this project, I gained practical experience in:

- Computer Vision and real-time image processing.
- Hand landmark detection using MediaPipe.
- Deep Learning and gesture classification using TensorFlow.
- Dataset collection and model training.
- Integrating AI models with real-world computer applications.

## Author

**Sameer Honnatti**

Artificial Intelligence and Data Science

Nitte Meenakshi Institute of Technology (NMIT)

---
