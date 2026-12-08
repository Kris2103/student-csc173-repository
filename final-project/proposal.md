# CSC173 Deep Computer Vision Project Proposal

**Student:** Kristelle Marie M. Ybanez, 2022-1242  
**Date:** December 04, 2026

## 1. Project Title

Formly – Real-Time Exercise Posture Detection

## 2. Problem Statement

Improper exercise posture is a common problem among beginners
who perform workouts without professional guidance. Incorrect
form during exercises such as squats and shoulder presses may
reduce workout effectiveness and increase the risk of injury.
Formly aims to address this problem by using computer vision
to analyze exercise posture, identify possible form errors,
and provide real-time feedback.

## 3. Objectives

- Implement a pre-trained pose estimation model to detect human body landmarks.
- Calculate joint angles and analyze body alignment during bodyweight squats and standing dumbbell shoulder presses.
- Extract relevant body landmarks and movement features from the selected exercise videos.
- Develop and train a lightweight posture classification model to classify good and bad exercise form.
- Identify common posture errors and provide real-time feedback.
- Implement automatic repetition counting for the selected exercises.
- Evaluate the system's posture classification accuracy, precision, recall, F1-score, repetition counting accuracy, and real-time performance.

## 4. Dataset Plan

- **Source:** A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels (Mendeley Data).
- **Dataset File:** Dataset Exercise-wise.zip (2.9 GB).
- **Participants:** 26 subjects in the full dataset, with 25 subjects represented in the selected exercise videos.
- **Selected Exercises:** Bodyweight squats and standing dumbbell shoulder presses.
- **Classes:** Good form and bad form.
- **Data Format:** MP4 videos.
- **Camera Views:** Front, side, and diagonal.
- **Acquisition:** Download the publicly available dataset and extract videos of the selected exercises.
- **Preprocessing:** Extract body landmarks, calculate joint angles, and prepare movement features for model training.
- **Data Split:** 56% for training, 16% for validation, and 28% for testing, separated by participant.

Dataset Link: https://data.mendeley.com/datasets/kgbb3yn47p/3

### Dataset Distribution

| Exercise | Good Form | Bad Form | Total |
|---|---|---|---|
| Bodyweight Squat | 75 | 75 | 150 |
| Shoulder Press | 75 | 75 | 150 |
| **Total** | **150** | **150** | **300** |

### Proposed Dataset Split

| Dataset | Participants | Videos | Percentage |
|---|---|---|---|
| Training | 14 | 168 | 56% |
| Validation | 4 | 48 | 16% |
| Testing | 7 | 84 | 28% |
| **Total** | **25** | **300** | **100%** |

The project will use MediaPipe's pre-trained pose estimation
model to extract human body landmarks from the exercise videos.
The extracted landmarks, joint angles, and movement features
will be used to train a lightweight posture classification
model.

The dataset will also be used to develop and test exercise-specific
rules for posture feedback and repetition counting.

## 5. Technical Approach

### Architecture Sketch

```mermaid
flowchart TD
    A["Webcam or<br/>Recorded Video"]
    B["OpenCV<br/>Video Processing"]
    C["MediaPipe<br/>Pose Detection"]
    D["Joint Angle and<br/>Feature Extraction"]
    E["MLP Posture<br/>Classification"]
    F["Rule-Based<br/>Exercise Analysis"]
    G["Posture Feedback<br/>and Repetition Counting"]

    A --> B --> C --> D
    D --> E
    D --> F
    E --> G
    F --> G
```

- **Pose Estimation Model:** MediaPipe Pose Landmarker (pre-trained)
- **Classification Model:** Multi-Layer Perceptron (MLP)
- **Framework:** MediaPipe and TensorFlow/Keras (Python), with OpenCV and NumPy
- **Hardware:** Google Colab cloud resources, personal laptop, and webcam


## 6. Expected Challenges & Mitigations

| Challenge | Mitigation |
|---|---|
| Poor lighting conditions | Recommend adequate lighting and test under different lighting conditions. |
| Incorrect camera positioning | Provide recommended camera positions for each exercise. |
| Hidden body landmarks | Check landmark visibility before analyzing posture. |
| Differences in body proportions | Use joint angles and normalized body landmarks rather than fixed body measurements. |
| Small training dataset | Use a lightweight model and apply early stopping to reduce overfitting. |
| Data leakage | Separate participants across the training, validation, and testing sets. |
| Video-level posture labels | Extract movement features from exercise sequences instead of assigning the video label to every individual frame. |
| Incorrect repetition counting | Adjust and test exercise-specific counting rules. |
| Limited exercise support | Focus on bodyweight squats and standing dumbbell shoulder presses for the initial version. | 
| Real-time classification delay | Use short movement sequences and a lightweight classification model to minimize processing delays. |