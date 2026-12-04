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
- Identify common posture errors and provide real-time feedback.
- Implement automatic repetition counting for the selected exercises.
- Evaluate the system's posture classification accuracy, repetition counting accuracy, and real-time performance.

## 4. Dataset Plan

- **Source:** A Multi-View Raw Video Dataset of Seven
  Fitness Exercises with Good/Bad Form Labels (Mendeley Data).
- **Dataset File:** Dataset Exercise-wise.zip (2.9 GB).
- **Participants:** 26 subjects in the full dataset.
- **Selected Exercises:** Bodyweight squats and standing dumbbell shoulder presses.
- **Classes:** Good form and bad form.
- **Data Format:** MP4 videos.
- **Camera Views:** Front, side, and diagonal.
- **Acquisition:** Download the publicly available dataset
  and extract videos of the selected exercises.
- **Data Split:** 70% for development and 30% for testing,
  separated by participant.

Dataset Link: https://data.mendeley.com/datasets/kgbb3yn47p/3

The project will use MediaPipe's pre-trained pose estimation model. The dataset will be used to develop and test posture detection rules.

## 5. Technical Approach

### Architecture Sketch

```mermaid
flowchart TD
    A["Webcam or<br/>Recorded Video"]
    B["OpenCV<br/>Video Processing"]
    C["MediaPipe<br/>Pose Detection"]
    D["Joint Angle<br/>Calculation"]
    E["Exercise<br/>Posture Analysis"]
    F["Posture Feedback<br/>and Repetition Counting"]

    A --> B --> C --> D --> E --> F
```

- **Model:** MediaPipe Pose Landmarker (pre-trained)
- **Framework:** MediaPipe (Python), with OpenCV and NumPy
- **Hardware:** Google Colab cloud resources, personal laptop, and webcam


## 6. Expected Challenges & Mitigations

| Challenge | Mitigation |
|---|---|
| Poor lighting conditions | Recommend adequate lighting and test under different lighting conditions. |
| Incorrect camera positioning | Provide recommended camera positions for each exercise. |
| Hidden body landmarks | Check landmark visibility before analyzing posture. |
| Differences in body proportions | Use joint angles rather than fixed body measurements. |
| Incorrect repetition counting | Adjust and test exercise-specific counting rules. |
| Limited exercise support | Focus on bodyweight squats and standing dumbbell shoulder presses for the initial version. |