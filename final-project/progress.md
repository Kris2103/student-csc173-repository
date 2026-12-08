
# CSC173 Deep Computer Vision Project Progress Report

**Student:** Kristelle Marie M. Ybanez, 2022-1242<br>
**Date:** December 8, 2026<br>
**Repository:** [https://github.com/Kris2103/CSC173-DeepCV-Ybanez](https://github.com/Kris2103/CSC173-DeepCV-Ybanez)<br>
**Project Title:** Formly – Real-Time Exercise Posture Detection



## 📊 Current Status

| Milestone | Status | Notes |
|-----------|--------|-------|
| Project Setup | ✅ Completed | Python environment and required libraries configured as of December 8, 2026 |
| Dataset Preparation | ✅ Completed | 300 videos organized and divided into development and testing sets as of December 8, 2026 |
| Pre-trained Model Integration | ✅ Completed | MediaPipe Pose Landmarker successfully implemented as of December 8, 2026 |
| Joint Angle Calculation | ✅ Completed | Eight joint angles implemented and tested as of December 8, 2026 |
| Baseline Evaluation | 🔄 In Progress | Initial pose detection and joint angle tests completed; target completion on December 9, 2026 |
| Feature Extraction | ⏳ Not Started | Scheduled for December 9, 2026 |
| Model Training and Validation | ⏳ Not Started | Scheduled for December 9–10, 2026 |
| Posture Classification | ⏳ Not Started | Posture analysis and classifier integration scheduled for December 10–11, 2026 |
| Repetition Counting | ⏳ Not Started | Scheduled for December 10–11, 2026 |


## 1. Dataset Progress

- **Dataset Source:** A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels (Mendeley Data).
- **Dataset File:** Dataset Exercise-wise.zip (2.9 GB).
- **Total videos:** 300
- **Total participants:** 25
- **Current Development/Test split:** 72%/28% (216/84 videos)
- **Proposed Train/Validation/Test split:** 56%/16%/28% (168/48/84 videos)
- **Classes:** Good form and bad form.
- **Selected exercises:** Bodyweight squats and standing dumbbell shoulder presses.
- **Camera views:** Front, side, and diagonal.
- **Data format:** MP4 videos.

**Dataset Link:** https://data.mendeley.com/datasets/kgbb3yn47p/3

### Dataset Distribution

| Exercise | Good Form | Bad Form | Total |
|----------|-----------|----------|-------|
| Bodyweight Squat | 75 | 75 | 150 |
| Shoulder Press | 75 | 75 | 150 |
| **Total** | **150** | **150** | **300** |

### Current Dataset Split

| Dataset | Participants | Videos | Percentage |
|---------|--------------|--------|------------|
| Development | 18 | 216 | 72% |
| Testing | 7 | 84 | 28% |
| **Total** | **25** | **300** | **100%** |

The dataset was divided based on participant IDs to prevent
videos of the same participant from appearing in both the
development and testing sets.

### Proposed Training, Validation, and Testing Split

Since a lightweight posture classification model will be
trained, the existing development set will be further
divided into training and validation sets.

| Dataset | Participants | Videos | Percentage |
|---------|--------------|--------|------------|
| Training | 14 | 168 | 56% |
| Validation | 4 | 48 | 16% |
| Testing | 7 | 84 | 28% |
| **Total** | **25** | **300** | **100%** |

The existing testing set will remain unchanged.
Participants will be separated across all three sets
to prevent data leakage.

The revised dataset split and feature extraction are
scheduled for December 9, 2026.

### Preprocessing Applied

- Extracted videos of the two selected exercises.
- Organized videos based on exercise, posture quality, and camera view.
- Extracted participant IDs and labels from the video filenames.
- Created a CSV file containing the dataset information.
- Divided the dataset into development and testing sets.
- Extracted sample frames for dataset visualization.

Image augmentation and normalization have not been manually
applied since the current implementation uses a pre-trained
pose estimation model.

### Planned Preprocessing

- Extract human body landmarks from the selected exercise videos.
- Check landmark visibility and handle missing measurements.
- Calculate relevant joint angles and body alignment measurements.
- Extract movement features from exercise sequences.
- Prepare the training and validation datasets.
- Normalize the extracted numerical features using statistics from the training set.
- Save the processed features for model training.

Feature extraction and preprocessing for the posture
classification model are scheduled for December 9, 2026.

**Sample data preview:**

![Dataset Sample](../images/dataset_sample.png)

*Figure 1. Sample frames from squat and shoulder press videos
labeled as good and bad form in the dataset.*

The sample frames were taken from the selected exercise videos.
The labels are based on the original video annotations and
do not necessarily indicate the posture quality of each
individual frame.

## 2. Training Progress

### Model Used

- **Pose Estimation Model:** MediaPipe Pose Landmarker Lite (pre-trained)
- **Classification Model:** Multi-Layer Perceptron (MLP) – planned
- **Programming Language:** Python 3.13
- **Current Libraries:** MediaPipe, OpenCV, NumPy, and Matplotlib
- **Planned Training Framework:** TensorFlow/Keras
- **Hardware:** Personal laptop, built-in webcam, and Google Colab cloud resources

The project currently uses MediaPipe's pre-trained pose
estimation model to detect human body landmarks. The detected
landmarks are used to calculate joint angles for exercise
posture analysis.

A lightweight Multi-Layer Perceptron (MLP) will be trained
using the extracted body landmarks, joint angles, and
movement features to classify good and bad exercise form.

MediaPipe will remain pre-trained, while the MLP classifier
will undergo training and validation.

### Proposed Classification Model

| Component | Configuration |
|-----------|---------------|
| Model | Multi-Layer Perceptron (MLP) |
| Input | Extracted body landmarks, joint angles, and movement features |
| Hidden Layer 1 | 64 neurons with ReLU activation |
| Hidden Layer 2 | 32 neurons with ReLU activation |
| Output Layer | 1 neuron with Sigmoid activation |
| Output Classes | Good form and bad form |
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy |
| Training Epochs | Up to 50 epochs with early stopping |
| Training Environment | Google Colab |

The proposed model configuration may be adjusted based on
the training and validation results. A lightweight model
will be used to reduce computational requirements and
minimize the risk of overfitting.

Since the dataset contains video-level posture labels,
movement features will be extracted from exercise sequences
rather than assigning the same posture label to every frame.


### Training Curves (so far)

Training and validation curves are not yet available because
the posture classification model has not been trained.

Training loss, validation loss, training accuracy, and
validation accuracy will be recorded during the scheduled
model training and validation on December 9–10, 2026.


### Current Architecture

```mermaid
flowchart TD
    A["Webcam"]
    B["OpenCV<br/>Video Processing"]
    C["MediaPipe<br/>Pose Detection"]
    D["Joint Angle<br/>Calculation"]
    E["Real-Time<br/>Joint Angle Display"]

    A --> B --> C --> D --> E
```

The current implementation processes webcam footage using
OpenCV. MediaPipe detects the body landmarks, which are used
to calculate joint angles and display the measurements in
real time.

Recorded videos are also supported through a separate pose
detection testing script.

### Planned Architecture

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

The planned architecture will extend the current
implementation by adding a trained posture classification
model and rule-based exercise analysis.

The MLP classifier will classify good and bad exercise
form, while exercise-specific rules will provide posture
feedback and automatic repetition counting.

The classification model will analyze movement sequences,
which may require a short observation period before
providing a posture classification result.

### Implementation Progress

**Initial Pose Detection**

![Pose Detection](../images/pose_detection.png)

*Figure 2. Initial real-time pose detection using MediaPipe.*

The system successfully detects human body landmarks using
a webcam. The detected landmarks and skeleton connections
are displayed on the video along with the current FPS.

**Initial Joint Angle Calculation**

![Joint Angle Calculation](../images/joint_angles.png)

*Figure 3. Initial implementation of joint angle calculation.*

The system calculates joint angles using three selected
body landmarks. Eight joint angles were implemented:

- Left and right knee angles
- Left and right hip angles
- Left and right elbow angles
- Left and right shoulder angles

If the required landmarks have insufficient visibility,
the corresponding angle is displayed as N/A.

**Improved Joint Angle Display**

![Improved Joint Angle Display](../images/joint_angles_sidebar.png)

*Figure 4. Improved interface with a separate information panel.*

The interface was improved by moving the joint angle
measurements to a separate information panel. This prevents
the displayed information from covering the user's body.

A screenshot feature with a five-second countdown was also
implemented to make it easier to capture the results
during exercise testing.

### Preliminary Pose Detection Evaluation

An initial test was conducted using one recorded squat
video from the development dataset to check if the model
could detect body landmarks throughout the video.

| Metric | Result |
|--------|--------|
| Total frames processed | 467 |
| Frames with detected pose | 459 |
| Frames without detected pose | 8 |
| Pose detection rate | 98.29% |

The pose detection rate was calculated by dividing the
number of frames with a detected pose by the total number
of processed frames.

This result only measures pose detection availability
and does not represent posture classification accuracy
or landmark localization accuracy.

### Joint Angle Unit Testing

Unit tests were conducted to check if the joint angle
calculation function produces the expected mathematical
results.

| Test Case | Expected Result | Status |
|-----------|-----------------|--------|
| Acute Angle | 45 degrees | ✅ Passed |
| Right Angle | 90 degrees | ✅ Passed |
| Straight Angle | 180 degrees | ✅ Passed |
| Invalid Points | None | ✅ Passed |

All four unit tests passed successfully in 0.001 seconds.
These tests verify the mathematical calculation of angles
but do not yet measure real-world joint angle accuracy.


### Current Metrics

| Metric | Current Result |
|--------|----------------|
| Training Epochs Completed | 0 |
| Training Loss | Pending |
| Validation Loss | Pending |
| Training Accuracy | Pending |
| Validation Accuracy | Pending |
| Preliminary Pose Detection Rate | 98.29% |
| Joint Angle Unit Test Pass Rate | 100% (4/4) |
| Posture Classification Accuracy | Pending |
| Precision | Pending |
| Recall | Pending |
| F1-score | Pending |
| Repetition Counting Accuracy | Pending |
| Average FPS | Pending |

Training and validation metrics will be recorded once
the MLP posture classification model has been trained.

Posture classification and repetition counting metrics
will be evaluated using the reserved testing dataset
after their implementation is completed.

Reference repetition counts will be manually verified
if they are not provided in the original dataset.

### Planned Evaluation

The following evaluation metrics will be used to measure
the performance of the completed system:

| Metric | Purpose |
|--------|---------|
| Classification Accuracy | Measure the overall correctness of good and bad form predictions |
| Precision | Measure the proportion of predicted bad form instances that are correctly classified |
| Recall | Measure the proportion of actual bad form instances that are correctly detected |
| F1-score | Measure the balance between precision and recall |
| Confusion Matrix | Show correct and incorrect posture classifications |
| Repetition Counting Accuracy | Compare the system's repetition count with the reference count |
| Average FPS | Measure the real-time processing performance of the system |

Posture classification will be evaluated at the video
level using the original dataset labels. Repetition-level
classification will require additional verified labels.

The final evaluation is scheduled for December 12, 2026, with additional testing and verification on December 13, 2026.

## 3. Challenges Encountered & Solutions

| Issue | Status | Resolution |
|-------|--------|------------|
| Python version compatibility | ✅ Fixed | Used Python 3.13 in a separate virtual environment |
| Webcam access issues | ✅ Fixed | Checked webcam availability and tested video capture |
| Large recorded video previews | ✅ Fixed | Resized the video preview while maintaining its aspect ratio |
| Low landmark visibility | 🔄 Addressed | Added visibility checking and displayed N/A for unavailable angles |
| Information covering the body | ✅ Fixed | Created a separate information panel for the measurements |
| Multiple people in the background | ⏳ Ongoing | Configured the model to detect one pose and planned further testing |
| Different camera angles | ⏳ Ongoing | Tested different camera positions for exercise analysis |
| Screenshot overwriting | 🔄 Addressed | Added unique filenames using the current date and time |
| Application window closing issue | 🔄 Addressed | Updated the window closing condition; further verification is needed |

### Anticipated Challenges

| Challenge | Status | Planned Solution |
|-----------|--------|------------------|
| Video-level posture labels | ⏳ Planned | Extract movement features from exercise sequences instead of labeling every individual frame |
| Small training dataset | ⏳ Planned | Use a lightweight MLP model and early stopping to reduce overfitting |
| Data leakage during training | ⏳ Planned | Maintain participant separation across training, validation, and testing sets |
| Missing landmark measurements | ⏳ Planned | Apply visibility checking and handle missing features before model training |
| Real-time classification delay | ⏳ Planned | Use short movement sequences and a lightweight classification model to minimize delays |
| Incorrect repetition counting | ⏳ Planned | Develop and test exercise-specific repetition counting rules |


## 4. Next Steps (Before Final Submission)

- [x] Set up the project environment and required libraries.
- [x] Download and prepare the exercise dataset.
- [x] Divide the dataset into development and testing sets.
- [x] Implement the pre-trained pose estimation model.
- [x] Implement real-time joint angle calculation.
- [x] Conduct initial pose detection and joint angle tests.
- [ ] Complete preliminary pose detection evaluation (December 9, 2026).
- [ ] Divide the development dataset into training and validation sets (December 9, 2026).
- [ ] Extract body landmarks and joint angles from the exercise videos (December 9, 2026).
- [ ] Prepare movement features for model training (December 9, 2026).
- [ ] Develop and train the MLP posture classification model using Google Colab (December 9–10, 2026).
- [ ] Validate the trained model and generate training curves (December 9–10, 2026).
- [ ] Develop posture detection rules for bodyweight squats and standing dumbbell shoulder presses (December 10–11, 2026).
- [ ] Implement automatic repetition counting (December 10–11, 2026).
- [ ] Integrate the trained posture classification model (December 11, 2026).
- [ ] Implement real-time posture feedback (December 11, 2026).
- [ ] Integrate exercise selection into the application (December 11, 2026).
- [ ] Evaluate posture classification accuracy using the reserved testing dataset (December 12, 2026).
- [ ] Calculate precision, recall, and F1-score (December 12, 2026).
- [ ] Generate a confusion matrix (December 12, 2026).
- [ ] Evaluate repetition counting accuracy (December 12, 2026).
- [ ] Conduct real-time performance testing (December 12, 2026).
- [ ] Finalize the application interface (December 13, 2026).
- [ ] Conduct final system testing and verification (December 13, 2026).
- [ ] Record a short demonstration video showing the system's main features (December 13, 2026).
- [ ] Write complete README.md with results (December 13, 2026).