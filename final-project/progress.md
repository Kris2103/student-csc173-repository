# CSC173 Deep Computer Vision Project Progress Report

**Student:** Kristelle Marie M. Ybanez, 2022-1242<br>
**Date:** December 13, 2026<br>
**Repository:** [https://github.com/Kris2103/CSC173-DeepCV-Ybanez](https://github.com/Kris2103/CSC173-DeepCV-Ybanez)<br>
**Project Title:** Formly – Real-Time Exercise Posture Detection

## 📊 Current Status

| Milestone | Status | Notes |
|-----------|--------|-------|
| Project Setup | ✅ Completed | Python environment and required libraries configured |
| Dataset Preparation | ✅ Completed | 300 videos organized using participant-based splitting |
| Pre-trained Model Integration | ✅ Completed | MediaPipe Pose Landmarker implemented |
| Joint Angle Calculation | ✅ Completed | Eight joint angles calculated using 2D and 3D landmarks |
| Baseline Evaluation | ✅ Completed | Preliminary pose detection and baseline MLP evaluated |
| Feature Extraction | ✅ Completed | 2D and 3D features extracted from 216 development videos |
| Initial Training | ✅ Completed | Baseline MLP trained and validated |
| Model Optimization | ✅ Completed | Eight model configurations compared |
| Posture Classification | ✅ Completed | Selected MLP and rule-based posture analysis implemented |
| Repetition Counting | ✅ Completed | Exercise-specific counting rules implemented and tested |
| System Integration | 🔄 In Progress | Webcam and recorded video modes implemented |
| Independent Evaluation | ⏳ Pending | Reserved testing dataset has not yet been evaluated |
| Final Documentation | 🔄 In Progress | Screenshots, training curves, and progress report prepared |

## 1. Dataset Progress

- **Dataset Source:** A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels (Mendeley Data).
- **Dataset File:** Dataset Exercise-wise.zip (2.9 GB).
- **Total videos:** 300
- **Total participants:** 25
- **Original Train/Val/Test split:** 56%/16%/28% (168/48/84 videos)
- **Cleaned Train/Val/Test counts:** 158/48/84 videos
- **Classes implemented:** Good form and bad form.
- **Selected exercises:** Bodyweight squats and standing dumbbell shoulder presses.
- **Camera views:** Front, side, and diagonal.
- **Data format:** MP4 videos.
- **Dataset License:** Creative Commons Attribution 4.0 International (CC BY 4.0).

**Dataset Link:** https://data.mendeley.com/datasets/kgbb3yn47p/3

### Dataset Distribution

| Exercise | Good Form | Bad Form | Total |
|----------|-----------|----------|-------|
| Bodyweight Squat | 75 | 75 | 150 |
| Shoulder Press | 75 | 75 | 150 |
| **Total** | **150** | **150** | **300** |

### Dataset Split

| Dataset | Participants | Original Videos | After Cleaning |
|---------|--------------|-----------------|----------------|
| Training | 14 | 168 | 158 |
| Validation | 4 | 48 | 48 |
| Testing | 7 | 84 | 84 |
| **Total** | **25** | **300** | **290** |

The dataset was divided based on participant IDs to
reduce the risk of data leakage between the training,
validation, and testing sets.

SHA-256 file hashing was performed on the 216
development videos. Five exact duplicate pairs with
conflicting posture labels were identified within
the training dataset.

Both videos from each conflicting pair were excluded
because their correct labels could not be independently
verified.

The cleaned training dataset contains 79 good form
videos and 79 bad form videos. The validation and
testing datasets remained unchanged.

### Preprocessing Applied

- Organized videos according to exercise, posture quality, and camera view.
- Extracted participant IDs and labels from video filenames.
- Created CSV files containing dataset information.
- Applied participant-based dataset splitting.
- Resized frames to a maximum dimension of 640 pixels.
- Sampled video frames at a target rate of 10 FPS.
- Extracted body landmarks using MediaPipe Pose Landmarker.
- Applied landmark visibility checking.
- Calculated eight joint angles using 2D and 3D landmarks.
- Extracted statistical movement features.
- Removed conflicting duplicate training videos.
- Applied median imputation to missing numerical features.
- Standardized features using training-set statistics.

Image augmentation was not manually applied because
the project uses a pre-trained pose estimation model
and trains the classifier using numerical features
rather than raw images.

### Feature Extraction

Eight joint angles were extracted:

- Left and right knee angles
- Left and right hip angles
- Left and right elbow angles
- Left and right shoulder angles

Five statistical measurements were calculated for
each joint angle across the sampled video frames:

| Feature | Description |
|---------|-------------|
| Minimum | Smallest observed joint angle |
| Maximum | Largest observed joint angle |
| Mean | Average joint angle |
| Standard Deviation | Variation in joint angles |
| Range | Difference between maximum and minimum angles |

A total of 40 numerical features were generated for
each video.

| Feature Representation | Processed Videos | Successful | Failed |
|------------------------|------------------|------------|--------|
| 2D Joint Angles | 216 | 216 | 0 |
| 3D Joint Angles | 216 | 216 | 0 |

All development videos were successfully processed.
Missing joint angle measurements were handled using
median imputation during model preprocessing.

Feature extraction for the reserved testing dataset
is still pending.

**Sample data preview:**

![Dataset Sample](../images/dataset_sample.png)

*Figure 1. Sample frames from squat and shoulder press
videos labeled as good and bad form.*

The labels are based on the original video annotations
and do not necessarily represent the posture quality
of each individual frame.

## 2. Training Progress

### Model Used

- **Pose Estimation Model:** MediaPipe Pose Landmarker Lite (pre-trained)
- **Classification Model:** Multi-Layer Perceptron (MLP)
- **Programming Language:** Python 3.13
- **Libraries:** MediaPipe, OpenCV, NumPy, Pandas, Matplotlib, and Scikit-learn
- **Training Framework:** TensorFlow/Keras
- **Local Inference:** NumPy
- **Hardware:** Personal laptop, built-in webcam, and Google Colab T4 GPU

MediaPipe remained pre-trained throughout the project.
Only the MLP posture classification model underwent
training and validation.

The MLP uses statistical joint angle features extracted
from complete exercise videos because the dataset
contains video-level posture labels.

### Selected Model Configuration

| Component              | Configuration                         |
| :--------------------- | :------------------------------------ |
| Model                  | Cleaned 3D Multi-Layer Perceptron (MLP) |
| Feature Representation | 3D joint angle statistics             |
| Input Layer            | 40 numerical features                 |
| Hidden Layer 1         | 64 neurons, ReLU                      |
| Hidden Layer 2         | 32 neurons, ReLU                      |
| Output Layer           | 1 neuron, Sigmoid                     |
| Output Classes         | Good form (0), Bad form (1)            |
| Classification Threshold | 0.5                                 |
| Trainable Parameters   | 4,737                                 |
| Optimizer              | Adam                                  |
| Learning Rate          | 0.001                                 |
| Loss Function          | Binary Cross-Entropy                  |
| Batch Size             | 16                                    |
| Maximum Epochs         | 50                                    |
| Completed Epochs       | 27                                    |
| Best Epoch             | 17                                    |
| Early Stopping         | Patience of 10 epochs                 |
| Early Stopping Monitor | Validation loss                       |
| Restore Best Weights   | Yes                                   |
| Random Seed            | 42                                    |
| Training Framework     | TensorFlow/Keras                      |
| Training Environment   | Google Colab (T4 GPU)                 |

### Model Training Experiments

Eight model configurations were evaluated using
the same validation dataset of 48 videos.

| Model | Accuracy | Precision | Recall | F1-score |
|-------|----------|-----------|--------|----------|
| Baseline 2D MLP | 58.33% | 58.33% | 58.33% | 58.33% |
| Smaller MLP | 54.17% | 54.55% | 50.00% | 52.17% |
| MLP with Dropout | 43.75% | 41.18% | 29.17% | 34.15% |
| Exercise-Specific MLPs | 54.17% | 55.56% | 41.67% | 47.62% |
| Enhanced Feature MLP | 50.00% | 50.00% | 33.33% | 40.00% |
| Original 3D MLP | 64.58% | 66.67% | 58.33% | 62.22% |
| Cleaned 2D MLP | 58.33% | 58.33% | 58.33% | 58.33% |
| **Cleaned 3D MLP** | **62.50%** | **62.50%** | **62.50%** | **62.50%** |

Precision, recall, and F1-score were calculated using
bad form as the positive class.

![Model Comparison](../images/model_comparison.png)

*Figure 2. Validation performance comparison of the
eight MLP model configurations.*

![Feature Representation Comparison](../images/feature_representation_comparison.png)

*Figure 3. Comparison of 2D and 3D joint angle
feature representations.*

The original 3D MLP achieved the highest validation
accuracy of 64.58%.

However, the cleaned 3D MLP was selected because it
achieved the highest validation F1-score and was
trained without the identified conflicting duplicate
videos.

The difference between the two 3D models was small
and does not establish statistically significant
improvement.

### Training Curves (so far)

The selected model completed 27 training epochs.
Early stopping restored the best model weights from
epoch 17 based on validation loss.

![Training and Validation Accuracy](../images/selected_model_accuracy.png)

*Figure 4. Training and validation accuracy of the
selected cleaned 3D MLP.*

![Training and Validation Loss](../images/selected_model_loss.png)

*Figure 5. Training and validation loss of the
selected cleaned 3D MLP.*

| Training Information | Result |
|----------------------|--------|
| Completed Epochs | 27 |
| Best Epoch | 17 |
| Training Time | 14.08 seconds |
| Training Samples | 158 |
| Validation Samples | 48 |

### Current Metrics

| Metric | Train (Best Epoch) | Validation | Test |
|--------|--------------------|------------|------|
| Loss | 0.5006 | 0.6711 | Pending |
| Accuracy | 82.28% | 62.50% | Pending |
| Precision | 83.12% | 62.50% | Pending |
| Recall | 81.01% | 62.50% | Pending |
| F1-score | 82.05% | 62.50% | Pending |

Training metrics are taken from epoch 17, while
validation metrics are based on the restored model.

The training F1-score was calculated from the
recorded training precision and recall.

The difference between training and validation
performance suggests limited generalization to
unseen participants.

The independent testing dataset has not yet been
evaluated.

### Validation Confusion Matrix

![Validation Confusion Matrix](../images/selected_model_confusion_matrix.png)

*Figure 6. Confusion matrix of the selected MLP
evaluated using 48 validation videos.*

| Actual Class | Predicted Good Form | Predicted Bad Form |
|--------------|---------------------|--------------------|
| Good Form | 15 | 9 |
| Bad Form | 9 | 15 |

The selected model correctly classified 30 out of
48 validation videos.

Nine bad form videos were incorrectly classified as
good form, while nine good form videos were
incorrectly classified as bad form.

These results indicate that the classifier should
not be used as the sole basis for posture feedback.

### Validation Performance by Exercise

![Performance by Exercise](../images/performance_by_exercise.png)

*Figure 7. Validation classification performance
for the two supported exercises.*

| Exercise | Accuracy | Precision | Recall | F1-score |
|----------|----------|-----------|--------|----------|
| Bodyweight Squat | 66.67% | 70.00% | 58.33% | 63.64% |
| Shoulder Press | 58.33% | 57.14% | 66.67% | 61.54% |

### Validation Performance by Camera View

![Performance by Camera View](../images/performance_by_camera_view.png)

*Figure 8. Validation classification performance
across different camera views.*

| Camera View | Accuracy | Precision | Recall | F1-score |
|-------------|----------|-----------|--------|----------|
| Front | 75.00% | 75.00% | 75.00% | 75.00% |
| Side | 50.00% | 50.00% | 50.00% | 50.00% |
| Diagonal | 62.50% | 62.50% | 62.50% | 62.50% |

The results suggest that classification performance
varies depending on the exercise and camera view.

However, the validation dataset contains only four
participants, limiting the conclusions that can be
drawn from these results.

### Local Model Deployment

The selected MLP was exported in Keras and NumPy
formats to support local inference without requiring
TensorFlow.

| Metric | Result |
|--------|--------|
| Validation Samples | 48 |
| Matching Keras and NumPy Predictions | 48 |
| Prediction Agreement | 100% |
| Maximum Probability Difference | Approximately 0.0000001192 |

The prediction agreement verifies consistency between
the two implementations and does not represent
posture classification accuracy.

### Current Architecture

```mermaid
flowchart TD
    A["Webcam or<br/>Recorded Video"]
    B["OpenCV<br/>Video Processing"]
    C["MediaPipe<br/>Pose Detection"]
    D["3D Joint Angle<br/>Calculation"]
    E["Statistical<br/>Feature Extraction"]
    F["MLP Posture<br/>Classification"]
    G["Rule-Based<br/>Posture Analysis"]
    H["Movement Analysis"]
    I["Repetition Counter"]
    J["Formly Interface<br/>Feedback and Results"]

    A --> B --> C --> D
    D --> E --> F
    D --> G
    G --> H --> I
    F --> J
    G --> J
    I --> J
    D --> J
```

The system uses MediaPipe to detect body landmarks
and calculate eight 3D joint angles.

The MLP classifies aggregated movement features,
while exercise-specific rules independently provide
posture feedback and automatic repetition counting.

### Implementation Progress

**Initial Pose Detection**

![Pose Detection](../images/pose_detection.png)

*Figure 9. Initial real-time pose detection using
MediaPipe.*

The initial implementation detected body landmarks
and displayed skeleton connections and processing FPS.

**Initial Joint Angle Calculation**

![Joint Angle Calculation](../images/joint_angles.png)

*Figure 10. Initial implementation of 2D joint angle
calculation.*

The system initially calculated eight joint angles
using 2D image landmarks.

**Improved Joint Angle Display**

![Improved Joint Angle Display](../images/joint_angles_sidebar.png)

*Figure 11. Improved interface with a separate
information panel.*

The joint angle measurements were moved to a
separate information panel to prevent information
from covering the user's body.

The system was later extended to use estimated 3D
world landmarks.

**Integrated Application – Bodyweight Squat**

![Integrated Squat Detection](../images/formly_squat.png)

*Figure 12. Updated Formly application demonstrating
real-time bodyweight squat analysis using a webcam.*

The integrated application displays detected body
landmarks, 3D joint angles, movement stages, repetition
counts, rule-based posture feedback, and experimental
MLP classification.

**Integrated Application – Standing Dumbbell Shoulder Press**

![Integrated Shoulder Press Detection](../images/formly_shoulder_press.png)

*Figure 13. Updated Formly application demonstrating
standing dumbbell shoulder press analysis using a
recorded development video.*

The system applies exercise-specific posture analysis
and repetition counting rules.

The recorded video mode generates an MLP prediction
after the complete video has been processed.

**Dataset attribution for Figures 1 and 13:**

Duddela Sai Prashanth, Priya Kamath, Rakshith Bhandary,
S Ashlesh Pai, Pratham PN, Advith P, and Abhishek
Mashetty, "A Multi-View Raw Video Dataset of Seven
Fitness Exercises with Good/Bad Form Labels,"
Mendeley Data, Version 3, 2026.

https://doi.org/10.17632/kgbb3yn47p.3

Licensed under CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/

The dataset sample was prepared by extracting video
frames. The shoulder press screenshot was modified
by adding pose landmarks and the Formly interface.

### Current Application Features

- Real-time webcam pose detection
- Recorded video processing
- Exercise selection
- Eight 3D joint angle measurements
- Rule-based posture feedback
- Automatic repetition counting
- Experimental live MLP classification
- Full-video MLP classification
- Processing FPS display
- Session reset controls
- Screenshot capture with a five-second countdown

The squat analyzer checks knee flexion and differences
between the left and right knee angles.

The shoulder press analyzer checks elbow extension,
shoulder elevation, and differences between the left
and right elbow angles.

The repetition counter uses a state-based algorithm
that identifies the starting position, target
position, and return to the starting position.

### Preliminary Pose Detection Evaluation

| Metric | Result |
|--------|--------|
| Processed Frames | 467 |
| Frames with Detected Pose | 459 |
| Frames without Detected Pose | 8 |
| Pose Detection Rate | 98.29% |

This result measures pose detection availability
rather than posture classification or landmark
localization accuracy.

### Repetition Counting Evaluation

Two development videos were manually reviewed to
establish reference repetition counts.

The initial counting algorithm underestimated the
number of completed repetitions. Diagnostic testing
was conducted, and movement counting thresholds
were adjusted.

| Exercise | Manual Count | Initial Count | Improved Count | Count Agreement |
|----------|--------------|---------------|----------------|-----------------|
| Bodyweight Squat | 14 | 1 | 14 | 100.00% |
| Shoulder Press | 12 | 3 | 11 | 91.67% |
| **Total** | **26** | **4** | **25** | **96.15%** |

Count agreement was calculated using the absolute
counting error relative to the manual reference count.

The combined absolute counting error decreased
from 22 repetitions to one repetition.

These results were obtained using the same two
development videos used to adjust the thresholds.
They do not represent independent repetition
counting accuracy.

### Real-Time Performance Evaluation

| Metric | Development Video Tests | Integrated Webcam Test |
|--------|-------------------------|------------------------|
| Processed Frames | 927 | 1,705 |
| Detected Frames | 908 | 1,666 |
| Pose Detection Rate | 97.95% | 97.71% |
| Processing FPS | 28.51 | 19.97 |

The integrated webcam test achieved a valid tracking
rate of 22.11%, indicating that pose detection does
not always provide sufficient joint measurements
for exercise analysis.

Further testing under improved camera positioning
and body visibility is needed.

### Integrated Recorded Video Testing

The integrated application was tested using a
recorded shoulder press video from the development
dataset.

| Metric | Result |
|--------|--------|
| Processed Frames | 460 |
| Pose Detection Rate | 100.00% |
| Valid Tracking Rate | 100.00% |
| Manual Repetition Count | 12 |
| System Repetition Count | 11 |
| Processing FPS | 29.34 |
| Processing Time | 15.68 seconds |
| Dataset Label | Good Form |
| MLP Prediction | Bad Form |
| Bad-form Score | 62.55% |

The system successfully processed the complete video
and generated an MLP prediction.

However, the predicted label did not match the
original dataset label.

Feature sampling consistency between the integrated
application and the training feature extraction
procedure requires further verification.

### Automated Unit Testing

| Component | Passed Tests |
|-----------|--------------|
| 2D Joint Angle Calculator | 4/4 |
| 3D Joint Angle Calculator | 6/6 |
| Posture Classifier | 11/11 |
| Posture Analyzer | 7/7 |
| Repetition Counter | 15/15 |
| Movement Analyzer | 10/10 |
| **Total** | **53/53** |

All 53 unit tests passed before the latest
application integration changes.

These tests verify individual software components
but do not establish real-world classification
accuracy.

### Evaluation Summary

| Metric | Current Result |
|--------|----------------|
| Validation Classification Accuracy | 62.50% |
| Validation Precision | 62.50% |
| Validation Recall | 62.50% |
| Validation F1-score | 62.50% |
| Preliminary Pose Detection Rate | 98.29% |
| Development Repetition Count Agreement | 96.15% |
| Development Video Processing FPS | 28.51 |
| Integrated Webcam Processing FPS | 19.97 |
| Automated Unit Tests | 53/53 |
| Independent Classification Evaluation | Pending |
| Independent Repetition Counting Evaluation | Pending |

The selected MLP will be evaluated using the
reserved testing dataset of 84 videos from seven
participants.

The trained model and preprocessing parameters
will remain unchanged during independent evaluation.

## 3. Challenges Encountered & Solutions

| Issue | Status | Resolution or Mitigation |
|-------|--------|--------------------------|
| Python version compatibility | ✅ Fixed | Used Python 3.13 in a separate virtual environment to ensure compatibility with the required libraries. |
| Webcam access issues | ✅ Fixed | Tested webcam availability and video capture configurations. |
| Large video previews | ✅ Fixed | Resized video previews while maintaining their original aspect ratio. |
| Information covering the body | ✅ Fixed | Created a separate information panel for joint angles, posture feedback, and repetition counts. |
| Low landmark visibility | 🔄 Mitigated | Applied a landmark visibility threshold of 0.5 and excluded joint angles calculated from insufficiently visible landmarks to reduce unreliable measurements. |
| Different camera angles | 🔄 Mitigated | Used estimated 3D world landmarks to incorporate depth information and evaluated classification performance across front, side, and diagonal camera views. |
| Multiple people in the background | 🔄 Ongoing | Configured MediaPipe to detect one pose at a time, although correct target identification is not guaranteed. |
| Low classification accuracy using 2D joint angles | 🔄 Mitigated | Transitioned from 2D image landmarks to estimated 3D world landmarks. Validation accuracy improved from 58.33% to 64.58% using the original training dataset and from 58.33% to 62.50% using the cleaned training dataset. |
| Conflicting duplicate video labels | 🔄 Mitigated | Used SHA-256 file hashing to identify five duplicate video pairs with conflicting labels and excluded the ten affected training videos. |
| Missing numerical features | 🔄 Mitigated | Applied median imputation using statistics calculated from the training dataset. |
| Limited training dataset | 🔄 Mitigated | Used a lightweight MLP architecture and early stopping to reduce the risk of overfitting. |
| Limited model generalization | 🔄 Ongoing | Evaluated eight model configurations, selected the model with the highest validation F1-score, and retained independent rule-based posture feedback. |
| Incorrect repetition counting | 🔄 Mitigated | Conducted diagnostic testing and adjusted exercise-specific movement thresholds, reducing the combined counting error from 22 repetitions to one repetition on two development videos. |
| Local TensorFlow dependency | ✅ Addressed | Exported the trained MLP model for NumPy-based inference without requiring TensorFlow in the local environment. |
| Screenshot overwriting | ✅ Fixed | Generated unique screenshot filenames using timestamps. |
| Application window closing issues | 🔄 Mitigated | Implemented keyboard exit controls and window visibility checking. |
| Differences between live and training features | 🔄 Ongoing | Implemented rolling-window feature extraction for webcam classification and identified live MLP predictions as experimental. |
| Recorded video feature sampling consistency | 🔄 Ongoing | Identified the need to verify consistency between the integrated application and the original training feature extraction procedure. |
| Low webcam tracking availability | 🔄 Ongoing | Added tracking status indicators and identified the need for further testing under improved camera positioning and body visibility. |


## 4. Next Steps (Before Final Submission)

- [x] Set up the project environment and required libraries.
- [x] Download and prepare the exercise dataset.
- [x] Complete participant-based dataset splitting.
- [x] Implement the pre-trained pose estimation model.
- [x] Implement 2D and 3D joint angle calculations.
- [x] Complete preliminary pose detection evaluation.
- [x] Extract numerical features from development videos.
- [x] Identify and exclude conflicting duplicate training videos.
- [x] Train the baseline MLP model.
- [x] Compare eight model configurations.
- [x] Complete model training and validation.
- [x] Generate training curves and validation graphs.
- [x] Select and export the final MLP model.
- [x] Verify NumPy inference against Keras predictions.
- [x] Implement exercise-specific posture analysis.
- [x] Implement automatic repetition counting.
- [x] Conduct repetition counting diagnostic experiments.
- [x] Complete 53 automated unit tests.
- [x] Integrate the trained posture classification model.
- [x] Implement real-time posture feedback.
- [x] Implement exercise selection and session reset controls.
- [x] Implement webcam and recorded video modes.
- [x] Conduct initial real-time performance testing.
- [x] Implement the integrated application interface.
- [x] Capture updated application screenshots.
- [x] Organize screenshots and validation figures.
- [ ] Complete verification of exercise selection and reset controls.
- [ ] Verify recorded video feature sampling consistency.
- [ ] Extract features from the reserved testing dataset.
- [ ] Evaluate independent classification accuracy.
- [ ] Calculate independent precision, recall, and F1-score.
- [ ] Generate the independent testing confusion matrix.
- [ ] Conduct independent repetition counting evaluation.
- [ ] Complete final system testing and verification.
- [ ] Commit and push the integrated application.
- [ ] Record a five-minute demonstration video.
- [ ] Write complete README.md with results.
- [ ] Complete final project submission.

### Updated Project Schedule

| Phase | Status | Target Completion |
|-------|--------|-------------------|
| Phase 1 – Project Setup | ✅ Completed | December 8, 2026 |
| Phase 2 – Dataset Preparation | ✅ Completed | December 8, 2026 |
| Phase 3 – Pose Detection | ✅ Completed | December 8, 2026 |
| Phase 4 – Joint Angle Calculation | ✅ Completed | December 8–13, 2026 |
| Phase 5 – Feature Extraction | ✅ Completed | December 13, 2026 |
| Phase 6 – Model Training and Validation | ✅ Completed | December 13, 2026 |
| Phase 7 – Posture Analysis and Repetition Counting | ✅ Completed | December 13, 2026 |
| Phase 8 – System Integration and Evaluation | 🔄 In Progress | December 14, 2026 |
| Phase 9 – Final Testing and Documentation | ⏳ Pending | December 14, 2026 |

The main application features have been successfully
implemented, including pose detection, 3D joint angle
calculation, posture classification, real-time feedback,
and automatic repetition counting.

The remaining activities focus on independent model evaluation, final system verification, documentation, and demonstration preparation.

The project continues to follow its proposed objectives,
with final implementation, independent evaluation, and documentation scheduled for completion on December 14, 2026.