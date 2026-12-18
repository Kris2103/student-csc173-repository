# Formly — Real-Time Exercise Posture Detection

**CSC173 Intelligent Systems Final Project**<br>
*Mindanao State University - Iligan Institute of Technology*<br>
**Student:** Kristelle Marie M. Ybanez, 2022-1242<br>
**Semester:** AY 2026–2027, Sem 1

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange)](https://tensorflow.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose_Landmarker-green)](https://ai.google.dev/edge/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1-red)](https://opencv.org)
[![NumPy](https://img.shields.io/badge/NumPy-Inference-blue)](https://numpy.org)

## Abstract

Maintaining proper exercise posture is important for effective physical
training, particularly for individuals who exercise without professional
supervision. However, beginners may find it difficult to identify incorrect
body alignment and monitor their repetitions independently. This project
presents Formly, a computer vision application that provides real-time
exercise posture feedback and automatic repetition counting for bodyweight
squats and standing dumbbell shoulder presses.

The system uses a pre-trained MediaPipe Pose Landmarker to detect body
landmarks and calculate three-dimensional joint angles. Rule-based posture
analysis provides movement feedback, while a trained Multilayer Perceptron
(MLP) classifies exercise recordings as Good Form or Bad Form using 40
statistical joint angle features. The project utilizes 300 recordings
selected from a publicly available multi-view exercise dataset, with 287
recordings retained after duplicate exclusions.

The selected model achieved 62.50% validation accuracy and 58.02% held-out
testing accuracy, with a testing F1-score of 59.52%. Repetition counting
evaluation achieved an overall count agreement of 68.55%, with 91.86%
for squats and 41.10% for shoulder presses. The headless repetition
counting pipeline achieved an average processing speed of 32.26 frames
per second.

The results demonstrate the feasibility of integrating pose estimation,
lightweight posture classification, and movement-based repetition counting
into a single application, while identifying limitations in classification
generalization and shoulder press repetition detection.

The current application also summarizes rule-based warnings for completed
movements within a session. This addition came after the reported evaluation.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
  - [Demo](#demo)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)
- [GitHub Pages](#github-pages)

## Introduction

### Problem Statement

Physical exercise is an important component of maintaining health and
physical fitness. Exercises such as bodyweight squats and standing
dumbbell shoulder presses are commonly performed in gyms and home
workout environments.

However, individuals who exercise independently may have difficulty
maintaining proper posture, identifying movement errors, and accurately
counting repetitions. Beginners may also have limited access to
professional exercise instruction due to financial or accessibility
constraints.

Computer vision provides an opportunity to monitor exercise movements
using ordinary cameras without requiring specialized motion capture
equipment or wearable sensors.

Formly addresses this problem by combining pose estimation, joint angle
analysis, posture classification, and repetition counting in a
camera-based application.

### Objectives

### Objectives

The general objective of this project is to develop a computer vision application for real-time exercise posture monitoring.

Specifically, the project aims to:

- Implement a pretrained pose estimation model to detect human body landmarks from webcam input and recorded videos.
- Calculate joint angles using estimated three-dimensional body landmarks and analyze body alignment during bodyweight squats and standing dumbbell shoulder presses.
- Identify selected posture deviations through rule-based analysis.
- Train a lightweight posture classification model using statistical joint angle features.
- Provide real-time posture feedback and automatic repetition counting.
- Evaluate posture classification performance, repetition counting performance, and real-time processing speed.

![Exercise Dataset Samples](images/dataset_sample.png)

*Figure 1. Sample recordings of the selected exercises from the
multi-view exercise dataset [3].*

## Related Work

### Real-Time Exercise Posture Monitoring

Kumaresan and Asmawi [1] investigated real-time exercise posture
monitoring using MediaPipe and Python. Their work is relevant to
camera-based exercise monitoring and the use of human pose landmarks
for movement analysis.

Formly adopts a similar pose-based approach while incorporating
three-dimensional joint angle features and a separately trained
posture classification model.

### Human Pose Estimation

Bazarevsky et al. [2] introduced BlazePose, a lightweight human pose
estimation approach designed for real-time body tracking.

MediaPipe Pose Landmarker provides body landmarks that can be used
for movement analysis and joint angle calculation [4]. Its estimated
world landmarks allow Formly to analyze three-dimensional joint
relationships rather than relying exclusively on two-dimensional
image coordinates.

### Multi-View Exercise Datasets

The dataset provided by Prashanth et al. [3] contains exercise
recordings with Good Form and Bad Form labels captured from
multiple camera viewpoints.

This dataset provides the labeled recordings required for training
and evaluating Formly's posture classification model.

### Research Gap

Pose estimation provides body landmark locations but does not
directly determine whether an exercise is performed correctly.

Rule-based joint angle analysis can identify selected movement
conditions, but fixed thresholds may not capture all variations
in exercise technique.

Formly explores the integration of rule-based posture feedback,
statistical joint angle classification, and independent repetition
counting within a single application.

The project also investigates the effects of two-dimensional and
three-dimensional feature representations, dataset cleaning,
exercise type, and camera viewpoint on classification performance.

## Methodology

### Dataset

The project uses the following publicly available dataset:

**A Multi-View Raw Video Dataset of Seven Fitness Exercises with
Good/Bad Form Labels** [3].

- **Source:** Mendeley Data
- **Version:** 3
- **DOI:** 10.17632/kgbb3yn47p.3
- **License:** Creative Commons Attribution 4.0 International
- **Dataset URL:** https://data.mendeley.com/datasets/kgbb3yn47p/3

Only the squat and shoulder press recordings were selected from
the original dataset.

#### Dataset Distribution

| Category | Number of Videos |
|---|---:|
| Bodyweight squat | 150 |
| Standing dumbbell shoulder press | 150 |
| Good Form | 150 |
| Bad Form | 150 |
| Front view | 100 |
| Side view | 100 |
| Diagonal view | 100 |
| Total selected recordings | 300 |

#### Dataset Splitting

The dataset was divided using participant identifiers to prevent the same participant identifier from appearing across the training, validation, and testing partitions.

A random seed of 42 was used during dataset splitting.

| Partition | Original Videos | Excluded Videos | Retained Videos | Participant IDs |
|---|---:|---:|---:|---:|
| Training | 168 | 10 | 158 | 14 |
| Validation | 48 | 0 | 48 | 4 |
| Testing | 84 | 3 | 81 | 7 |
| Total | 300 | 13 | 287 | 25 |

The original training, validation, and testing proportions were
56%, 16%, and 28%, respectively.

#### Dataset Cleaning

SHA-256 file hashing was used to identify exact duplicate recordings.

The complete dataset audit identified:

- Eight exact duplicate groups.
- Six duplicate groups containing conflicting classification labels.
- Three duplicate groups spanning the training and testing partitions.

Ten training recordings with conflicting duplicate labels were
excluded before training the cleaned models.

Three testing recordings that duplicated training recordings were
excluded before evaluating test predictions.

The selected model was not retrained after the testing exclusions.

Exact duplicate detection does not identify all possible
near-duplicate recordings. Additional labeling inconsistencies
may remain in the dataset.

#### Preprocessing

The following preprocessing operations were applied:

- Selection of squat and shoulder press recordings.
- Participant-identifier-based dataset splitting.
- Exact duplicate detection and exclusion.
- Video frame sampling at a target rate of 10 FPS.
- Frame resizing with a maximum dimension of 640 pixels while
  preserving the original aspect ratio.
- Conversion from BGR to RGB for MediaPipe processing.
- Body landmark detection using MediaPipe Pose Landmarker.
- Joint angle calculation using estimated 3D world landmarks.
- Statistical feature extraction.
- Median imputation for missing feature values.
- Feature standardization using StandardScaler.

The imputation and standardization parameters were fitted using
the training dataset only.

### Architecture

#### System Architecture

Formly shares one set of measurements across several tasks.

1. OpenCV reads frames. Pretrained MediaPipe estimates world landmarks before the webcam preview is mirrored.
2. Formly calculates eight 3D joint angles. Frame-level rules check selected conditions while a separate movement analyzer tracks exercise stages.
3. The counter confirms completed cycles. History stores distinct rule warnings for each cycle and updates the three session totals.
4. The trained MLP receives 40 angle statistics. Webcam mode uses movement-aware rolling windows. Recorded-file mode scores an uninterrupted clip at playback completion.
5. The persistent summary shows counts, warnings and frame coverage. Webcam sessions include processing speed. Only recorded-file summaries include a final model score.

![Formly System Architecture](images/system_architecture.png)

*Figure 2. Original processing pipeline. The final application adds history and persistent summaries downstream of these components.*

#### Pose Estimation

The system uses the pre-trained MediaPipe Pose Landmarker Lite
model to detect human body landmarks.

The detected landmarks are used to calculate joint angles and
analyze exercise movements.

MediaPipe was used as a pre-trained feature extraction component
and was not retrained during this project.

![Pose Detection](images/pose_detection.png)

*Figure 3. Human pose landmark detection.*

#### Joint Angle Calculation

Joint angles are calculated using three landmark coordinates.

The angle between two vectors is obtained using the dot product
and inverse cosine.

The following eight joint angles are extracted:

- Left knee
- Right knee
- Left hip
- Right hip
- Left elbow
- Right elbow
- Left shoulder
- Right shoulder

Landmarks with insufficient visibility are excluded from the
corresponding joint angle calculation.

![Joint Angle Calculation](images/joint_angles.png)

*Figure 4. Joint angle calculation and visualization.*

![Joint Angle Interface](images/joint_angles_sidebar.png)

*Figure 5. Joint angle monitoring interface.*

#### Feature Extraction

Five statistical features are calculated for each joint angle
across the sampled video frames.

| Statistical Feature | Description |
|---|---|
| Minimum | Smallest observed joint angle |
| Maximum | Largest observed joint angle |
| Mean | Average joint angle |
| Standard deviation | Variation in joint angles |
| Range | Difference between maximum and minimum angles |

Eight joints and five statistics produce 40 input features
for each exercise recording.

Both 2D image-based angles and estimated 3D world-landmark-based
angles were investigated during model experimentation.

The selected model uses the 3D statistical features.

#### Posture Classification Model

A lightweight Multilayer Perceptron was trained using
TensorFlow and Keras.

The selected architecture consists of an input layer,
two fully connected hidden layers, and a binary output layer.

![Formly MLP Architecture](images/mlp_architecture.png)

*Figure 6. Architecture of the selected Cleaned 3D MLP posture classification model.*

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 40 | None |
| Hidden Layer 1 | 64 | ReLU |
| Hidden Layer 2 | 32 | ReLU |
| Output | 1 | Sigmoid |

**Total trainable parameters:** 4,737

The model uses the following classification labels:

- 0 — Good Form
- 1 — Bad Form

#### Rule-Based Posture Analysis

The rule-based component evaluates selected joint angle
conditions for each supported exercise.

| Exercise | Selected Conditions |
|---|---|
| Bodyweight squat | Knee flexion, squat depth, and left-right knee angle differences |
| Standing dumbbell shoulder press | Elbow extension, shoulder elevation, and left-right elbow angle differences |

The feedback component operates independently of the MLP
classification.

These conditions represent selected movement checks rather
than a comprehensive assessment of exercise technique.

#### Repetition Counting

Repetition counting is implemented using movement stages
and a state-based counting mechanism.

| Exercise | Movement Sequence |
|---|---|
| Bodyweight squat | Standing → Bottom → Standing |
| Standing dumbbell shoulder press | Starting → Overhead → Starting |

A repetition is counted after the required movement sequence
is completed.

Consecutive stable frames are required before accepting
movement stage transitions to reduce sensitivity to
temporary landmark fluctuations.

#### Session summary and repetition history

The existing counter decides when a cycle completes. After a stable start,
the logger begins on the first tracked departure from that position. It
collects distinct warning messages through the confirmed return. A stable
return before the target discards the attempt. Ten consecutive missing
frames reset the counter's pending movement and discard pending warnings.
Idle frames and ordinary coaching instructions do not produce entries.

- **With posture warnings** (amber) means at least one observed knee or
  elbow imbalance (left-right difference above 20°), or extended elbows
  (at least 160°) with shoulder elevation below 150° during a press.
  A detected warning takes precedence over missing data. The entry retains
  both the original messages and a separate tracking sufficiency flag.
- **Uncertain** (gray) means no warning was observed but a frame during
  the active cycle lacked valid tracking, both knee measurements for a
  squat, or both elbow and shoulder pairs for a press. Even one missing
  required measurement prevents a clear assessment.
- **No warnings detected** (green) means all required measurements were
  available throughout the observed cycle and none of those rules fired.
  This does not establish correct or safe technique.

The panel shows three recent entries, newest first. The full in-memory
session stores exercise, repetition number, status, messages and tracking
sufficiency. Press **R** in either mode to clear the session. Switching
exercises on webcam also clears it. Resetting a recorded clip skips its
whole-video prediction. Exiting discards history.

The classifier never grades or gates individual repetitions. The architecture
figure depicts the original pipeline. History reads the counter and posture
outputs downstream without feeding back into either.

#### Hyperparameters

| Parameter | Value |
|---|---|
| Framework | TensorFlow/Keras |
| Input features | 40 |
| Hidden layers | 64, 32 |
| Batch size | 16 |
| Learning rate | 0.001 |
| Maximum epochs | 50 |
| Actual epochs | 27 |
| Best epoch | 17 |
| Optimizer | Adam |
| Loss function | Binary Cross-Entropy |
| Hidden activation | ReLU |
| Output activation | Sigmoid |
| Early stopping monitor | Validation loss |
| Early stopping patience | 10 |
| Random seed | 42 |
| Classification threshold | 0.5 |

### Training Code Snippet

The selected MLP was trained in Google Colab using
TensorFlow and Keras.

The following snippet illustrates the selected model
architecture and training configuration.

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)

model = keras.Sequential([
    keras.Input(shape=(40,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid")
], name="Formly_Cleaned_3D_MLP")

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=[
        keras.metrics.BinaryAccuracy(
            name="accuracy"
        ),
        keras.metrics.Precision(
            name="precision"
        ),
        keras.metrics.Recall(
            name="recall"
        )
    ]
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    mode="min",
    restore_best_weights=True
)

history = model.fit(
    X_train_3d_clean,
    y_train_3d_clean,
    validation_data=(
        X_val_3d_clean,
        y_val_3d_clean
    ),
    epochs=50,
    batch_size=16,
    callbacks=[early_stopping],
    shuffle=True
)
```

The training snippet assumes that feature extraction,
dataset preparation, imputation, and standardization
have already been completed.

The complete training workflow is available in:

[Formly MLP Training Notebook](notebooks/Formly_MLP_Training.ipynb)

The trained model was exported as a Keras model and as
NumPy inference parameters.

The NumPy implementation reproduced all 48 validation
classification decisions of the original Keras model,
allowing local inference without installing TensorFlow.

## Experiments & Results

### Experimental Setup

Model training and experimentation were conducted using
Google Colab with TensorFlow and Keras.

The integrated application was developed and tested
locally using Python 3.13.7, OpenCV, MediaPipe, and NumPy.

Eight model configurations were evaluated using the
validation dataset.

The selected model was subsequently evaluated using
the retained held-out testing partition.

### Metrics

The following metrics were used for evaluation:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Repetition count agreement
- Mean absolute error
- Pose detection rate
- Valid tracking rate
- Processing frames per second (FPS)

Bad Form is treated as the positive class for precision,
recall, and F1-score.

### Model Comparison

| Model | Validation Accuracy | Validation F1-score |
|---|---:|---:|
| Baseline 2D MLP | 58.33% | 58.33% |
| Smaller 2D MLP | 54.17% | 52.17% |
| Dropout 2D MLP | 43.75% | 34.15% |
| Exercise-Specific 2D MLPs | 54.17% | 47.62% |
| Enhanced 2D MLP | 50.00% | 40.00% |
| Original 3D MLP | 64.58% | 62.22% |
| Cleaned 2D MLP | 58.33% | 58.33% |
| **Cleaned 3D MLP** | **62.50%** | **62.50%** |

![Model Comparison](results/figures/model_comparison.png)

*Figure 7. Validation performance of the eight evaluated
model configurations.*

The Cleaned 3D MLP was selected because it achieved the
highest validation F1-score.

Although the Original 3D MLP achieved higher validation
accuracy, the selected model achieved a slightly higher
F1-score.

The difference is small and does not establish a
statistically significant improvement.

![Feature Representation Comparison](results/figures/feature_representation_comparison.png)

*Figure 8. Comparison of 2D and 3D feature representations.*

### Training Performance

The selected model completed 27 training epochs, with
the best validation loss obtained at epoch 17.

Early stopping restored the model weights from the
best epoch.

| Training Information | Result |
|---|---:|
| Actual epochs | 27 |
| Best epoch | 17 |
| Training time | 14.08 seconds |
| Best-epoch training accuracy | 82.28% |
| Validation accuracy | 62.50% |
| Validation loss | 0.6711 |

![Training Accuracy](results/figures/selected_model_accuracy.png)

*Figure 9. Training and validation accuracy.*

![Training Loss](results/figures/selected_model_loss.png)

*Figure 10. Training and validation loss.*

The difference between training and validation performance
indicates limited generalization and possible overfitting.

### Posture Classification Results

The selected model was evaluated using 48 validation
recordings and 81 retained held-out testing recordings.

| Metric | Validation | Held-Out Testing |
|---|---:|---:|
| Number of samples | 48 | 81 |
| Correct predictions | 30 | 47 |
| Incorrect predictions | 18 | 34 |
| Accuracy | 62.50% | 58.02% |
| Precision | 62.50% | 56.82% |
| Recall | 62.50% | 62.50% |
| F1-score | 62.50% | 59.52% |

![Validation and Testing Comparison](results/figures/validation_test_comparison.png)

*Figure 11. Validation and held-out testing performance.*

The majority-class baseline achieved 50.62% accuracy
on the retained testing partition.

The selected model exceeded this baseline by approximately
7.41 percentage points.

However, its classification performance remains limited.

### Confusion Matrix

![Validation Confusion Matrix](results/figures/selected_model_confusion_matrix.png)

*Figure 12. Validation confusion matrix.*

| Actual / Predicted | Good Form | Bad Form |
|---|---:|---:|
| Good Form | 22 | 19 |
| Bad Form | 15 | 25 |

![Testing Confusion Matrix](results/figures/test_confusion_matrix.png)

*Figure 13. Held-out testing confusion matrix.*

The selected model correctly classified 25 of the 40
bad-form recordings.

However, 15 bad-form recordings were incorrectly
classified as good form.

This limitation is particularly important when interpreting
the system's suitability for exercise posture assessment.

### Performance by Exercise

| Exercise | Samples | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Squat | 39 | 66.67% | 63.64% | 73.68% | 68.29% |
| Shoulder press | 42 | 50.00% | 50.00% | 52.38% | 51.16% |

![Performance by Exercise](results/figures/test_performance_by_exercise.png)

*Figure 14. Held-out classification performance by exercise.*

The model demonstrated stronger classification performance
for squats than for shoulder presses.

### Performance by Camera View

| Camera View | Samples | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Front | 28 | 60.71% | 58.82% | 71.43% | 64.52% |
| Side | 25 | 52.00% | 50.00% | 58.33% | 53.85% |
| Diagonal | 28 | 60.71% | 61.54% | 57.14% | 59.26% |

![Performance by Camera View](results/figures/test_performance_by_camera_view.png)

*Figure 15. Held-out classification performance by camera view.*

The results indicate that classification performance
varies across camera viewpoints.

The side-view recordings produced the lowest testing
accuracy among the three evaluated viewpoints.

### Repetition Counting Results

Repetition counting was evaluated using 12 selected
held-out recordings covering both exercises, both
classification labels, and all three camera viewpoints.

Manual repetition counts were recorded by one observer
before automated evaluation.

Count agreement was calculated using:

Count Agreement = max(0, 1 - Total Absolute Error /
Total Manual Repetitions) × 100%

| Metric | Squat | Shoulder Press | Overall |
|---|---:|---:|---:|
| Videos | 6 | 6 | 12 |
| Manual repetitions | 86 | 73 | 159 |
| Predicted repetitions | 79 | 30 | 109 |
| Total absolute error | 7 | 43 | 50 |
| Mean absolute error | 1.17 | 7.17 | 4.17 |
| Count agreement | 91.86% | 41.10% | 68.55% |
| Exact count matches | 1/6 | 0/6 | 1/12 |

![Repetition Count Comparison](results/figures/repetition_count_comparison.png)

*Figure 16. Comparison of manual and predicted repetition counts.*

![Repetition Count Agreement](results/figures/repetition_count_agreement.png)

*Figure 17. Repetition count agreement by exercise.*

The system achieved substantially better repetition
counting performance for squats than for shoulder presses.

Count agreement measures aggregate counting error rather
than individual repetition detection accuracy.

### Development and Held-Out Evaluation

| Metric | Development | Held-Out Testing |
|---|---:|---:|
| Videos | 2 | 12 |
| Manual repetitions | 26 | 159 |
| Predicted repetitions | 25 | 109 |
| Total absolute error | 1 | 50 |
| Count agreement | 96.15% | 68.55% |

![Development and Testing Comparison](results/figures/repetition_development_test_comparison.png)

*Figure 18. Development and held-out repetition count agreement.*

The development recordings were used during movement
threshold adjustment and are therefore not considered
independent test samples.

The lower held-out performance indicates that the
movement thresholds do not generalize equally well
across exercise recordings.

### Real-Time Processing Performance

The headless repetition counting pipeline was evaluated
using the 12 selected held-out recordings.

| Metric | Squat | Shoulder Press | Overall |
|---|---:|---:|---:|
| Processed frames | 2,751 | 2,875 | 5,626 |
| Pose detection rate | 96.51% | 96.97% | 96.75% |
| Valid tracking rate | 96.51% | 96.00% | 96.25% |
| Processing FPS | 32.78 | 31.78 | 32.26 |

![Processing Performance](results/figures/repetition_processing_fps.png)

*Figure 19. Headless processing speed by exercise.*

The headless evaluation excludes graphical interface
rendering and MLP inference.

Pose detection rate represents the proportion of frames
containing detected landmarks rather than landmark
localization accuracy.

### Integrated Application Testing

The integrated application was tested using both
webcam input and recorded exercise videos.

#### Recorded Video Testing

| Metric | Squat | Shoulder Press |
|---|---:|---:|
| Processed frames | 467 | 460 |
| Manual repetitions | 14 | 12 |
| Predicted repetitions | 14 | 11 |
| Pose detection rate | 95.93% | 100.00% |
| Processing FPS | 15.75 | 18.09 |
| Dataset label | Good Form | Good Form |
| MLP prediction | Good Form | Bad Form |

The recorded shoulder press was incorrectly classified
relative to its dataset label.

These recordings were used for development demonstrations
and do not replace the held-out testing results.

#### Webcam Testing

| Metric | Squat | Shoulder Press |
|---|---:|---:|
| Processed frames | 1,805 | 1,175 |
| Counted repetitions | 13 | 8 |
| Pose detection rate | 99.89% | 100.00% |
| Valid tracking rate | 47.70% | 77.62% |
| Processing FPS | 14.07 | 16.08 |

Webcam testing verified the functionality of live pose
detection, posture feedback, movement tracking, and
repetition counting.

The webcam sessions were not independently annotated
for classification or repetition counting accuracy.

### Software Testing

| Module | Passed Tests |
|---|---:|
| 2D joint angle calculation | 4 |
| 3D joint angle calculation | 6 |
| Movement analysis | 10 |
| Posture analysis | 7 |
| Posture classification | 11 |
| Repetition counting | 15 |
| **Total** | **53** |

The original suite contained 53 tests. The final suite also covers history
(16), live inference and compatibility (20), recorded summaries (6) and
webcam summaries (2). All **97 regression tests passed**. They check software
behavior and do not measure exercise assessment accuracy.

### Demo

[Watch the Formly Final Presentation and Demonstration](https://drive.google.com/file/d/1lLX2TaD-fcrYWLFT4HOddo7fMGiLEV46/view?usp=sharing)

Both clips are screen recordings of **webcam mode**. The recordings show
the application in use and are separate from the independent evaluation.
The screenshots capture intermediate states. The table uses the final
summary visible at the end of each recording.

| Final webcam summary | Bodyweight squat | Standing shoulder press |
|---|---:|---:|
| Repetitions counted by Formly | 11 | 13 |
| No warnings detected | 5 | 8 |
| With posture warnings | 5 | 5 |
| Uncertain | 1 | 0 |
| Pose detection rate | 100.00% | 100.00% |
| Valid tracking rate | 98.19% | 100.00% |
| Processing FPS | 18.23 | 17.82 |

These totals describe the counter's output. There is no independent
repetition-level annotation for these demonstrations. An entry without a
warning means only that the supported rules found no issue with the available
measurements. Neither frame coverage metric measures classification accuracy.

#### Bodyweight squat

![Formly at the bottom of a squat with six completed cycles](../images/Squat.png)

*Figure 20. Six repetitions had been counted. The live window showed Good Form
with a 35.4% Bad Form score. Five earlier repetitions carried warnings.*

[Watch the Bodyweight Squat Demonstration on Google Drive](https://drive.google.com/file/d/169Z9v3E8ukBU1doYIoe5npodiZ-sZQZi/view?usp=drive_link)

In the recording, the rolling label changes from Good Form to Bad
Form. The final summary shows 11 counted cycles, including one uncertain entry.

#### Standing shoulder press

![Formly at the starting position with seven completed presses](../images/Shoulder_Press.png)

*Figure 21. Seven presses had been counted. The live window showed Good Form
with a 44.3% Bad Form score. Five entries had no warning and two had warnings.*

[Watch the Standing Shoulder Press Demonstration on Google Drive](https://drive.google.com/file/d/13oqzQ4qdwx5b3DhbMaNauxmPggrBaI3v/view?usp=drive_link)

In the recording, the label changes from Good Form to Bad Form
and back. The counter finishes at 13. Neither webcam summary assigns an
overall form label.

The [presentation](../docs/index.html#demo) streams each demonstration from Google Drive.
Use **Open in Google Drive** if embedded playback is unavailable. Playback does not rerun the classifier.

## Discussion

### Strengths

- Formly integrates pose estimation, joint angle calculation,
  posture feedback, classification, and repetition counting
  into a single application.
- The system supports webcam input and recorded exercise videos.
- The lightweight MLP contains only 4,737 trainable parameters.
- NumPy inference eliminates the need to install TensorFlow
  for local application execution.
- The dataset includes multiple camera viewpoints and both
  Good Form and Bad Form recordings.
- Participant-identifier-based splitting and exact duplicate
  auditing were performed to reduce dataset leakage.
- The system achieved 91.86% squat repetition count agreement
  on the selected held-out recordings.
- All 97 final software tests passed.

### Limitations

- The session log has no independently measured per-repetition accuracy.
  A brief tracking error may trigger a warning, and missed cycles have
  no entry. Original classification and count metrics do not assess this feature.


- The dataset contains a limited number of participant
  identifiers.
- Duplicate recordings and conflicting classification labels
  affect dataset reliability.
- Participant identifiers do not guarantee actual participant
  independence.
- Exact duplicate detection cannot identify all possible
  near-duplicate recordings.
- The selected MLP achieved only 58.02% held-out testing
  accuracy.
- Fifteen bad-form testing recordings were incorrectly
  classified as good form.
- Classification performance varies across exercise types
  and camera viewpoints.
- MediaPipe world landmarks represent estimated rather than
  directly measured 3D coordinates.
- The MLP was trained using whole-video statistical features,
  while live classification uses rolling movement windows.
- Live rolling-window classification has not been independently
  evaluated.
- Exact feature parity between offline feature extraction and
  integrated application inference has not been established.
- Shoulder press repetition counting achieved only 41.10%
  count agreement on held-out recordings.
- Manual repetition counts were provided by one observer.
- Rule-based feedback evaluates selected joint angle conditions
  rather than comprehensive exercise technique.
- Processing performance depends on hardware, camera
  resolution, and interface rendering.

### Insights

#### 2D and 3D Feature Representations

The evaluated 3D models achieved higher validation
classification accuracy than their corresponding 2D models.

This suggests that estimated 3D joint relationships may
provide useful information for exercise posture classification.

However, the limited dataset and validation size prevent
strong conclusions about generalization.

#### Dataset Cleaning

Removing conflicting duplicate training recordings improved
the consistency of the training dataset.

However, duplicate removal did not consistently improve
classification accuracy.

This indicates that dataset cleaning is important for
evaluation reliability but does not necessarily guarantee
better predictive performance.

#### Exercise-Specific Performance

Squats achieved higher classification and repetition
counting performance than shoulder presses.

The substantial shoulder press undercount suggests that
the current movement stage thresholds require further
investigation.

#### Development and Testing Performance

Repetition count agreement decreased from 96.15% on
development recordings to 68.55% on held-out recordings.

This demonstrates the importance of evaluating the system
using recordings that were not used for threshold adjustment.

#### Real-Time Classification

Whole-video statistical features provide a summary of
movement throughout an exercise recording.

Applying the same model to shorter live movement windows
introduces a difference between training and application
conditions.

Therefore, live MLP predictions are presented as experimental
supplementary information rather than definitive posture
assessments.

#### Webcam prediction availability

This application update addresses idle frames and incomplete poses. It
does not change the trained model or the earlier independent evaluation.
The interface reports the state of the current window.

| State | Meaning |
|---|---|
| Waiting for exercise movement | Start in Standing or Starting, then begin the exercise. |
| Collecting movement data | Movement began but the window is still filling. |
| Insufficient movement data | Tracking or coverage is inadequate, or sampling is too sparse. |
| Good Form / Bad Form | The existing classifier scored an eligible window at its original 0.50 threshold. |

**Movement and freshness.** After the counter recognizes a stable start,
collection begins on a sampled departure with at least 10° of knee flexion
or increased shoulder elevation relative to the last sampled starting
position. This small change helps ignore boundary jitter. It is an
inference heuristic, not a new counting threshold. Up to half a second
of starting context is retained, along with holds, targets and returns.
Partial movements can qualify without completing a repetition.

The window expires after three seconds without another 10° change in
either direction, allowing brief pauses while limiting idle carryover.
A frame gap of at least one second, loss of the counter's starting state,
R or an exercise switch also clears the window. After a long hold, return
to the start and move again. Pose noise can mimic movement and very slow
movements can time out.

**Coverage.** The application targets 10 samples per second and skips missed
slots. It keeps at most 100 samples younger than ten seconds. To score:

- Both knees and hips for squats, or both elbows and shoulders for presses,
  must be available together on the current frame and on at least 50
  samples covering at least 80% of the window.
- Each of the other four angles must appear in at least half the samples.
  This preserves context for all 40 inputs while tolerating more gaps away
  from the exercise joints. The stricter simultaneous requirement limits
  reliance on one-sided measurements. Side views can lose eligibility.
- The first 50 samples take about five seconds at the target rate.
  Scores refresh approximately once per second while eligible. A loss of
  eligibility clears the displayed prediction immediately. Recovery requires
  a fresh score. The checks do not inspect either class probability.

These are engineering safeguards, not validated cutoffs. Webcam pose
estimation now uses unmirrored frames. Only the finished video and skeleton
are reflected, leaving anatomical labels intact. This can change pose
estimates, counts and warnings even with identical downstream rules.
The counter, feedback and history continue operating without an MLP score.

**Comparison with training.** Offline extraction samples frames before pose
estimation. The application estimates poses on every processed frame and
then samples angles. The webcam summarizes recent movement. Recorded mode
still summarizes the entire uninterrupted clip at the end. Both paths use
the original eight angles, five statistics, feature order, training medians,
scaler and class mapping. The live gate has no independently measured
classification accuracy.

**Supplementary replay check.** I used the first available cleaned training
clip for each exercise, form label and view combination (12 clips). Both
pipelines replayed 5,646 frames on the video clock. The comparison sampled
the displayed decision at one-second intervals including time zero.

| Display checks | Previous webcam path | Phase 11 |
|---|---:|---:|
| Good Form | 138 | 135 |
| Bad Form | 165 | 62 |
| Unavailable | 81 | 187 |
| Total | 384 | 384 |

All four side views remained unavailable under the new gate. The original
and refined orientations gave equal repetition totals on six clips and
equal status totals on two. Replaying identical landmark-derived inputs
through the counter and history reproduced the same entries. Mirroring
before pose estimation can change the underlying measurements. There were
no manual count references in this comparison. These training clips,
overlapping windows and changes in availability cannot demonstrate an
accuracy improvement.

#### Webcam session summary

Press **Q** or **Esc** to finish the exercise and review repetition totals,
warning categories, pose detection rate, valid tracking rate and processing
FPS. Press **Q** or **Esc** again to exit.

Formly explored full-session webcam classification and discontinued it
because aggregating an entire session could give an assessment inconsistent
with the live rolling window. Webcam mode now runs only the experimental
movement-aware rolling classifier. Both predicted labels remain visible
during exercise. Only uninterrupted recorded videos receive a final
full-video prediction and Bad-form score.

## Ethical Considerations

### Dataset Bias

The dataset contains a limited number of participant
identifiers and recording environments.

Its representation of different body types, mobility
levels, ages, and exercise experience has not been
established.

Consequently, the system may not perform consistently
across all users.

### Privacy

Exercise recordings may contain identifiable individuals
and private surroundings.

The original dataset videos, individual extracted feature
records, and detailed participant-level evaluation records
are not redistributed through the project repository.

Webcam processing is performed locally. Screenshots are
saved locally when requested by the user.

Any publicly shared screenshots or demonstration recordings
should be reviewed for identifiable people and private
information before publication.

### Exercise Safety

Incorrect posture classification may provide misleading
feedback.

The selected model incorrectly classified several bad-form
recordings as good form, demonstrating that its predictions
cannot be treated as reliable exercise safety assessments.

Formly is intended as an academic prototype and supplementary
exercise monitoring tool.

It is not intended to replace professional exercise
instruction, medical advice, or individualized assessment.

### Potential Misuse

Human pose estimation technologies may be repurposed for
unauthorized monitoring or surveillance.

Formly is designed for voluntary exercise monitoring and
should not be used to record or analyze individuals without
appropriate consent.

### Dataset Attribution

The dataset used in this project is distributed under the
Creative Commons Attribution 4.0 International license.

**Dataset:** A Multi-View Raw Video Dataset of Seven Fitness
Exercises with Good/Bad Form Labels, Version 3.

**Contributors:** Duddela Sai Prashanth, Priya Kamath,
Rakshith Bhandary, S Ashlesh Pai, Pratham PN, Advith P,
and Abhishek Mashetty.

**Source:**
https://data.mendeley.com/datasets/kgbb3yn47p/3

**DOI:**
https://doi.org/10.17632/kgbb3yn47p.3

**License:**
https://creativecommons.org/licenses/by/4.0/

Dataset modifications include exercise selection,
participant-identifier-based splitting, duplicate exclusion,
frame extraction, joint angle calculation, statistical
feature extraction, and visualization overlays.

Figures containing dataset recordings are derived from
the original dataset with frame extraction and, where
applicable, pose landmark and joint angle overlays.

## Conclusion

Formly demonstrates the integration of computer vision,
joint angle analysis, lightweight posture classification,
and automatic repetition counting for bodyweight squats
and standing dumbbell shoulder presses.

The system successfully processes webcam input and
recorded exercise videos using a pre-trained MediaPipe
Pose Landmarker and a separately trained MLP.

Among the eight evaluated model configurations, the
Cleaned 3D MLP achieved the highest validation F1-score
of 62.50%. Its held-out testing accuracy was 58.02%,
with an F1-score of 59.52%.

The repetition counting component achieved an overall
count agreement of 68.55%, with stronger performance
for squats at 91.86% compared with shoulder presses
at 41.10%.

The headless repetition counting pipeline achieved an
average processing speed of 32.26 FPS, demonstrating
the feasibility of camera-based movement processing
on the development hardware.

Although the project achieved its primary implementation
objectives, the evaluation identified limitations in
classification generalization, live posture assessment,
and shoulder press repetition counting.

Future improvements include:

1. Expanding the dataset with more diverse and consistently
   labeled exercise recordings.
2. Improving exercise-specific movement stage detection,
   particularly for shoulder presses.
3. Investigating temporal classification models and
   independently evaluating shorter live movement windows.

## Installation

### Prerequisites

- Python 3.13
- Git
- Webcam for live exercise monitoring
- Internet connection for dependency installation and downloading the MediaPipe pose model

The application was developed and tested using Python 3.13.7 on Windows.

The following installation commands are intended for Windows PowerShell.

### 1. Clone the Repository

```powershell
git clone https://github.com/Kris2103/student-csc173-repository.git
cd student-csc173-repository/final-project
```

### 2. Create a Virtual Environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

The virtual environment isolates the project's dependencies from the system Python installation and other Python projects.

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

**requirements.txt:**

```text
absl-py==2.5.1
certifi==2026.11.20
cffi==2.1.1
contourpy==1.4.0
cycler==0.12.1
flatbuffers==25.12.19
fonttools==4.69.1
kiwisolver==1.5.1
matplotlib==3.11.2
mediapipe==1.3.0
numpy==2.5.5
opencv-contrib-python==5.1.0.95
packaging==26.4
pillow==13.0.0
pycparser==3.12
pyparsing==3.3.3
python-dateutil==4.0.0
sounddevice==0.5.6
tzdata==2026.6
```

Use the repository's actual [requirements.txt](requirements.txt) when installing dependencies.

### 4. Download Model Weights

The trained MLP files are included in the `models/` directory.

The pretrained MediaPipe Pose Landmarker model must be downloaded separately.

```powershell
New-Item -ItemType Directory -Force .\models

Invoke-WebRequest `
    -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" `
    -OutFile ".\models\pose_landmarker_lite.task"
```

The expected model files are:

| File | Description |
|------|-------------|
| `pose_landmarker_lite.task` | Pretrained MediaPipe pose estimation model |
| `formly_mlp_final.keras` | Trained Keras classification model |
| `formly_mlp_final.npz` | NumPy inference parameters |
| `model_metadata.json` | Model configuration and evaluation results |

TensorFlow is required for model training in Google Colab but is not required for local application inference.

The application uses the exported NumPy inference parameters to perform posture classification locally.

### 5. Run the Application

#### Webcam Mode

Run bodyweight squat monitoring using the webcam:

```powershell
python main.py --exercise squat
```

Squat is the default exercise, so the following command also works:

```powershell
python main.py
```

Run standing shoulder press monitoring using the webcam:

```powershell
python main.py --exercise shoulder
```

Select another camera if multiple cameras are available:

```powershell
python main.py --camera 1
```

The webcam mode provides live body landmark visualization, joint angle measurements, rule-based posture feedback, experimental movement-aware MLP classification, and automatic repetition counting.

The application also maintains a history of completed repetitions and their associated rule-based posture warning categories during the current session.

Press `Q` or `Esc` to finish webcam capture and display the session summary. Press `Q` or `Esc` again to close the summary.

#### Recorded Video Mode

Analyze a squat recording:

```powershell
python main.py --exercise squat --video "path/to/video.mp4"
```

Analyze a shoulder press recording:

```powershell
python main.py --exercise shoulder --video "path/to/video.mp4"
```

Replace `path/to/video.mp4` with the actual path of an existing video file.

The recorded video mode provides body landmark visualization, joint angle analysis, rule-based posture feedback, and automatic repetition counting during playback.

Allow the recorded video to finish naturally to obtain the whole-video MLP classification in the session summary.

The recorded video summary includes repetition counts, posture warning categories, pose detection rate, valid tracking rate, processing performance, and the whole-video MLP classification result when available.

Press `Q` or `Esc` to close the summary.

### 6. Keyboard Controls

| Key | Function |
|-----|----------|
| `1` | Select bodyweight squat |
| `2` | Select standing shoulder press |
| `R` | Reset the current session, repetition history, and movement tracking |
| `S` | Start a five-second screenshot countdown |
| `Q` or `Esc` | Finish webcam capture and display the summary, stop recorded playback early, or close an open summary |

Exercise switching is available in webcam mode only.

Screenshots are saved in the local `images/` directory.

Session summaries and repetition histories are maintained during application execution and are not permanently stored in a database.

### 7. Run Unit Tests

Run the regression test suite from the `final-project/` directory:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

The final regression suite contains 97 tests covering joint angle calculation, movement analysis, posture analysis, posture classification, repetition counting, repetition history, live inference, recorded video summaries, and webcam summaries.

All 97 regression tests passed during final software verification.

These tests evaluate software behavior and implementation correctness rather than exercise posture classification or repetition detection accuracy.

### Project Structure

The following structure shows the main files and directories associated with the Formly final project.

```text
student-csc173-repository/
|
|-- docs/
|   |-- GitHub Pages presentation files
|
|-- final-project/
    |
    |-- main.py
    |-- README.md
    |-- requirements.txt
    |-- .gitignore
    |
    |-- src/
    |   |-- dataset_preparation.py
    |   |-- dataset_split.py
    |   |-- pose_detector.py
    |   |-- angle_calculator.py
    |   |-- angle_calculator_3d.py
    |   |-- feature_extraction.py
    |   |-- feature_extraction_3d.py
    |   |-- posture_analyzer.py
    |   |-- movement_analyzer.py
    |   |-- repetition_counter.py
    |   |-- repetition_history.py
    |   |-- live_inference.py
    |   |-- posture_classifier.py
    |
    |-- models/
    |   |-- README.md
    |   |-- formly_mlp_final.keras
    |   |-- formly_mlp_final.npz
    |   |-- model_metadata.json
    |
    |-- notebooks/
    |   |-- Formly_MLP_Training.ipynb
    |   |-- Formly_MLP_Training.html
    |
    |-- results/
    |   |-- figures/
    |   |-- Aggregate evaluation CSV files
    |
    |-- tests/
    |
    |-- images/
```

The original dataset, downloaded MediaPipe model, virtual environment, and individual feature records are retained locally and excluded from version control.

The trained MLP model and its NumPy inference parameters are included in the repository, allowing the application to run without retraining the classifier.

Full training and evaluation reproduction requires the original dataset, locally extracted features, duplicate exclusions, and manual repetition count references.

The complete model training workflow is available in the [Formly MLP Training Notebook](notebooks/Formly_MLP_Training.ipynb).

An HTML version of the training notebook is also available in [Formly_MLP_Training.html](notebooks/Formly_MLP_Training.html).

## References

[1] S. P. Kumaresan and W. I. W. W. N. Asmawi,
"Real-Time Posture Monitoring for Effective Exercise
Using MediaPipe Python," *Journal of Informatics and
Web Engineering*, 2026.
https://doi.org/10.33093/jiwe.2026.5.1.15

[2] V. Bazarevsky et al., "BlazePose: On-device
Real-time Body Pose Tracking," arXiv, 2020.
https://doi.org/10.48550/arxiv.2006.10204

[3] D. S. Prashanth et al., "A Multi-View Raw Video
Dataset of Seven Fitness Exercises with Good/Bad Form
Labels," Mendeley Data, Version 3, 2026.
https://doi.org/10.17632/kgbb3yn47p.3

[4] Google, "MediaPipe Pose Landmarker."
https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

[5] OpenCV, "OpenCV-Python Tutorials."
https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html

## GitHub Pages

[View Formly Presentation — GitHub Pages](https://kris2103.github.io/student-csc173-repository/)

[View Formly README — GitHub Pages](https://kris2103.github.io/student-csc173-repository/readme/)
