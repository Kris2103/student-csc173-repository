# Formly · Slide-by-slide script

Slides 01–21 cover the research. Advance one view at a time. Slides 22 and 23 have separate voice-overs for the saved clips. Italics are recording cues.

## Slide 01 · Overview

Good day. My project is Formly. It uses a single camera to track bodyweight squats and standing dumbbell shoulder presses. The screen shows how the joints move, which repetitions count and what the system can tell us about form.

## Slide 02 · Introduction

When I exercise alone, I can count my squats, but it’s harder to watch both knees. That led to three questions. What are the joints doing now? Did I complete a movement cycle? And does the whole video resemble examples labeled good or bad form?

## Slide 03 · Related work

Kumaresan and Asmawi used MediaPipe for real-time exercise monitoring. BlazePose, by Bazarevsky and colleagues, explains how a lightweight model can track the body on a device. These studies helped me decide to start with an existing pose estimator. For the form classification problem, I used recordings from Prashanth and colleagues because they include labels and multiple camera views.

## Slide 04 · Dataset · Participants and recordings

I selected three hundred videos from the larger dataset. Half show squats and half show presses. There are equal numbers of good and bad form labels overall, with front, side and diagonal views.

I divided the twenty-five participant identifiers into separate groups. This reduces the chance that the classifier recognizes someone it has already seen. Each identifier belongs to only one group.

## Slide 05 · Dataset · Checking for duplicates

Different identifiers can still point to identical recordings. I compared digital fingerprints of the files and found eight duplicate groups. Six had conflicting labels.

I removed ten training recordings and three test copies. That left 158 videos for learning, 48 for comparing models and 81 for the final test. This check can still miss slightly edited copies.

## Slide 06 · Methodology · From video to joint angles

OpenCV reads the video frame by frame. Pretrained MediaPipe locates landmarks such as the hip, knee and ankle. I used that existing model because the labels I had were for exercise quality. That’s where I focused training.

## Slide 07 · Methodology · From 2D to 3D

Imagine two lines meeting at the knee, one going to the hip and the other to the ankle. Initially I measured their angle on the camera image using horizontal and vertical coordinates, x and y. If the leg moves toward the camera, that flat image can make the bend look different.

On the right, I’ve added a third coordinate, z. MediaPipe’s world landmarks estimate how far the points extend in depth. This lets us describe the bend in space, although the camera still has to estimate that depth.

## Slide 08 · Methodology · Three paths from the same angles

The angles feed three independent paths. The classifier summarizes movement over time. Rules check individual frames for issues like uneven elbows. The counter tracks stages, such as standing, bottom and standing again.

Formly collects warnings across the movement and saves one entry when the counter confirms a cycle. A warning takes priority over missing measurements. With missing measurements and no warning, the status is uncertain. The classifier decides neither the count nor the status.

## Slide 09 · Methodology · Inside the classifier

Both knees, hips, elbows and shoulders give us eight angles. For each, I calculate the minimum, maximum, average, standard deviation and range. That gives forty inputs. A multilayer perceptron, or MLP, combines them through two hidden layers of sixty-four and thirty-two units to predict a video label.

## Slide 10 · Model training · Choosing the model

I trained eight versions in Google Colab. Look at the two cleaned rows. Switching from image angles to spatial angles raised both validation accuracy and F1 from 58.33 to 62.50 percent. That’s a gain of about 4.17 percentage points on the same validation clips.

Original 3D had the highest accuracy at 64.58 percent. I chose cleaned 3D because it used the audited training data and had the highest validation F1. F1 balances how often a bad-form prediction is right with how many bad examples the classifier catches.

## Slide 11 · Model training · Eight experiments

Each row tests a different idea. I started with angles in the flat image. The second run used fewer units. The third added dropout, which temporarily switches off units during training. The fourth used separate exercise models. The fifth added joint coverage and left-right differences. For the sixth I included depth. The last two repeated the 2D and 3D comparison after cleaning.

## Slide 12 · Model training · Reading the curves

For the selected model, I filled missing values using training medians and put features on a common scale. I used the training medians and scale again when making predictions. The left graph shows how often predictions were correct. The right graph shows loss, a measure of prediction error. I kept epoch seventeen because validation loss was lowest there. Training continued for ten more passes without improving that result.

## Slide 13 · Results · Reading the confusion matrix

The selected 3D model got thirty of forty-eight validation videos right. On the held-out set, it got forty-seven of eighty-one right, or 58.02 percent. Always choosing good form would score just over fifty percent. That leaves a modest improvement.

Look at the bottom row of the test matrix. Of forty bad examples, the model caught twenty-five and missed fifteen. It also flagged nineteen good examples. That explains why a good prediction alone cannot establish safety.

## Slide 14 · Results · Precision, recall and F1

Precision asks how many of the forty-four bad-form predictions were correct. Recall starts with the forty actual bad examples and asks how many were found. The same twenty-five correct predictions appear in both calculations, but the denominators differ. Precision was 56.82 percent and recall was 62.50 percent. Their combined F1 score was 59.52 percent.

## Slide 15 · Results · Counting repetitions

For counting, two development clips gave about ninety-six percent agreement. On twelve separate test clips, I compared the counter with manual totals. Agreement dropped to about sixty-nine percent. The average absolute error was just over four repetitions per video. Only one count matched exactly. Squats reached about ninety-two percent agreement, while presses reached forty-one percent. These percentages compare totals. They can’t tell us whether each repetition was detected at the right moment.

## Slide 16 · Results · System performance

The system detected a pose in almost ninety-seven percent of frames, yet it missed many presses. Finding landmarks is only the first step. The speed of about thirty-two frames per second also excludes drawing the interface and running the classifier. In separate webcam checks, I observed about fourteen to sixteen frames per second. All ninety-seven software tests passed, including checks of the live window, history and summaries. Those tests check program behavior.

## Slide 17 · Final application features · Reading a squat

Here the counter shows six, and I’m already at the bottom of another squat. The live model says Good Form. Look at the history below. Five of the six completed squats had a warning. Those displays answer different questions. A warning can come from a brief difference between knee angles earlier in a repetition, while the model summarizes several seconds of movement.

## Slide 18 · Final application features · Webcam and recorded files

The press screenshot shows seven completed cycles. The live classifier waits for movement and enough joint measurements. It uses up to a hundred samples from the most recent ten seconds. If I stop moving, the old prediction clears.

When I finish, the summary stays on screen so I can review the counts and tracking rates. If I supply a recorded exercise file to Python instead, the model gives one label after uninterrupted playback. The two clips I’ll show later are recordings of webcam sessions.

## Slide 19 · Discussion and limitations

Depth helped on validation, but the comparison doesn’t establish statistical superiority. Side-view test accuracy was still only fifty-two percent.

The counter recorded thirty of seventy-three presses in aggregate. A press needs stable elbow and shoulder measurements together. Missed transitions might explain the shortfall, but I’d need to inspect them individually to know.

Training used entire videos. A live window might capture only part of a movement. I explored a second webcam prediction across the whole session, but it could disagree with the live window, so I removed it. The new checks control when a score appears. I haven’t established that they improve classification accuracy, and individual warning labels still need independent evaluation.

## Slide 20 · Ethical considerations

Because this system records identifiable movement, I would ask permission before recording and keep saved images private. I also want to be careful with the word good. It describes a dataset label. A prediction or a rule-based cue cannot replace an instructor’s judgment or a medical assessment.

## Slide 21 · Conclusion and future work

Formly makes joint movements visible and records warnings separately from completed repetitions. Counting worked better for squats than presses. I would review missed transitions, check the labels and evaluate live windows separately. I’ll finish with two recordings. Watch how the counter, feedback and rolling prediction can change independently.

## Slide 22 · Recorded demonstration · Bodyweight squat

*Play Squat Demo Video.mp4. Narrate over the clip. Pause on the summary if needed.*

**0:00–0:12** · As I lower myself, the knee angles decrease. Watch the stage change to Bottom. The count increases when I stand again.

**0:12–0:24** · At four completed squats, the model shows Good Form, but the history already includes knee imbalance warnings. Each row keeps what happened during that cycle.

**0:24–end** · The live label now reads Bad Form. Formly counted eleven squats. Five had no warning, five had warnings, and one was uncertain.

## Slide 23 · Recorded demonstration · Standing shoulder press

*Play Shoulder press Demo Video.mp4. Keep the final summary visible for the closing line.*

**0:00–0:12** · Here I’m raising both arms from shoulder height and returning. Formly checks the elbow and shoulder angles together to recognize each stage of the press.

**0:12–0:24** · With five presses counted, the live window shows Good Form. As I continue, the history keeps earlier warnings even when the current feedback changes.

**0:24–0:36** · The model now shows Bad Form. Watch the label as the window moves forward. It returns to Good Form, while the repetition count keeps increasing.

**0:36–end** · Formly counted thirteen presses. Eight had no warning, five had warnings, and none were uncertain.

*After playback, close the player and advance.*

## Slide 24 · Resources and references

The project report, training notebook and dataset references are available here. These demonstrations show what the application recorded. A repetition without a warning still isn’t a guarantee of correct technique. Thank you.
