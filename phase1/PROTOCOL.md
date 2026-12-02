# Evaluation Protocol (Phase 1)

## 1. Dataset and split
- Dataset: MOT17 (train sequences only, because the test set has no ground truth).
- Images and ground truth are read from the FRCNN copy of each sequence
  (folder_suffix in split.json); they are identical across the DPM/FRCNN/SDP copies.
- We do NOT use the provided det.txt files; detections come from our own YOLO.
- Validation (used to compare trackers and choose settings): MOT17-02, 04, 10, 11
- Held-out (final test, run once only, no tuning): MOT17-05, 09, 13
- Hard sequences (analysed separately): the top 3 sequences by % of heavily
  occluded pedestrian boxes (visibility < 0.5): MOT17-02, 05, 09
- The split is by whole sequence, never by frames, to avoid leakage.
- The split is fixed in split.json. Nobody changes it.
- No training is done: the detector (YOLO) is pretrained. So there is no train
  split; validation is for choosing settings and held-out is for the final result.

## 2. What is evaluated
- Class: pedestrian only (class = 1 in gt.txt), using only rows where flag == 1.
- Other classes (cars, bicycles, static persons, distractors, reflections)
  are ignored in evaluation.
- YOLO class used: "person" (COCO class 0).

## 3. Matching rule
- A prediction matches a ground-truth box when IoU >= 0.5.

## 4. Metrics
- Detection: mAP@0.5 (and mAP@0.5:0.95), computed per sequence and overall.
- Tracking (TrackEval): HOTA, IDF1, MOTA, ID switches.
- Speed: FPS, measured on the same hardware (Colab GPU) for all configurations.
- All metrics are reported separately for: validation set, held-out set,
  and hard sequences.

## 5. Occlusion handling
- Occluded people stay in the ground truth (they are not removed).
  The tracker should keep the same ID when the person reappears.
- We use the visibility value in gt.txt: visibility < 0.5 = heavily occluded.
- We report: (a) results on all boxes, and (b) the number of ID switches
  and missed tracks in the hard sequences (MOT17-02 is the most occluded).
- A person who leaves the frame and comes back may get a new ID.
  This counts as an error in IDF1/ID switches; we document it, not hide it.

## 6. Frame rate, resolution and camera
- Sequences differ: 30 FPS (02, 04, 09, 10, 11), 25 FPS (13), 14 FPS (05).
  MOT17-05 is 640x480; the rest are 1920x1080.
- The camera moves in MOT17-05, 10, 11 and 13 (static in 02, 04, 09).
- We do not resize or resample videos. We report results per sequence.

## 7. File format
- Tracker output (MOT format): frame, id, x, y, w, h, conf, -1, -1, -1
- Frames start at 1. x, y is the top-left corner, in pixels.
- One txt file per sequence, named after it (e.g. MOT17-02.txt).

## 8. Rules for fair comparison
- All tracker configurations use the same detector outputs and the same
  confidence threshold unless that is the thing being compared.
- Settings are chosen on validation only.
- The chosen setting is run on held-out once, and that number goes in the report.
