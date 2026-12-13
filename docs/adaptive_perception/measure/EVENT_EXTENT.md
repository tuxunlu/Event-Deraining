# Event-extent check (2026-12-13)

Question left by the resolution test (LOCALISATION.md): is the box-quality loss a detector fault or a labelling
convention?  For every matched detection (conf >= 0.3, IoU >= 0.5), both boxes are compared with where the events of
the label's own 50 ms window actually lie.

Script: `adaptive_perception/hosts/event_extent.py` (CPU, Slurm jobs 8918653-57).  Results:
`host_runs/measure/loc/ext_<run>.json`.

## Method

- Event box: background-subtracted counts (ring median) around GT ∪ det ∪ control, other labelled objects masked,
  5-95% weighted quantiles in x and y.  98-99% of hits carry enough events (mass >= 10) to be scored.
- d = IoU(GT, E) - IoU(det, E): > 0 means the label follows the events and the detector does not.
- Control: the detection reflected through the GT box (same error size, direction unrelated to the events).
  - sens = IoU(GT, E) - IoU(reflected, E): can the event box see an error of the detector's size at all?
  - toward = IoU(det, E) - IoU(reflected, E): equals sens when the detector's errors are fully event-consistent,
    0 when they are as event-blind as a random-direction error.
- Intervals: per-sequence bootstrap of the mean, 95%.

## Results (test splits, means)

| Run | group | n | sens | toward | d |
|---|---|---|---|---|---|
| eTraM TESPEC 320x180 | all hits | 177,718 | +0.059 [+0.048, +0.068] | +0.065 | -0.006 [-0.016, +0.001] |
| | loose hits (IoU < 0.75) | 70,503 | +0.095 | +0.097 | -0.002 [-0.014, +0.011] |
| | small < 24 px | 91,705 | +0.066 | +0.060 | +0.006 [-0.003, +0.016] |
| | small pedestrian | 51,869 | +0.057 | +0.050 | +0.007 [-0.008, +0.021] |
| eTraM TESPEC 640x360 | all hits | 181,518 | +0.052 | +0.056 | -0.004 [-0.014, +0.004] |
| | small < 24 px (320x180 units) | 94,907 | +0.059 | +0.051 | +0.008 [-0.003, +0.018] |
| eTraM RVT-B LSTM | all hits | 172,027 | +0.057 | +0.058 | -0.000 [-0.012, +0.009] |
| | small < 24 px | 87,719 | +0.064 | +0.051 | +0.013 [+0.002, +0.023] |
| 1 Mpx TESPEC | all hits | 273,548 | +0.014 [+0.012, +0.016] | +0.007 | +0.007 [+0.004, +0.010] |
| | small car (< 32 px) | 40,196 | +0.022 | +0.022 | +0.001 [-0.004, +0.005] |
| | small pedestrian | 45,183 | +0.014 | -0.002 | +0.016 [+0.008, +0.024] |
| 1 Mpx RVT-B | all hits | 264,568 | +0.014 | +0.005 | +0.008 [+0.005, +0.011] |
| | small car | 38,437 | +0.022 | +0.022 | +0.000 [-0.004, +0.004] |
| | small pedestrian | 41,911 | +0.014 | -0.007 | +0.021 [+0.012, +0.028] |

## Reading

- **eTraM: the box loss is not visible in the events.** The instrument resolves errors of the detector's size
  (sens +0.05-0.10, intervals clear of 0), yet detector boxes fit the 50 ms events as well as the labels do
  (toward ≈ sens, d ≈ 0) on both detectors, at both input resolutions, for small objects and pedestrians.
  Where the detector differs from the label, it differs along what the events leave undetermined.  The +19 mAP held
  by small-object box quality is therefore not recoverable from the label window's events: it is label
  convention / extent the events do not show, not a detector fault an event model could fix.
- **1 Mpx: the instrument is weak** (sens +0.014, moving camera, cluttered background), so only directions are read.
  Cars: event-consistent as on eTraM.  **Pedestrians are the exception:** their box errors are as event-blind as a
  random-direction error (toward ≈ 0) and the label beats the detector (d +0.016 to +0.021, CIs above 0).  This is
  the one place where the events contradict the detector, i.e. a detector fault (pedestrian snap oracle +12.3 mAP on
  1 Mpx TESPEC).  The size of that effect in IoU units is small and its mAP worth is not measured here.
- Pretraining helps a little on eTraM: TESPEC small boxes d +0.006 (n.s.) vs RVT-B +0.013 (CI above 0).
- Limits: one 50 ms window per label; the event box is a 5-95% quantile box, larger and smaller extents unexplored;
  labels drawn from other cues (e.g. full-body extent of a partly moving pedestrian) are counted as "not event-visible".
