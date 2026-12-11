# Reconstruction Accuracy & Limitations

JewelFit uses a local GNM Head v3 model as its primary personalized geometry
template. MediaPipe Face Landmarker supplies 478 face landmarks and a coarse
head-yaw prior. It does not provide anatomical ear landmarks.

## Measured local baseline

The existing three-view consented sample was used to measure the current
pipeline:

- Aggregate landmark fit RMSE: 3.0584 mm.
- Per-view RMSE: 2.4029 mm, 4.0147 mm, 2.4840 mm.
- Capture profile: legacy three-view, explicitly low confidence.

This is a baseline for one existing sample, not a claim of exact replication for
every customer.

## Known limitations

- A 3-view capture is retained for compatibility but is not a full-confidence
  reconstruction.
- The full 9-view workflow requires front, left/right 45 degrees, left/right
  profiles, left/right ear close-ups, nose close-up, and neck/upper-chest.
- Camera intrinsics are not estimated from browser metadata.
- Ear close-ups require manual confirmation; the manual annotation interface
  is authoritative in this phase.
- GNM geometry is personalized by a shared identity fit, but unseen anatomy
  is not fabricated.
- Neck and upper-chest geometry remains uncertain unless the captured
  upper-chest view can supply a measured surface.
- Hair is represented by a sampled-color, sampled-length cap. Hair volume and
  hidden strands are uncertain.
- Visual before/after comparisons require a shared consented test capture and
  a renderer; no exact-replicas score is asserted without that evidence.
