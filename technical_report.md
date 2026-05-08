# Technical Report
## Multi-Object Detection and Persistent ID Tracking in Public Sports/Event Footage

---

### 1. Model / Detector Used

**YOLOv8n (You Only Look Once v8 — Nano variant)**  
Framework: Ultralytics | Backbone: CSPDarknet with C2f modules | Trained on: COCO (80 classes)

YOLOv8 was selected as the primary detector because it delivers real-time inference with strong person-detection accuracy. The `nano` variant was chosen as the default to ensure the pipeline runs on CPU without requiring a GPU, while still achieving ~5–15 fps on typical hardware. For higher accuracy (smaller or faster-moving subjects), the same code accepts `yolov8s`, `yolov8m`, or `yolov8l` with a single CLI flag change.

A fallback **OpenCV HOG + SVM** person detector is included so the pipeline remains functional even without the `ultralytics` package installed.

---

### 2. Tracking Algorithm Used

**Custom IoU-Based Greedy Multi-Object Tracker** (ByteTrack-inspired)

The tracker operates as follows on every frame:

1. **IoU Matrix** — compute pairwise Intersection-over-Union between all existing track bounding boxes and all new detections.
2. **Greedy Assignment** — iterate pairs in descending IoU order; match each track to the highest-overlap detection above `iou_threshold` (default 0.30). Each track and detection can be matched at most once.
3. **Unmatched Tracks** — increment their miss counter. If misses exceed `max_age` (default 30 frames), the track is deleted.
4. **Unmatched Detections** — spawn a new Track with the next available integer ID (never reused).

No external tracking library is required. The entire tracker is ~80 lines of pure Python + NumPy.

---

### 3. Why This Combination Was Selected

| Criterion | Reasoning |
|---|---|
| **Zero extra dependencies** | IoU tracker needs only NumPy; no Deep SORT, SORT, or BoT-SORT library required. |
| **CPU-friendly** | YOLOv8n + IoU runs at 5–15 fps on a modern CPU, making it accessible without a GPU. |
| **Interpretable** | Two hyperparameters (`iou_threshold`, `max_age`) are easy to tune and understand. |
| **Modular** | Swapping the detector or tracker is a one-class change; the pipeline interface is the same. |
| **Proven on sports footage** | IoU matching works well when subjects are visible most of the time (as in broadcast sports), since boxes move smoothly between frames. |

---

### 4. How ID Consistency Is Maintained

- **Memory window (`max_age`):** A track is not immediately deleted when the detector misses it (e.g., occlusion, motion blur). It survives for up to `max_age` consecutive unmatched frames. If the subject reappears within that window, the same ID is reused.
- **Greedy highest-IoU first:** By processing the highest-overlap pairs first, the algorithm naturally prevents lower-confidence mis-matches from stealing an ID from a closer, more correct match.
- **Unique, non-reusable IDs:** IDs are assigned with a monotonically increasing counter. Once deleted, an ID is never reassigned, so even if the same physical subject gets a new ID after a long disappearance, confusion with other active tracks is impossible.
- **Centroid trail:** Each track records a history of its centroid positions, providing visual continuity across frames even when the box briefly changes shape.

---

### 5. Challenges Faced

| Challenge | Impact | Mitigation |
|---|---|---|
| **Partial occlusion** (e.g., players shielding each other) | Bounding box shrinks; IoU with expected position drops | `max_age=30` keeps the track alive; box re-locks when subject emerges |
| **Camera pan / zoom** | All boxes shift simultaneously | IoU matching is relative; all tracks shift together, so relative IoU remains high |
| **Similar appearance** (same jersey colours) | Detector boxes overlap at crossing points | Greedy assignment by IoU position rather than appearance still resolves most cases |
| **Motion blur on fast kicks/sprints** | Detector misses frame | Same `max_age` memory window bridges the gap |
| **Variable frame rate** | Output fps could differ from source | Output fps is computed from source fps ÷ (skip_frames+1) to stay consistent |

---

### 6. Failure Cases Observed

- **Long full occlusion (> 1 second / > 30 frames):** A subject hidden behind a dense crowd for more than `max_age` frames will receive a new ID upon reappearing. This is the most common failure mode in dense sports scenes.
- **ID swap at close crossing:** When two subjects of similar size walk directly through each other, the greedy IoU matcher may assign IDs to the wrong exiting subject. This is a known limitation of appearance-free trackers.
- **Small/distant subjects:** YOLOv8n may miss subjects far from the camera (e.g., players at the far end of a pitch). Using `yolov8m` reduces this.

---

### 7. Possible Improvements

- **Re-ID embedding (Deep SORT / StrongSORT):** Add a lightweight appearance descriptor (e.g., OSNet) to resolve crossings and long-occlusion re-identification. This would eliminate most ID swaps.
- **Kalman Filter prediction:** Predict where each track *should* be in the next frame even before the detector fires, improving matching under fast motion.
- **Optical flow assist:** Use Lucas-Kanade optical flow to propagate bounding boxes on frames where the detector is skipped, enabling higher skip rates without ID loss.
- **Team/role clustering:** K-means on jersey colour histograms inside each bounding box to assign team labels, enabling team-level analytics.
- **ByteTrack high/low confidence split:** Process high-confidence detections first, then use low-confidence detections to recover lost tracks — a key ByteTrack innovation that would improve recall in crowded scenes.

---

*Image of all the output*
![alt text](<Screenshot 2026-05-08 173533.png>)
![alt text](<Screenshot 2026-05-08 173500.png>)
![alt text](<Screenshot 2026-05-08 173434.png>)
![alt text](<Screenshot 2026-05-08 173410.png>)
![alt text](<Screenshot 2026-05-08 173347.png>)
![alt text](<Screenshot 2026-05-08 172411.png>)
![alt text](<Screenshot 2026-05-08 172315.png>)
![alt text](<Screenshot 2026-05-08 172247.png>)


*End of Technical Report*