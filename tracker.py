"""
Multi-Object Detection and Persistent ID Tracking Pipeline
===========================================================
Uses YOLOv8 for detection + ByteTrack-style IoU tracking for persistent IDs.
Author: Assignment Submission
"""

import cv2
import numpy as np
import argparse
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

# ─── Try importing ultralytics (YOLOv8) ────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARNING] ultralytics not installed. Using OpenCV HOG fallback detector.")


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Track:
    """Represents a single tracked subject with persistent ID."""
    track_id: int
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    confidence: float
    class_name: str
    age: int = 0                       # frames since first detected
    hits: int = 1                      # total detections matched
    misses: int = 0                    # consecutive frames without match
    history: List[Tuple[int,int]] = field(default_factory=list)  # centroid trail

    @property
    def centroid(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


# ══════════════════════════════════════════════════════════════════════════════
#  IoU TRACKER  (ByteTrack-inspired, no external dependency)
# ══════════════════════════════════════════════════════════════════════════════

class IoUTracker:
    """
    Simple but robust IoU-based multi-object tracker.

    Algorithm
    ---------
    1. For each new frame, compute IoU between every existing track and every
       new detection.
    2. Greedy assignment: match highest-IoU pairs first (above threshold).
    3. Unmatched tracks → increment miss counter; remove if misses > max_age.
    4. Unmatched detections → create new Track with next available ID.

    This gives stable IDs across occlusions (configurable max_age acts as a
    "memory" window so briefly-hidden subjects keep their ID).
    """

    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_age: int = 30,
        min_hits: int = 1,
    ):
        self.iou_threshold = iou_threshold
        self.max_age = max_age          # frames a track survives without match
        self.min_hits = min_hits        # min hits before track is "confirmed"
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1
        self._color_map: Dict[int, Tuple[int,int,int]] = {}

    # ── public ────────────────────────────────────────────────────────────────

    def update(
        self,
        detections: List[Tuple[int,int,int,int,float,str]],
    ) -> List[Track]:
        """
        Parameters
        ----------
        detections : list of (x1, y1, x2, y2, confidence, class_name)

        Returns
        -------
        List of active confirmed Track objects.
        """
        # ── age all existing tracks ──────────────────────────────────────────
        for t in self.tracks.values():
            t.age += 1

        if not detections:
            self._cull_old_tracks()
            return self._confirmed_tracks()

        det_boxes = [d[:4] for d in detections]
        track_ids = list(self.tracks.keys())
        track_boxes = [self.tracks[tid].bbox for tid in track_ids]

        # ── IoU matrix ──────────────────────────────────────────────────────
        iou_matrix = self._compute_iou_matrix(track_boxes, det_boxes)

        matched_tracks = set()
        matched_dets   = set()

        # Greedy match by descending IoU
        if iou_matrix.size > 0:
            flat_order = np.argsort(-iou_matrix.ravel())
            for idx in flat_order:
                ti = idx // len(det_boxes)
                di = idx  % len(det_boxes)
                if iou_matrix[ti, di] < self.iou_threshold:
                    break
                if ti in matched_tracks or di in matched_dets:
                    continue
                # update existing track
                tid = track_ids[ti]
                det = detections[di]
                t = self.tracks[tid]
                t.bbox       = det[:4]
                t.confidence = det[4]
                t.class_name = det[5]
                t.hits      += 1
                t.misses     = 0
                t.history.append(t.centroid)
                if len(t.history) > 60:          # keep last 60 centroids
                    t.history.pop(0)
                matched_tracks.add(ti)
                matched_dets.add(di)

        # ── unmatched tracks → miss ──────────────────────────────────────────
        for ti, tid in enumerate(track_ids):
            if ti not in matched_tracks:
                self.tracks[tid].misses += 1

        # ── unmatched detections → new track ────────────────────────────────
        for di, det in enumerate(detections):
            if di not in matched_dets:
                new_t = Track(
                    track_id  = self._next_id,
                    bbox      = det[:4],
                    confidence= det[4],
                    class_name= det[5],
                )
                new_t.history.append(new_t.centroid)
                self.tracks[self._next_id] = new_t
                self._color_map[self._next_id] = self._random_color(self._next_id)
                self._next_id += 1

        self._cull_old_tracks()
        return self._confirmed_tracks()

    def color(self, track_id: int) -> Tuple[int,int,int]:
        return self._color_map.get(track_id, (0, 255, 0))

    # ── private ───────────────────────────────────────────────────────────────

    def _cull_old_tracks(self):
        dead = [tid for tid, t in self.tracks.items() if t.misses > self.max_age]
        for tid in dead:
            del self.tracks[tid]

    def _confirmed_tracks(self) -> List[Track]:
        return [t for t in self.tracks.values() if t.hits >= self.min_hits]

    @staticmethod
    def _compute_iou_matrix(
        boxes_a: List[Tuple], boxes_b: List[Tuple]
    ) -> np.ndarray:
        if not boxes_a or not boxes_b:
            return np.zeros((len(boxes_a), len(boxes_b)))
        mat = np.zeros((len(boxes_a), len(boxes_b)))
        for i, a in enumerate(boxes_a):
            for j, b in enumerate(boxes_b):
                mat[i, j] = IoUTracker._iou(a, b)
        return mat

    @staticmethod
    def _iou(a: Tuple, b: Tuple) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter + 1e-6)

    @staticmethod
    def _random_color(seed: int) -> Tuple[int,int,int]:
        rng = np.random.default_rng(seed * 137 + 42)
        h = int(rng.integers(0, 180))
        hsv = np.uint8([[[h, 220, 220]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


# ══════════════════════════════════════════════════════════════════════════════
#  DETECTOR WRAPPERS
# ══════════════════════════════════════════════════════════════════════════════

class YOLODetector:
    """YOLOv8 people/person detector via ultralytics."""

    PERSON_CLASS_ID = 0   # COCO class 0 = person

    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.40):
        print(f"[INFO] Loading YOLO model: {model_name}")
        self.model = YOLO(model_name)
        self.conf  = conf

    def detect(self, frame: np.ndarray) -> List[Tuple]:
        results = self.model(frame, conf=self.conf, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            # keep persons (0) and sports-ball (32) and vehicles (1,2,3,5,7)
            if cls_id not in (0, 32, 1, 2, 3, 5, 7):
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            name = self.model.names[cls_id]
            detections.append((x1, y1, x2, y2, conf, name))
        return detections


class HOGDetector:
    """Fallback: OpenCV HOG person detector (no GPU needed)."""

    def __init__(self, conf: float = 0.4):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.conf = conf

    def detect(self, frame: np.ndarray) -> List[Tuple]:
        small = cv2.resize(frame, (640, 360))
        sx = frame.shape[1] / 640
        sy = frame.shape[0] / 360
        rects, weights = self.hog.detectMultiScale(
            small, winStride=(8,8), padding=(4,4), scale=1.05
        )
        detections = []
        if len(rects):
            for (x, y, w, h), wt in zip(rects, weights):
                if wt[0] < self.conf:
                    continue
                x1 = int(x * sx); y1 = int(y * sy)
                x2 = int((x+w) * sx); y2 = int((y+h) * sy)
                detections.append((x1, y1, x2, y2, float(wt[0]), "person"))
        return detections


# ══════════════════════════════════════════════════════════════════════════════
#  ANNOTATOR
# ══════════════════════════════════════════════════════════════════════════════

class Annotator:
    """Draws bounding boxes, IDs, trails and stats onto frames."""

    FONT       = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.55
    THICKNESS  = 2

    def draw(
        self,
        frame: np.ndarray,
        tracks: List[Track],
        tracker: IoUTracker,
        frame_idx: int,
        fps_real: float,
    ) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]

        for t in tracks:
            color = tracker.color(t.track_id)
            x1, y1, x2, y2 = t.bbox

            # ── bounding box ──────────────────────────────────────────────
            cv2.rectangle(out, (x1, y1), (x2, y2), color, self.THICKNESS)

            # ── label background ──────────────────────────────────────────
            label = f"ID:{t.track_id} {t.class_name} {t.confidence:.2f}"
            (lw, lh), bl = cv2.getTextSize(
                label, self.FONT, self.FONT_SCALE, self.THICKNESS
            )
            cv2.rectangle(
                out,
                (x1, max(0, y1 - lh - bl - 4)),
                (x1 + lw + 4, y1),
                color, -1
            )
            cv2.putText(
                out, label,
                (x1 + 2, max(lh, y1 - bl - 2)),
                self.FONT, self.FONT_SCALE,
                (255, 255, 255), 1, cv2.LINE_AA
            )

            # ── centroid dot ──────────────────────────────────────────────
            cx, cy = t.centroid
            cv2.circle(out, (cx, cy), 4, color, -1)

            # ── motion trail ──────────────────────────────────────────────
            for i in range(1, len(t.history)):
                alpha = i / len(t.history)
                c = tuple(int(v * alpha) for v in color)
                cv2.line(out, t.history[i-1], t.history[i], c, 1)

        # ── HUD ───────────────────────────────────────────────────────────
        hud_lines = [
            f"Frame: {frame_idx:>5}",
            f"FPS:   {fps_real:>5.1f}",
            f"Count: {len(tracks):>5}",
        ]
        for i, line in enumerate(hud_lines):
            cv2.putText(
                out, line, (10, 25 + i * 22),
                self.FONT, 0.65, (200, 200, 200), 1, cv2.LINE_AA
            )

        return out


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    source: str,
    output: str,
    model: str      = "yolov8n.pt",
    conf: float     = 0.40,
    iou_thresh: float = 0.30,
    max_age: int    = 30,
    skip_frames: int = 0,
    max_frames: Optional[int] = None,
):
    """
    Full detection + tracking + annotation pipeline.

    Parameters
    ----------
    source      : path to input video (or 0/1 for webcam)
    output      : path for annotated output video
    model       : YOLOv8 model variant (yolov8n/s/m/l/x .pt)
    conf        : detection confidence threshold
    iou_thresh  : IoU threshold for track-detection matching
    max_age     : frames a lost track is kept alive
    skip_frames : process 1 in every (skip_frames+1) frames
    max_frames  : stop after this many source frames (None = whole video)
    """
    # ── open source ──────────────────────────────────────────────────────────
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    src_fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Source : {source}  ({src_w}x{src_h} @ {src_fps:.1f} fps, ~{n_frames} frames)")

    # ── output writer ────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_fps = src_fps / max(1, skip_frames + 1)
    writer  = cv2.VideoWriter(output, fourcc, out_fps, (src_w, src_h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for: {output}")

    # ── build detector ───────────────────────────────────────────────────────
    if YOLO_AVAILABLE:
        detector = YOLODetector(model_name=model, conf=conf)
    else:
        detector = HOGDetector(conf=conf)
        print("[INFO] Falling back to OpenCV HOG detector.")

    tracker   = IoUTracker(iou_threshold=iou_thresh, max_age=max_age)
    annotator = Annotator()

    # ── statistics ───────────────────────────────────────────────────────────
    frame_idx      = 0
    processed      = 0
    t0             = time.time()
    fps_real       = 0.0
    count_over_time: List[int] = []

    print("[INFO] Processing …  (Ctrl-C to stop early)")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                break

            # skip frames for speed
            if skip_frames and (frame_idx % (skip_frames + 1) != 0):
                continue

            t_frame = time.time()
            dets    = detector.detect(frame)
            tracks  = tracker.update(dets)
            ann     = annotator.draw(frame, tracks, tracker, frame_idx, fps_real)
            writer.write(ann)

            fps_real = 1.0 / max(1e-6, time.time() - t_frame)
            count_over_time.append(len(tracks))
            processed += 1

            if processed % 50 == 0:
                elapsed = time.time() - t0
                print(
                    f"  frame {frame_idx:>5} | "
                    f"tracked {len(tracks):>3} | "
                    f"fps {fps_real:>5.1f} | "
                    f"elapsed {elapsed:>6.1f}s"
                )

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    cap.release()
    writer.release()

    elapsed = time.time() - t0
    print(f"\n[DONE] Processed {processed} frames in {elapsed:.1f}s")
    print(f"       Total unique IDs assigned : {tracker._next_id - 1}")
    print(f"       Output saved to           : {output}")
    if count_over_time:
        print(f"       Avg subjects/frame        : {np.mean(count_over_time):.1f}")
        print(f"       Peak subjects in frame    : {max(count_over_time)}")

    return {
        "frames_processed": processed,
        "unique_ids":        tracker._next_id - 1,
        "avg_count":         float(np.mean(count_over_time)) if count_over_time else 0,
        "peak_count":        max(count_over_time) if count_over_time else 0,
        "output":            output,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Multi-Object Detection + Persistent ID Tracking Pipeline"
    )
    p.add_argument("--source",     required=True,          help="Input video path or webcam index")
    p.add_argument("--output",     default="output/tracked.mp4", help="Output video path")
    p.add_argument("--model",      default="yolov8n.pt",   help="YOLOv8 model (n/s/m/l/x)")
    p.add_argument("--conf",       default=0.40, type=float, help="Detection confidence threshold")
    p.add_argument("--iou",        default=0.30, type=float, help="IoU threshold for tracking")
    p.add_argument("--max-age",    default=30,   type=int,   help="Max frames a lost track survives")
    p.add_argument("--skip",       default=0,    type=int,   help="Skip N frames between processed ones")
    p.add_argument("--max-frames", default=None, type=int,   help="Stop after N source frames")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        source      = args.source,
        output      = args.output,
        model       = args.model,
        conf        = args.conf,
        iou_thresh  = args.iou,
        max_age     = args.max_age,
        skip_frames = args.skip,
        max_frames  = args.max_frames,
    )
