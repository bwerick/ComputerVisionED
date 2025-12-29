# scripts/live_ocr_easyocr_threaded_tracking.py
#
# Threaded live OCR (EasyOCR) with:
# - Smooth display loop (never blocks on OCR)
# - OCR runs at a fixed rate (ocr_hz)
# - Optical-flow tracking updates bbox positions every frame so overlays stay "snappy"
# - Confidence-based bbox/text coloring + outlined text for readability
#
# Quit: press 'q' or ESC

import time
import threading
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
import easyocr

# Types: (bbox, text, conf)
# bbox is 4 points: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
OcrResult = Tuple[List[List[float]], str, float]


def conf_color_bgr(conf: float) -> tuple[int, int, int]:
    # OpenCV uses BGR
    if conf > 0.75:
        return (0, 255, 0)       # green
    elif conf > 0.50:
        return (0, 255, 255)     # yellow
    else:
        return (0, 0, 255)       # red


def draw_ocr(vis, results: List[OcrResult], min_conf=0.35):
    for bbox, text, conf in results:
        if conf < min_conf:
            continue

        color = conf_color_bgr(conf)

        pts = np.array(bbox, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, color, 2)

        x = int(min(p[0] for p in bbox))
        y = int(min(p[1] for p in bbox))
        label = f"{text} ({conf:.2f})"
        y_text = max(0, y - 8)

        # Outline for readability
        cv2.putText(vis, label, (x, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, label, (x, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA)


def track_bboxes_optical_flow(prev_gray, gray, results: List[OcrResult]):
    """
    Update bbox corner positions for each (bbox, text, conf) using LK optical flow.
    Returns: (updated_results, good_ratio)
    - If tracking fails for a bbox, it keeps the old bbox for that item.
    """
    if prev_gray is None or len(results) == 0:
        return results, 0.0

    # Collect all bbox corners into one array
    pts_list = []
    counts = []
    for bbox, _, _ in results:
        arr = np.array(bbox, dtype=np.float32).reshape(-1, 2)  # 4x2
        pts_list.append(arr)
        counts.append(arr.shape[0])

    pts = np.vstack(pts_list).reshape(-1, 1, 2)  # (N,1,2)

    next_pts, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts, None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    st = st.reshape(-1).astype(bool)
    good_ratio = float(st.sum()) / float(max(1, st.size))

    # Rebuild results with updated corners
    updated: List[OcrResult] = []
    idx = 0
    for (bbox, text, conf), n in zip(results, counts):
        seg_st = st[idx:idx + n]
        seg_np = next_pts[idx:idx + n].reshape(-1, 2)
        idx += n

        if seg_st.all():
            bbox2 = [[float(x), float(y)] for x, y in seg_np]
            updated.append((bbox2, text, conf))
        else:
            updated.append((bbox, text, conf))

    return updated, good_ratio


@dataclass
class SharedState:
    frame: np.ndarray | None = None
    frame_ts: float = 0.0
    results: List[OcrResult] = None
    results_ts: float = 0.0
    lock: threading.Lock = threading.Lock()


def capture_thread_fn(state: SharedState, cam_index=0, width=1280, height=720):
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)

    # Reduce internal buffering to improve "freshness" / reduce lag
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {cam_index}")

    print("Opening camera...")
    ok, test_frame = cap.read()
    print("First frame read:", ok, "shape:", None if test_frame is None else test_frame.shape)
    if not ok:
        raise RuntimeError("Camera opened but failed to read frames. Try a different backend or index.")

    # Warm up a few frames
    for _ in range(5):
        cap.read()

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.005)
            continue

        ts = time.time()
        with state.lock:
            state.frame = frame
            state.frame_ts = ts

        time.sleep(0.001)


def ocr_thread_fn(state: SharedState,
                  reader: easyocr.Reader,
                  ocr_hz: float = 6.0,
                  resize_scale: float = 0.60):
    """
    Runs OCR at a fixed rate (ocr_hz). Display stays smooth because OCR never blocks imshow.
    """
    period = 1.0 / max(1e-6, ocr_hz)
    next_time = time.time()

    while True:
        now = time.time()
        if now < next_time:
            time.sleep(min(0.005, next_time - now))
            continue
        next_time = now + period

        with state.lock:
            frame = None if state.frame is None else state.frame.copy()

        if frame is None:
            continue

        # Downscale for OCR speed
        small = cv2.resize(frame, None, fx=resize_scale, fy=resize_scale,
                           interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        results = reader.readtext(rgb, detail=1, paragraph=False)

        inv = 1.0 / resize_scale
        scaled: List[OcrResult] = []
        for bbox, text, conf in results:
            bbox2 = [[float(x) * inv, float(y) * inv] for x, y in bbox]
            scaled.append((bbox2, text, float(conf)))

        with state.lock:
            state.results = scaled
            state.results_ts = time.time()


def main():
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU0:", torch.cuda.get_device_name(0))

    # OCR engine
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())

    state = SharedState(results=[])

    # ---- knobs you can tune ----
    cam_index = 0
    cam_w, cam_h = 1280, 720

    ocr_hz = 6.0          # OCR updates per second (try 6–12 if you want less label lag)
    resize_scale = 0.60   # OCR downscale (try 0.50–0.75). Lower = faster but less accurate.
    min_conf = 0.35

    # Tracking behavior
    track_min_good_ratio = 0.65   # if tracking quality drops below this, we fall back to last OCR bboxes
    # ----------------------------

    t_cap = threading.Thread(
        target=capture_thread_fn,
        args=(state, cam_index, cam_w, cam_h),
        daemon=True
    )
    t_ocr = threading.Thread(
        target=ocr_thread_fn,
        args=(state, reader, ocr_hz, resize_scale),
        daemon=True
    )
    t_cap.start()
    t_ocr.start()

    print("Entering display loop. Press q or ESC to quit.")

    # Display loop FPS (how fast we render, not the camera FPS)
    last = time.time()
    fps_smooth = None

    # For tracking
    prev_gray = None
    tracked_results: List[OcrResult] = []
    last_seen_results_ts = 0.0

    while True:
        with state.lock:
            frame = None if state.frame is None else state.frame.copy()
            ocr_results = list(state.results) if state.results is not None else []
            ocr_ts = state.results_ts

        if frame is None:
            time.sleep(0.01)
            continue

        now = time.time()
        dt = now - last
        last = now
        fps = (1.0 / dt) if dt > 0 else 0.0
        fps_smooth = fps if fps_smooth is None else (0.9 * fps_smooth + 0.1 * fps)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # If OCR produced new results since last time, reset tracking baseline to those fresh bboxes
        if ocr_ts != last_seen_results_ts:
            tracked_results = ocr_results
            last_seen_results_ts = ocr_ts

        # Track bboxes every frame for snappy motion
        tracked_results, good_ratio = track_bboxes_optical_flow(prev_gray, gray, tracked_results)

        # If tracking quality is poor, fall back to last OCR bboxes (stabilizes in tough scenes)
        if good_ratio != 0.0 and good_ratio < track_min_good_ratio:
            tracked_results = ocr_results

        prev_gray = gray

        vis = frame
        draw_ocr(vis, tracked_results, min_conf=min_conf)

        # Overlay debug info
        r_age = (time.time() - ocr_ts) if ocr_ts else 0.0
        cv2.putText(vis, f"Display FPS: {fps_smooth:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, f"OCR Hz: {ocr_hz:.1f}   OCR age: {r_age*1000:.0f} ms   Track good: {good_ratio:.2f}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Live OCR (EasyOCR) - Threaded + Tracking", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
