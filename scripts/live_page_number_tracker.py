import time
import threading
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import re

import cv2
import numpy as np
import torch
import easyocr

# ============================================================
# Hash + distance helpers
# ============================================================

def phash(img: np.ndarray, hash_size=8, highfreq_factor=4) -> str:
    """Perceptual hash (pHash) -> hex string."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (hash_size * highfreq_factor, hash_size * highfreq_factor), interpolation=cv2.INTER_AREA)
    img = np.float32(img)
    dct = cv2.dct(img)
    dct_low = dct[:hash_size, :hash_size]
    med = np.median(dct_low[1:, 1:])  # ignore DC
    bits = (dct_low > med).astype(np.uint8).flatten()

    val = 0
    out = []
    for i, b in enumerate(bits):
        val = (val << 1) | int(b)
        if (i + 1) % 4 == 0:
            out.append(format(val, "x"))
            val = 0
    return "".join(out)

def hex_to_bits(hex_str: str) -> np.ndarray:
    bits = []
    for ch in hex_str:
        v = int(ch, 16)
        bits.extend([(v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1])
    return np.array(bits, dtype=np.uint8)

def hamming_hex(a: str, b: str) -> int:
    ab = hex_to_bits(a)
    bb = hex_to_bits(b)
    if ab.size != bb.size:
        return 10**9
    return int(np.count_nonzero(ab != bb))

def canonicalize_hash(new_hash: str, existing_hashes, max_dist: int = 14) -> str:
    """Reuse an existing hash ID if within Hamming distance max_dist."""
    best = None
    best_d = 10**9
    for h in existing_hashes:
        d = hamming_hex(new_hash, h)
        if d < best_d:
            best_d = d
            best = h
    if best is not None and best_d <= max_dist:
        return best
    return new_hash

# ============================================================
# Geometry / CV helpers
# ============================================================

def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [tl, tr, br, bl]."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)

def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0

def perspective_warp(frame: np.ndarray, quad: np.ndarray, out_w=900, out_h=1200) -> np.ndarray:
    quad = order_quad(quad)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(frame, M, (out_w, out_h))

def split_spread_into_pages(spread_warp: np.ndarray):
    """Split warped spread into left/right pages."""
    H, W = spread_warp.shape[:2]
    mid = W // 2
    left = spread_warp[:, :mid].copy()
    right = spread_warp[:, mid:].copy()

    crop = int(0.02 * mid)  # small spine crop
    left = left[:, :max(1, left.shape[1] - crop)]
    right = right[:, min(right.shape[1] - 1, crop):]
    return left, right

# ============================================================
# Token parsing: arabic, roman, prefixed
# ============================================================

ROMAN_RE = re.compile(
    r"^(?=[ivxlcdm]+$)(m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3}))$",
    re.I
)

def roman_to_int(s: str) -> Optional[int]:
    s = s.lower()
    if not ROMAN_RE.match(s):
        return None
    vals = {'i':1,'v':5,'x':10,'l':50,'c':100,'d':500,'m':1000}
    total = 0
    prev = 0
    for ch in reversed(s):
        v = vals[ch]
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total

def int_to_roman(n: int) -> str:
    if n <= 0:
        return ""
    pairs = [
        (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
        (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
    ]
    out = []
    for v, sym in pairs:
        while n >= v:
            out.append(sym)
            n -= v
    return "".join(out)

@dataclass(frozen=True)
class PageToken:
    kind: str   # "arabic" | "roman" | "prefixed"
    raw: str
    number: int
    prefix: str = ""

def parse_page_token(text: str) -> Optional[PageToken]:
    """
    Accept:
      - Digits: "7", "170"
      - Roman: "iii", "xiv"
      - Prefix+digits: "F232", "A-12", "S7" (1-3 letters, optional dash/_)
    """
    t = str(text).strip()
    if not t:
        return None
    t = t.replace("—", "-").replace("–", "-")
    t = re.sub(r"\s+", "", t)

    m = re.match(r"^([A-Za-z]{1,3})[-_]?(\d{1,5})$", t)
    if m:
        prefix = m.group(1).upper()
        num = int(m.group(2))
        return PageToken(kind="prefixed", raw=t, number=num, prefix=prefix)

    if t.isdigit():
        return PageToken(kind="arabic", raw=t, number=int(t), prefix="")

    r = roman_to_int(t)
    if r is not None and r > 0:
        return PageToken(kind="roman", raw=t.lower(), number=r, prefix="")

    return None

def token_to_display(tok: Optional[PageToken], fallback_number: Optional[int], fallback_raw: str) -> str:
    if tok is not None:
        return tok.raw
    if fallback_raw:
        return fallback_raw
    if fallback_number is not None:
        return str(fallback_number)
    return "?"

# ============================================================
# Detection
# ============================================================

@dataclass
class DetectedPage:
    quad: np.ndarray
    bbox: Tuple[int, int, int, int]
    center_x: float
    warp: np.ndarray
    hash_id: str  # raw hash (canonicalize later)

def detect_pages(frame_bgr: np.ndarray, max_pages=2) -> List[DetectedPage]:
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    img_area = w * h
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.08 * img_area:
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) != 4:
            continue

        quad = order_quad(approx.reshape(4, 2).astype(np.float32))
        x, y, bw, bh = cv2.boundingRect(quad.astype(np.int32))
        if bw < 0.15 * w or bh < 0.15 * h:
            continue

        warp = perspective_warp(frame_bgr, quad, out_w=900, out_h=1200)
        warp = crop_to_paper(warp)


        # Stable-ish hash crop + blur to reduce jitter
        HH, WW = warp.shape[:2]
        y0, y1 = int(0.23 * HH), int(0.82 * HH)
        x0, x1 = int(0.20 * WW), int(0.80 * WW)
        central = warp[y0:y1, x0:x1]

        central_g = cv2.cvtColor(central, cv2.COLOR_BGR2GRAY)
        central_g = cv2.GaussianBlur(central_g, (7, 7), 0)
        hid = phash(central_g)

        cx = float(quad[:, 0].mean())
        candidates.append((area, DetectedPage(quad=quad, bbox=(x, y, bw, bh), center_x=cx, warp=warp, hash_id=hid)))

    candidates.sort(key=lambda t: t[0], reverse=True)

    pages: List[DetectedPage] = []
    for _, p in candidates:
        if len(pages) >= max_pages:
            break
        if any(iou(p.bbox, q.bbox) > 0.25 for q in pages):
            continue
        pages.append(p)

    pages.sort(key=lambda p: p.center_x)
    return pages

# ============================================================
# OCR page number extraction (margin ROIs + token parsing)
# ============================================================

@dataclass
class PageNumberReading:
    token: Optional[PageToken]
    conf: float
    raw_text: str

def read_page_token(reader: easyocr.Reader, page_warp_bgr: np.ndarray, side: str) -> PageNumberReading:
    H, W = page_warp_bgr.shape[:2]

    # thin margin bands
    bands = [("top", 0.00, 0.14), ("bottom", 0.86, 1.00)]

    # edge-focused ROIs
    def x_rois_for_side(side: str):
        if side == "left":
            return [("outer", 0.00, 0.16, 0.06)]
        if side == "right":
            return [("outer", 0.84, 1.00, 0.94)]
        return [
            ("center", 0.42, 0.58, 0.50),
            ("left",   0.00, 0.16, 0.06),
            ("right",  0.84, 1.00, 0.94),
        ]

    candidates = []  # (score, token, conf, raw)
    for band_name, fy0, fy1 in bands:
        y0 = int(fy0 * H); y1 = int(fy1 * H)

        for roi_name, fx0, fx1, expected_x in x_rois_for_side(side):
            x0 = int(fx0 * W); x1 = int(fx1 * W)
            roi = page_warp_bgr[y0:y1, x0:x1]
            if roi.size == 0:
                continue

            g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            g = cv2.GaussianBlur(g, (3, 3), 0)
            g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
            roi_rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)

            # upscale just for OCR
            roi_rgb = cv2.resize(roi_rgb, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

            results = reader.readtext(roi_rgb, detail=1, paragraph=False)

            for bbox, text, conf in results:
                raw = str(text).strip()
                tok = parse_page_token(raw)
                if tok is None:
                    continue
                if tok.number <= 0 or tok.number > 100000:
                    continue

                # location (approx) bonus
                bb = np.array(bbox, dtype=np.float32)
                cx_local = float(bb[:, 0].mean())
                cx = (x0 + (cx_local / 2.0)) / max(1.0, W)  # divide by 2 because we upscaled ROI

                pos_bonus = 1.4 - abs(cx - expected_x) * 4.0
                band_bonus = 0.3 if band_name == "bottom" else 0.1

                # token bonus (soft prefer 3-digit, but allow small)
                if tok.kind == "prefixed":
                    token_bonus = 0.6
                elif tok.kind == "roman":
                    token_bonus = 0.4
                else:
                    digits = len(str(tok.number))
                    token_bonus = {1: 0.0, 2: 0.2, 3: 0.8, 4: 0.6}.get(digits, 0.3)

                score = float(conf) + pos_bonus + band_bonus + token_bonus
                candidates.append((score, tok, float(conf), raw))

    if not candidates:
        return PageNumberReading(token=None, conf=0.0, raw_text="")

    candidates.sort(key=lambda t: t[0], reverse=True)
    _, best_tok, best_conf, best_raw = candidates[0]
    return PageNumberReading(token=best_tok, conf=best_conf, raw_text=best_raw)

# ============================================================
# Session tracking + inference
# ============================================================

def conf_color_bgr(conf: float) -> tuple[int, int, int]:
    if conf > 0.75:
        return (0, 255, 0)
    elif conf > 0.50:
        return (0, 255, 255)
    else:
        return (0, 0, 255)

@dataclass
class PageTrack:
    hash_id: str
    first_seen: float
    last_seen: float
    seen_frames: int
    token: Optional[PageToken] = None
    token_conf: float = 0.0
    token_raw: str = ""
    inferred_from: Optional[str] = None
    last_side: str = "center"

class PageSession:
    def __init__(self):
        self.pages: Dict[str, PageTrack] = {}
        self.pending: Dict[str, int] = {}

    def update_seen(self, hash_id: str, now: float, side: str):
        if hash_id not in self.pages:
            self.pages[hash_id] = PageTrack(hash_id=hash_id, first_seen=now, last_seen=now, seen_frames=1, last_side=side)
        else:
            p = self.pages[hash_id]
            p.last_seen = now
            p.seen_frames += 1
            p.last_side = side

    def update_seen_debounced(self, hash_id: str, now: float, side: str, k: int = 3):
        # decay pending entries so it doesn't grow forever
        for h in list(self.pending.keys()):
            self.pending[h] -= 1
            if self.pending[h] <= -10:
                self.pending.pop(h, None)

        if hash_id in self.pages:
            self.update_seen(hash_id, now, side)
            return

        c = self.pending.get(hash_id, 0) + 1
        self.pending[hash_id] = c
        if c >= k:
            self.pending.pop(hash_id, None)
            self.update_seen(hash_id, now, side)

    def update_token(self, hash_id: str, tok: PageToken, conf: float):
        if hash_id not in self.pages:
            return
        p = self.pages[hash_id]
        if p.token is None or conf > p.token_conf + 0.05:
            p.token = tok
            p.token_conf = conf
            p.token_raw = tok.raw
            p.inferred_from = None

    def infer_spread(self, left_id: str, right_id: str):
        if left_id not in self.pages or right_id not in self.pages:
            return
        L = self.pages[left_id]
        R = self.pages[right_id]

        lt = L.token
        rt = R.token

        # if both exist and consistent, fine
        if lt is not None and rt is not None:
            # allow if consecutive
            if abs(lt.number - rt.number) <= 1 and lt.kind == rt.kind and lt.prefix == rt.prefix:
                return

        # infer right from left
        if lt is not None and rt is None:
            if lt.kind == "prefixed":
                inferred = PageToken(kind="prefixed", raw=f"{lt.prefix}{lt.number+1}", number=lt.number+1, prefix=lt.prefix)
            elif lt.kind == "roman":
                inferred = PageToken(kind="roman", raw=int_to_roman(lt.number+1), number=lt.number+1, prefix="")
            else:
                inferred = PageToken(kind="arabic", raw=str(lt.number+1), number=lt.number+1, prefix="")
            R.token = inferred
            R.token_raw = inferred.raw
            R.token_conf = max(0.30, L.token_conf * 0.70)
            R.inferred_from = left_id

        # infer left from right
        elif rt is not None and lt is None:
            if rt.number <= 1:
                return
            if rt.kind == "prefixed":
                inferred = PageToken(kind="prefixed", raw=f"{rt.prefix}{rt.number-1}", number=rt.number-1, prefix=rt.prefix)
            elif rt.kind == "roman":
                inferred = PageToken(kind="roman", raw=int_to_roman(rt.number-1), number=rt.number-1, prefix="")
            else:
                inferred = PageToken(kind="arabic", raw=str(rt.number-1), number=rt.number-1, prefix="")
            L.token = inferred
            L.token_raw = inferred.raw
            L.token_conf = max(0.30, R.token_conf * 0.70)
            L.inferred_from = right_id

# ============================================================
# ROI debug helpers
# ============================================================
def crop_to_paper(warp_bgr: np.ndarray) -> np.ndarray:
    """
    Given a perspective-warped page/spread, crop away surrounding background so that
    coordinates (0..1) map to paper, not table.
    """
    H, W = warp_bgr.shape[:2]
    g = cv2.cvtColor(warp_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)

    # Paper is usually bright vs table; Otsu works surprisingly well on warps.
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure paper is white in mask (flip if needed)
    if np.mean(bw) < 127:
        bw = cv2.bitwise_not(bw)

    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)

    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return warp_bgr

    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    # sanity: don't crop to something tiny
    if w < 0.4 * W or h < 0.4 * H:
        return warp_bgr

    # pad inward a bit to avoid grabbing background edge / border artifacts
    pad = int(0.01 * min(W, H))
    x0 = max(0, x + pad)
    y0 = max(0, y + pad)
    x1 = min(W, x + w - pad)
    y1 = min(H, y + h - pad)

    cropped = warp_bgr[y0:y1, x0:x1].copy()
    return cropped if cropped.size else warp_bgr


def build_roi_debug_strip(page_warp_bgr: np.ndarray, side: str) -> Optional[np.ndarray]:
    H, W = page_warp_bgr.shape[:2]
    bands = [("top", 0.00, 0.10), ("bottom", 0.90, 1.00)]

    def x_rois_for_side(side: str):
        if side == "left":
            return [("outer", 0.00, 0.16)]
        if side == "right":
            return [("outer", 0.84, 1.00)]
        return [("center", 0.42, 0.58), ("left", 0.00, 0.16), ("right", 0.84, 1.00)]

    tiles = []
    for band_name, fy0, fy1 in bands:
        y0 = int(fy0 * H); y1 = int(fy1 * H)
        for x_name, fx0, fx1 in x_rois_for_side(side):
            x0 = int(fx0 * W); x1 = int(fx1 * W)
            roi = page_warp_bgr[y0:y1, x0:x1].copy()
            if roi.size == 0:
                continue
            cv2.rectangle(roi, (0, 0), (roi.shape[1] - 1, roi.shape[0] - 1), (255, 0, 0), 2)
            cv2.putText(roi, f"{band_name}:{x_name}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(roi)

    if not tiles:
        return None

    target_w = max(t.shape[1] for t in tiles)
    norm = []
    for t in tiles:
        if t.shape[1] != target_w:
            t = cv2.copyMakeBorder(t, 0, 0, 0, target_w - t.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
        norm.append(t)
    return np.vstack(norm)

# ============================================================
# Threaded capture
# ============================================================

@dataclass
class SharedState:
    frame: Optional[np.ndarray] = None
    frame_ts: float = 0.0
    lock: threading.Lock = threading.Lock()

def capture_thread_fn(state: SharedState, cam_index=0, width=3840, height=2160):
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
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
        raise RuntimeError("Camera opened but failed to read frames.")

    for _ in range(5):
        cap.read()

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.005)
            continue
        now = time.time()
        with state.lock:
            state.frame = frame
            state.frame_ts = now
        time.sleep(0.001)

# ============================================================
# Main
# ============================================================

def main():
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU0:", torch.cuda.get_device_name(0))

    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    state = SharedState()
    session = PageSession()

    cam_index = 0
    cam_w, cam_h = 3840, 2160

    # heavy loop rate
    ocr_hz = 6.0
    period = 1.0 / max(1e-6, ocr_hz)
    next_tick = time.time()

    # stability knobs
    hash_max_dist = 14
    new_page_k = 3

    # ROI debug
    show_roi_debug = True
    last_left_warp = None
    last_right_warp = None

    t_cap = threading.Thread(target=capture_thread_fn, args=(state, cam_index, cam_w, cam_h), daemon=True)
    t_cap.start()

    last_pages: List[DetectedPage] = []
    spread_split_ids: Optional[Tuple[str, str]] = None

    last = time.time()
    fps_smooth = None

    print("Running. Press 'q' or ESC to quit. Press 'r' to toggle ROI debug.")

    while True:
        with state.lock:
            frame = None if state.frame is None else state.frame.copy()

        if frame is None:
            time.sleep(0.01)
            continue

        now = time.time()
        dt = now - last
        last = now
        fps = (1.0 / dt) if dt > 0 else 0.0
        fps_smooth = fps if fps_smooth is None else (0.9 * fps_smooth + 0.1 * fps)

        if now >= next_tick:
            next_tick = now + period

            pages = detect_pages(frame, max_pages=2)
            last_pages = pages
            spread_split_ids = None
            last_left_warp = None
            last_right_warp = None

            if len(pages) == 1:
                p = pages[0]
                x, y, bw, bh = p.bbox

                is_spread = (bw > 0.60 * frame.shape[1])

                if is_spread:
                    left_warp, right_warp = split_spread_into_pages(p.warp)
                    left_warp = crop_to_paper(left_warp)
                    right_warp = crop_to_paper(right_warp)

                    last_left_warp, last_right_warp = left_warp, right_warp

                    # hash halves (blurred crop)
                    lcrop = left_warp[280:980, 140:int(left_warp.shape[1] * 0.88)]
                    rcrop = right_warp[280:980, int(right_warp.shape[1] * 0.12):right_warp.shape[1] - 140]
                    lcg = cv2.GaussianBlur(cv2.cvtColor(lcrop, cv2.COLOR_BGR2GRAY), (7, 7), 0)
                    rcg = cv2.GaussianBlur(cv2.cvtColor(rcrop, cv2.COLOR_BGR2GRAY), (7, 7), 0)
                    lh = phash(lcg)
                    rh = phash(rcg)

                    left_id = canonicalize_hash(lh, session.pages.keys(), max_dist=hash_max_dist)
                    right_id = canonicalize_hash(rh, session.pages.keys(), max_dist=hash_max_dist)

                    session.update_seen_debounced(left_id, now, side="left", k=new_page_k)
                    session.update_seen_debounced(right_id, now, side="right", k=new_page_k)

                    rl = read_page_token(reader, left_warp, side="left")
                    rr = read_page_token(reader, right_warp, side="right")

                    if rl.token is not None:
                        session.update_token(left_id, rl.token, rl.conf)
                    if rr.token is not None:
                        session.update_token(right_id, rr.token, rr.conf)

                    session.infer_spread(left_id, right_id)
                    spread_split_ids = (left_id, right_id)

                else:
                    hid = canonicalize_hash(p.hash_id, session.pages.keys(), max_dist=hash_max_dist)
                    session.update_seen_debounced(hid, now, side="center", k=new_page_k)

                    r = read_page_token(reader, p.warp, side="center")
                    if r.token is not None:
                        session.update_token(hid, r.token, r.conf)

            elif len(pages) == 2:
                left, right = pages[0], pages[1]

                left_id = canonicalize_hash(left.hash_id, session.pages.keys(), max_dist=hash_max_dist)
                right_id = canonicalize_hash(right.hash_id, session.pages.keys(), max_dist=hash_max_dist)

                session.update_seen_debounced(left_id, now, side="left", k=new_page_k)
                session.update_seen_debounced(right_id, now, side="right", k=new_page_k)

                rl = read_page_token(reader, left.warp, side="left")
                rr = read_page_token(reader, right.warp, side="right")

                if rl.token is not None:
                    session.update_token(left_id, rl.token, rl.conf)
                if rr.token is not None:
                    session.update_token(right_id, rr.token, rr.conf)

                session.infer_spread(left_id, right_id)

        # --------------------------
        # Draw (fast)
        # --------------------------
        vis = frame.copy()

        # Always draw detected quads
        for p in last_pages:
            quad = p.quad.astype(np.int32)
            cv2.polylines(vis, [quad.reshape(-1, 1, 2)], True, (255, 0, 0), 2)

        # Draw tokens / hashes
        if spread_split_ids is not None and len(last_pages) == 1:
            p = last_pages[0]
            x, y, bw, bh = p.bbox
            left_id, right_id = spread_split_ids
            L = session.pages.get(left_id)
            R = session.pages.get(right_id)

            def draw_label(track: Optional[PageTrack], anchor, align):
                if track is None:
                    return
                shown = token_to_display(track.token, track.token.number if track.token else None, track.token_raw)
                text = f"p{shown}"
                if track.inferred_from is not None and track.token is not None:
                    text += " (inf)"
                color = conf_color_bgr(track.token_conf) if track.token is not None else (0, 0, 255)

                ax, ay = anchor
                if align == "right":
                    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    ax -= tw

                cv2.putText(vis, text, (ax, ay), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(vis, text, (ax, ay), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

            draw_label(L, (x + 10, y + 30), "left")
            draw_label(R, (x + bw - 10, y + 30), "right")

            # Debug hashes
            cv2.putText(vis, left_id[:8], (x + 10, y + bh - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, left_id[:8], (x + 10, y + bh - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.putText(vis, right_id[:8], (x + bw - 140, y + bh - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, right_id[:8], (x + bw - 140, y + bh - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        else:
            for idx, p in enumerate(last_pages):
                hid = canonicalize_hash(p.hash_id, session.pages.keys(), max_dist=hash_max_dist)
                track = session.pages.get(hid)
                if track is None:
                    continue

                x, y, bw, bh = p.bbox
                if len(last_pages) == 1:
                    anchor = (int(x + bw * 0.5), int(y + 30))
                    align = "center"
                else:
                    if idx == 0:
                        anchor = (x + 10, y + 30)
                        align = "left"
                    else:
                        anchor = (x + bw - 10, y + 30)
                        align = "right"

                shown = token_to_display(track.token, track.token.number if track.token else None, track.token_raw)
                text = f"p{shown}"
                if track.inferred_from is not None and track.token is not None:
                    text += " (inf)"
                color = conf_color_bgr(track.token_conf) if track.token is not None else (0, 0, 255)

                ax, ay = anchor
                if align == "center":
                    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    ax -= tw // 2
                elif align == "right":
                    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    ax -= tw

                cv2.putText(vis, text, (ax, ay), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(vis, text, (ax, ay), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

                cv2.putText(vis, hid[:8], (x + 10, y + bh - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, hid[:8], (x + 10, y + bh - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(vis, f"Display FPS: {fps_smooth:.1f}  Unique pages: {len(session.pages)}  Pending: {len(session.pending)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        DISPLAY_MAX_W = 1600  # or 1920
        DISPLAY_MAX_H = 900   # or 1080

        h, w = frame.shape[:2]
        scale = min(DISPLAY_MAX_W / w, DISPLAY_MAX_H / h, 1.0)

        disp = cv2.resize(
            frame,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )



        cv2.imshow("Page Number Tracker (Stable)", disp)

        # ROI debug windows
        if show_roi_debug:
            if spread_split_ids is not None and last_left_warp is not None and last_right_warp is not None:
                stripL = build_roi_debug_strip(last_left_warp, "left")
                stripR = build_roi_debug_strip(last_right_warp, "right")
                if stripL is not None:
                    cv2.imshow("ROI Debug - Left", stripL)
                if stripR is not None:
                    cv2.imshow("ROI Debug - Right", stripR)
            elif len(last_pages) == 1:
                strip = build_roi_debug_strip(last_pages[0].warp, "center")
                if strip is not None:
                    cv2.imshow("ROI Debug - Single", strip)
            elif len(last_pages) == 2:
                stripL = build_roi_debug_strip(last_pages[0].warp, "left")
                stripR = build_roi_debug_strip(last_pages[1].warp, "right")
                if stripL is not None:
                    cv2.imshow("ROI Debug - Left", stripL)
                if stripR is not None:
                    cv2.imshow("ROI Debug - Right", stripR)
        else:
            # best effort close
            for name in ["ROI Debug - Left", "ROI Debug - Right", "ROI Debug - Single"]:
                try:
                    cv2.destroyWindow(name)
                except:
                    pass

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break
        if key == ord("r"):
            show_roi_debug = not show_roi_debug

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
