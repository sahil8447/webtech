from threading import Lock

import cv2
import numpy as np

from setup_assets import ASSETS

LABELS = ("background", "airplane", "bicycle", "bird", "boat", "bottle", "bus",
          "car", "cat", "chair", "cow", "dining table", "dog", "horse",
          "motorbike", "person", "potted plant", "sheep", "sofa", "train", "TV")


class Detector:
    def __init__(self):
        self.net = cv2.dnn.readNetFromCaffe(
            str(ASSETS / "deploy.prototxt"),
            str(ASSETS / "mobilenet_iter_73000.caffemodel"))
        self.lock = Lock()

    def annotate(self, rgb, threshold=0.5):
        """Return an RGB copy and one (label, confidence percent) row per box."""
        h, w = rgb.shape[:2]
        blob = cv2.dnn.blobFromImage(rgb, 1 / 127.5, (300, 300),
                                     (127.5,) * 3, swapRB=True)
        with self.lock:
            self.net.setInput(blob)
            results = self.net.forward()[0, 0].copy()
        out = rgb.copy()
        rows = []
        scale = max(0.42, min(w, h) / 900)
        for _, category, score, *box in results:
            if score < threshold or category <= 0:
                continue
            x, y, right, bottom = (np.clip(box, 0, 1) * [w-1, h-1, w-1, h-1]).astype(int)
            if x >= right or y >= bottom:
                continue
            label = LABELS[int(category)]
            rows.append([label, round(float(score) * 100, 1)])
            caption = f"{label} {score:.0%}"
            color = (54, 235, 186)
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), baseline = cv2.getTextSize(caption, font, scale, 1)
            left = max(0, min(x, w - tw - 10))
            top = max(0, y - th - baseline - 8)
            cv2.rectangle(out, (x, y), (right, bottom), color, 2)
            cv2.rectangle(out, (left, top), (left+tw+9, top+th+baseline+7), color, -1)
            cv2.putText(out, caption, (left+4, top+th+3), font, scale,
                        (10, 32, 45), 1, cv2.LINE_AA)
        return out, rows
