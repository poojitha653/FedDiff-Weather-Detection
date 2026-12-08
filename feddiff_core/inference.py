"""
FedDiff - Object Detection & Inference Engine
Supports:
1. Automatic weather classification & diagnostics for any uploaded image
2. YOLO inference using Federated Global Model or Local Client Models
3. High-contrast bounding box rendering with glow effects and confidence badges
4. Side-by-side model comparison (FedDiff Global vs Local Weather Model)
"""

import os
import cv2
import numpy as np
import base64
import time
from ultralytics import YOLO

from feddiff_core.weather_detector import analyze_weather

CLASS_COLORS = [
    (16, 185, 129),  # Emerald
    (59, 130, 246),  # Blue
    (245, 158, 11),  # Amber
    (239, 68, 68),   # Red
    (168, 85, 247),  # Purple
    (236, 72, 153),  # Pink
    (6, 182, 212),   # Cyan
    (132, 204, 22),  # Lime
    (249, 115, 22),  # Orange
    (99, 102, 241),  # Indigo
]


class FedDiffInference:
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.global_path = os.path.join(models_dir, "global_model_feddiff.pt")
        if not os.path.exists(self.global_path):
            self.global_path = "yolov8n.pt"

        self._cached_models = {}

    def get_model(self, model_key: str):
        """Loads or retrieves cached YOLO model instance."""
        if model_key == "global" or model_key == "feddiff_global":
            path = self.global_path
        elif model_key in ("client_clear", "clear"):
            path = os.path.join(self.models_dir, "clear_model.pt")
        elif model_key in ("client_fog", "fog"):
            path = os.path.join(self.models_dir, "fog_model.pt")
        elif model_key in ("client_rain", "rain"):
            path = os.path.join(self.models_dir, "rain_model.pt")
        elif model_key in ("client_lowlight", "lowlight"):
            path = os.path.join(self.models_dir, "lowlight_model.pt")
        else:
            path = self.global_path

        if not os.path.exists(path):
            path = self.global_path

        if path not in self._cached_models:
            print(f"Loading YOLO model from {path}...")
            self._cached_models[path] = YOLO(path)
        return self._cached_models[path]

    def render_boxes(self, img_bgr: np.ndarray, detections: list) -> np.ndarray:
        """Draws aesthetic, high-contrast bounding boxes with corner accents and badges."""
        canvas = img_bgr.copy()
        h, w, _ = canvas.shape

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            cls_name = det["class_name"]
            conf = det["confidence"]

            # Select color
            color = CLASS_COLORS[hash(cls_name) % len(CLASS_COLORS)]

            # Draw semi-transparent fill inside bounding box
            overlay = canvas.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, 0.12, canvas, 0.88, 0, canvas)

            # Draw crisp outer rectangle
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            # Draw corner accents for high-tech HUD aesthetic
            corner_len = min(16, (x2 - x1) // 3, (y2 - y1) // 3)
            if corner_len > 4:
                # Top-left
                cv2.line(canvas, (x1, y1), (x1 + corner_len, y1), color, 3, cv2.LINE_AA)
                cv2.line(canvas, (x1, y1), (x1, y1 + corner_len), color, 3, cv2.LINE_AA)
                # Top-right
                cv2.line(canvas, (x2, y1), (x2 - corner_len, y1), color, 3, cv2.LINE_AA)
                cv2.line(canvas, (x2, y1), (x2, y1 + corner_len), color, 3, cv2.LINE_AA)
                # Bottom-left
                cv2.line(canvas, (x1, y2), (x1 + corner_len, y2), color, 3, cv2.LINE_AA)
                cv2.line(canvas, (x1, y2), (x1, y2 - corner_len), color, 3, cv2.LINE_AA)
                # Bottom-right
                cv2.line(canvas, (x2, y2), (x2 - corner_len, y2), color, 3, cv2.LINE_AA)
                cv2.line(canvas, (x2, y2), (x2, y2 - corner_len), color, 3, cv2.LINE_AA)

            # Draw badge background
            label_text = f"{cls_name.upper()} {int(conf * 100)}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

            badge_y1 = max(0, y1 - th - 8)
            badge_y2 = y1
            badge_x2 = min(w, x1 + tw + 12)

            # Badge pill
            cv2.rectangle(canvas, (x1, badge_y1), (badge_x2, badge_y2), (20, 24, 33), -1)
            cv2.rectangle(canvas, (x1, badge_y1), (badge_x2, badge_y2), color, 1, cv2.LINE_AA)

            # Text
            cv2.putText(canvas, label_text, (x1 + 6, badge_y2 - 5), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        return canvas

    def detect(self, img_bgr: np.ndarray, model_key: str = "feddiff_global", conf_thresh: float = 0.25):
        """
        Runs weather diagnostic and YOLO inference on an input image.
        Returns weather diagnostic, list of detections, inference time, and base64 rendered image.
        """
        t0 = time.time()
        # 1. Weather condition analysis
        weather_info = analyze_weather(img_bgr)

        # 2. YOLO Object detection
        model = self.get_model(model_key)
        results = model.predict(img_bgr, conf=conf_thresh, imgsz=416, verbose=False)

        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            for b in boxes:
                xyxy = b.xyxy[0].cpu().numpy().astype(int).tolist()
                conf = float(b.conf[0].cpu().item())
                cls_id = int(b.cls[0].cpu().item())
                cls_name = model.names.get(cls_id, str(cls_id))

                detections.append({
                    "bbox": xyxy,
                    "confidence": round(conf, 4),
                    "confidence_percent": round(conf * 100, 1),
                    "class_id": cls_id,
                    "class_name": cls_name
                })

        infer_time_ms = round((time.time() - t0) * 1000, 1)

        # 3. Render boxes on image
        rendered_bgr = self.render_boxes(img_bgr, detections)

        # Convert to base64 for fast frontend transmission
        _, buffer = cv2.imencode(".jpg", rendered_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        rendered_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")

        return {
            "model_used": model_key,
            "weather_analysis": weather_info,
            "detections": detections,
            "detection_count": len(detections),
            "inference_time_ms": infer_time_ms,
            "rendered_image": rendered_b64
        }
