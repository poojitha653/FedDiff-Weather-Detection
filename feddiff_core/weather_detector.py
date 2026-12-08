"""
FedDiff - Weather Condition Detector & Diagnostic Analyzer
Extracts physical visual metrics from an image to classify weather conditions:
- Clear
- Foggy
- Rainy
- Low-Light
Returns classification, confidence scores, and diagnostic metrics.
"""

import cv2
import numpy as np


def compute_dark_channel(img_bgr: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """Computes He et al.'s Dark Channel Prior for haze estimation."""
    min_channel = np.min(img_bgr, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)
    return dark_channel


def detect_rain_streaks(img_gray: np.ndarray) -> float:
    """
    Evaluates high-frequency directional streak energy typical of rain.
    """
    blurred = cv2.GaussianBlur(img_gray, (9, 9), 0)
    high_freq = cv2.absdiff(img_gray, blurred)

    kernel_size = 11
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    for i in range(kernel_size):
        c = int(center + (i - center) * 0.4)
        if 0 <= c < kernel_size:
            kernel[i, c] = 1.0
    k_sum = np.sum(kernel)
    if k_sum > 0:
        kernel /= k_sum

    streak_response = cv2.filter2D(high_freq.astype(np.float32), -1, kernel)
    return float(np.mean(streak_response))


def analyze_weather(img_bgr: np.ndarray) -> dict:
    """
    Analyzes an input BGR image and determines its weather condition:
    Clear, Foggy, Rainy, or Low-Light.
    """
    h, w, _ = img_bgr.shape
    target_dim = 512
    if max(h, w) > target_dim:
        scale = target_dim / max(h, w)
        img_small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    else:
        img_small = img_bgr.copy()

    gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)

    mean_lum = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    mean_sat = float(np.mean(hsv[:, :, 1]))

    dark_channel = compute_dark_channel(img_small)
    haze_index = float(np.mean(dark_channel))
    rain_energy = detect_rain_streaks(gray)

    scores = {"Clear": 0.0, "Foggy": 0.0, "Rainy": 0.0, "Low-Light": 0.0}

    # 1. Low-Light Detection (Severe darkness)
    if mean_lum < 60:
        scores["Low-Light"] += (60.0 - mean_lum) / 60.0 * 14.0
        if mean_lum < 40:
            scores["Low-Light"] += 6.0
    elif mean_lum < 75:
        scores["Low-Light"] += (75.0 - mean_lum) / 75.0 * 3.0

    # 2. Fog Detection (Atmospheric scattering veil, elevated dark channel)
    if haze_index > 50:
        scores["Foggy"] += (haze_index / 255.0) * 16.0 + max(0.0, (70.0 - mean_sat) / 70.0 * 6.0)
    elif haze_index > 35 and mean_sat < 70:
        scores["Foggy"] += (haze_index / 255.0) * 8.0

    # 3. Rain Detection (Directional high-frequency streak noise)
    is_sunny_vibrant = (haze_index < 25 and mean_sat > 60 and contrast_std > 40)
    if rain_energy > 5.0 and not is_sunny_vibrant:
        scores["Rainy"] += (rain_energy / 15.0) * 12.0 + (haze_index / 100.0) * 4.0
    elif rain_energy > 8.0 and haze_index > 20:
        scores["Rainy"] += (rain_energy / 15.0) * 6.0

    # 4. Clear Weather Detection (Daylight, crisp dark shadows, low haze index, saturated colors)
    if mean_lum >= 70 and haze_index < 45:
        clear_base = (contrast_std / 70.0) * 5.0 + (mean_sat / 100.0) * 5.0
        if haze_index < 25:
            clear_base += 8.0
        if mean_lum >= 80:
            clear_base += 3.0
        scores["Clear"] += clear_base
    elif haze_index < 35 and mean_lum >= 65:
        scores["Clear"] += 2.0

    # Softmax probabilities
    raw_vals = np.array([scores["Clear"], scores["Foggy"], scores["Rainy"], scores["Low-Light"]], dtype=np.float32)
    exp_vals = np.exp(raw_vals * 0.8)
    probs = exp_vals / np.sum(exp_vals)

    weather_keys = ["Clear", "Foggy", "Rainy", "Low-Light"]
    best_idx = int(np.argmax(probs))
    predicted_weather = weather_keys[best_idx]
    confidence = float(probs[best_idx])

    prob_dict = {k: round(float(probs[i]), 4) for i, k in enumerate(weather_keys)}

    return {
        "predicted_weather": predicted_weather,
        "confidence": round(confidence, 4),
        "confidence_percent": round(confidence * 100, 1),
        "probabilities": prob_dict,
        "diagnostics": {
            "mean_luminance": round(mean_lum, 1),
            "contrast_ratio": round(contrast_std, 1),
            "haze_index": round(haze_index, 1),
            "rain_streak_energy": round(rain_energy, 2),
            "color_saturation": round(mean_sat, 1),
            "estimated_lux": int(np.clip(mean_lum * 3.5, 10, 800))
        }
    }
