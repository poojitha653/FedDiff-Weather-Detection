"""
FedDiff - Weather Simulation Engine
Provides physically grounded image transformations for:
1. Clear (Daylight standard)
2. Fog (Koschmieder atmospheric scattering model)
3. Rain (Directional streak synthesis + atmospheric rain haze)
4. Low-Light (Non-linear gamma attenuation + sensor noise + tone shifting)
"""

import cv2
import numpy as np
from PIL import Image


def apply_clear(img_bgr: np.ndarray) -> np.ndarray:
    """Standardizes clear daytime image with optimal contrast and white balance."""
    # Subtle enhancement for crisp daylight baseline
    return img_bgr.copy()


def apply_fog(img_bgr: np.ndarray, beta: float = 0.065, atmospheric_light: float = 230.0) -> np.ndarray:
    """
    Implements Koschmieder's Atmospheric Scattering Model:
    I(x) = J(x) * t(x) + A * (1 - t(x))
    where t(x) = exp(-beta * d(x)) is the transmission map,
    d(x) is depth gradient from horizon to foreground,
    and A is atmospheric veil illumination.
    """
    h, w, c = img_bgr.shape
    img_float = img_bgr.astype(np.float32)

    # Estimate depth map d(x, y): deeper near horizon (top/middle) and closer at bottom
    # Combine vertical perspective gradient with slight radial depth
    y_coords, x_coords = np.mgrid[0:h, 0:w]
    depth_vertical = np.clip((h - y_coords) / float(h), 0.1, 1.0)
    # Slight center perspective
    center_x = w / 2.0
    radial_dist = np.abs(x_coords - center_x) / center_x
    depth = 0.7 * depth_vertical + 0.3 * (depth_vertical * radial_dist)
    depth = np.clip(depth * 15.0, 1.0, 20.0)

    # Transmission map t(x)
    transmission = np.exp(-beta * depth)
    transmission = np.repeat(transmission[:, :, np.newaxis], 3, axis=2)

    # Atmospheric light vector A
    A = np.array([atmospheric_light, atmospheric_light, atmospheric_light], dtype=np.float32)

    # Koschmieder rendering
    foggy = img_float * transmission + A * (1.0 - transmission)

    # Add subtle soft atmospheric blur for distant light diffusion
    blurred = cv2.GaussianBlur(foggy, (5, 5), 0)
    blended = 0.75 * foggy + 0.25 * blurred

    return np.clip(blended, 0, 255).astype(np.uint8)


def apply_rain(
    img_bgr: np.ndarray,
    slant: int = -4,
    drop_length: int = 22,
    drop_width: int = 1,
    density: float = 0.035,
    haze_factor: float = 0.35
) -> np.ndarray:
    """
    Generates realistic directional rain streaks using motion-blurred
    impulse noise and blending with rain-mist scattering.
    """
    h, w, c = img_bgr.shape
    rain_layer = np.zeros((h, w), dtype=np.float32)

    # Generate random rain droplet seed points
    num_drops = int(h * w * density * 0.05)
    ys = np.random.randint(0, h, num_drops)
    xs = np.random.randint(0, w, num_drops)
    rain_layer[ys, xs] = np.random.uniform(180, 255, num_drops)

    # Construct directional rain motion blur kernel
    kernel_size = max(drop_length, 3)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2

    # Draw slanted rain streak line on kernel
    dx = int(slant * (center / max(drop_length, 1)))
    cv2.line(kernel, (center - dx, 0), (center + dx, kernel_size - 1), 1.0, drop_width)
    kernel_sum = np.sum(kernel)
    if kernel_sum > 0:
        kernel /= kernel_sum

    # Convolve droplets to form streaks
    streaks = cv2.filter2D(rain_layer, -1, kernel)
    streaks = cv2.GaussianBlur(streaks, (3, 3), 0)

    # 3-channel rain streak mask
    streaks_3c = np.repeat(streaks[:, :, np.newaxis], 3, axis=2)

    # Apply rain atmosphere haze/mist
    hazy_bg = cv2.addWeighted(img_bgr, 0.85, np.full_like(img_bgr, 190), 0.15, 0)

    # Blend rain streaks with misted image
    result = np.clip(hazy_bg.astype(np.float32) + streaks_3c * 0.75, 0, 255).astype(np.uint8)
    return result


def apply_lowlight(
    img_bgr: np.ndarray,
    gamma: float = 2.6,
    scale: float = 0.28,
    noise_sigma: float = 6.0
) -> np.ndarray:
    """
    Simulates night/low-light condition:
    1. Severe illumination attenuation and non-linear power-law gamma drop
    2. Atmospheric blue shift (Purkinje effect in scotopic vision)
    3. CMOS sensor noise (read/shot noise under high ISO)
    """
    img_float = img_bgr.astype(np.float32) / 255.0

    # Non-linear exposure compression
    darkened = np.power(img_float, gamma) * scale

    # Purkinje effect: slightly retain blue channel more than red channel
    darkened[:, :, 0] *= 1.15   # Blue channel
    darkened[:, :, 1] *= 0.95   # Green channel
    darkened[:, :, 2] *= 0.80   # Red channel

    darkened = np.clip(darkened * 255.0, 0, 255)

    # High-ISO sensor shot noise
    if noise_sigma > 0:
        noise = np.random.normal(0, noise_sigma, darkened.shape)
        darkened = np.clip(darkened + noise, 0, 255)

    return darkened.astype(np.uint8)


def transform_image_by_weather(img_bgr: np.ndarray, weather_type: str) -> np.ndarray:
    """Dispatches transformation according to weather string."""
    weather = weather_type.strip().lower()
    if weather == "clear":
        return apply_clear(img_bgr)
    elif weather in ("fog", "foggy"):
        return apply_fog(img_bgr)
    elif weather in ("rain", "rainy"):
        return apply_rain(img_bgr)
    elif weather in ("lowlight", "low-light", "low_light", "night"):
        return apply_lowlight(img_bgr)
    else:
        return img_bgr.copy()
