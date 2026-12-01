from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MIN_DIMENSION = 64
MAX_DIMENSION = 12000


class ImageValidationError(ValueError):
    pass


@dataclass
class ProcessedImageData:
    rgb_image: Image.Image
    width: int
    height: int
    format_name: str
    sha256_hash: str
    phash: str
    quality_score: float
    visual_stats: Dict[str, Any]
    sanitized_bytes: bytes


def validate_and_preprocess_image(
    raw_bytes: bytes,
    max_size_bytes: int = 15 * 1024 * 1024,
    strip_exif: bool = True,
) -> ProcessedImageData:
    """Validate an uploaded image, strip sensitive EXIF metadata, and compute CV quality/feature stats."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")
    if len(raw_bytes) > max_size_bytes:
        raise ImageValidationError(
            f"File size ({len(raw_bytes) / (1024 * 1024):.2f} MB) exceeds limit ({max_size_bytes / (1024 * 1024):.0f} MB)."
        )

    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ImageValidationError(f"Unsupported image format '{fmt}'. Allowed: JPEG, PNG, WEBP.")
            img = ImageOps.exif_transpose(img)
            rgb_img = img.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc

    width, height = rgb_img.size
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) are too small. Minimum {MIN_DIMENSION}x{MIN_DIMENSION}px."
        )
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) exceed maximum {MAX_DIMENSION}x{MAX_DIMENSION}px."
        )

    phash = str(imagehash.phash(rgb_img))

    # Strip all EXIF/metadata by re-encoding clean RGB image
    out_buf = io.BytesIO()
    save_fmt = "JPEG" if fmt == "JPEG" else fmt
    if strip_exif:
        clean_img = Image.new("RGB", rgb_img.size)
        clean_img.paste(rgb_img)
        clean_img.save(out_buf, format=save_fmt, quality=92)
    else:
        rgb_img.save(out_buf, format=save_fmt, quality=92)
    sanitized_bytes = out_buf.getvalue()

    visual_stats = compute_visual_statistics(rgb_img)
    quality_score = float(visual_stats["quality_score"])

    return ProcessedImageData(
        rgb_image=rgb_img,
        width=width,
        height=height,
        format_name=fmt,
        sha256_hash=sha256_hash,
        phash=phash,
        quality_score=quality_score,
        visual_stats=visual_stats,
        sanitized_bytes=sanitized_bytes,
    )


def compute_visual_statistics(rgb_img: Image.Image) -> Dict[str, Any]:
    """Extract objective OpenCV/NumPy visual metrics from an RGB image."""
    resized = rgb_img.resize((384, 384), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Sharpness via Laplacian variance
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_norm = min(1.0, lap_var / 500.0)

    # Brightness & contrast
    brightness = float(np.mean(gray)) / 255.0
    contrast = float(np.std(gray)) / 128.0
    exposure_score = 1.0 - min(1.0, abs(brightness - 0.5) * 1.6)
    contrast_score = min(1.0, contrast)

    quality_score = round(
        0.45 * sharpness_norm + 0.30 * contrast_score + 0.25 * exposure_score,
        4,
    )

    # Edge density (architectural/structural complexity proxy)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = round(float(np.mean(edges > 0)), 4)

    # HSV semantic color-band ratios (objective pixel proportions)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    vegetation_ratio = round(float(np.mean((h >= 30) & (h <= 90) & (s >= 40) & (v >= 35))), 4)
    sky_water_ratio = round(float(np.mean((h >= 95) & (h <= 130) & (s >= 35) & (v >= 70))), 4)
    warm_arid_ratio = round(float(np.mean(((h <= 25) | (h >= 165)) & (s >= 45) & (v >= 60))), 4)
    neutral_built_ratio = round(float(np.mean(s < 40)), 4)

    # Dominant RGB palette (3 clusters via fast quantization)
    pixels = arr.reshape(-1, 3).astype(np.float32)
    step = max(1, len(pixels) // 4000)
    sample = pixels[::step]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centers = cv2.kmeans(sample, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    dominant_colors: List[str] = [
        f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}" for c in centers
    ]

    return {
        "sharpness_laplacian": round(lap_var, 2),
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "quality_score": quality_score,
        "edge_density": edge_density,
        "vegetation_ratio": vegetation_ratio,
        "sky_water_ratio": sky_water_ratio,
        "warm_arid_ratio": warm_arid_ratio,
        "neutral_built_ratio": neutral_built_ratio,
        "dominant_colors": dominant_colors,
    }


def save_sanitized_image(sanitized_bytes: bytes, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(sanitized_bytes)
