"""Frequency Discrepancy Score (FQS): Mahalanobis distance in 67-dim FFT+DWT space.

Core implementation from "Frequency-Discrepancy Scoring and VLM-Based Evaluation
for Industrial Defect Generation" (2025).

FQS measures how far an image's frequency-domain features deviate from a
per-category normal-image centroid. It is designed for *within-pipeline*
frequency-discrepancy monitoring — not universal quality assessment.

Usage:
    # Calibration (once per category)
    calib = FQS.compute_calibration(normal_images)
    calib.save("calibration/mvtec_bottle.npz")

    # Scoring
    fqs = FQSScorer("calibration/mvtec_bottle.npz")
    score = fqs.score(image)

Reference:
    FQS achieves AUROC=0.95 for real-vs-generated discrimination,
    runs in 14.6 ms/image on CPU (256×256), and requires only
    per-category normal-image statistics.
"""

import numpy as np
from typing import Optional, Dict, Union, List
from pathlib import Path
from PIL import Image
import pywt


def _to_gray(array: np.ndarray) -> np.ndarray:
    """Convert RGB to grayscale using luminance weights."""
    if array.ndim == 3:
        return 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
    return array


def extract_frequency_features(gray_image: np.ndarray) -> np.ndarray:
    """Extract 67-dimensional FFT+DWT frequency feature vector.

    Features:
        - 16 FFT radial band statistics (mean, std, 8 bands)
        - 16 FFT angular band statistics (8 sectors)
        - 2  FFT high/low frequency energy ratio
        - 2  FFT spectral skewness & kurtosis
        - 31 DWT statistics (3-level Haar decomposition, mean/var/p95/p5 per subband)

    Args:
        gray_image: 2D numpy array (H, W), values 0-255

    Returns:
        67-dim float32 feature vector
    """
    h, w = gray_image.shape
    fft = np.fft.fft2(gray_image)
    log_mag = np.log1p(np.abs(np.fft.fftshift(fft)))
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    max_r = min(cy, cx)
    theta = np.arctan2(y - cy, x - cx)

    features = []

    # Radial band statistics (16 dims)
    for i in range(8):
        mask = (r >= i * max_r / 8) & (r < (i + 1) * max_r / 8)
        features.extend([log_mag[mask].mean(), log_mag[mask].std()])

    # Angular sector sums (8 dims)
    for i in range(8):
        t_min = -np.pi + i * np.pi / 4
        t_max = -np.pi + (i + 1) * np.pi / 4
        mask = (theta >= t_min) & (theta < t_max) & (r > 5)
        features.append(log_mag[mask].sum() if mask.sum() > 0 else 0.0)

    # High/low energy ratio (1 dim)
    lf = log_mag[r < max_r * 0.3].sum() if (r < max_r * 0.3).sum() > 0 else 1e-10
    features.append(log_mag[r >= max_r * 0.3].sum() / lf)

    # Spectral shape (2 dims)
    fm = log_mag.flatten()
    features.append(float(np.mean((fm - fm.mean()) ** 3) / (fm.std() ** 3 + 1e-10)))
    features.append(float(np.mean((fm - fm.mean()) ** 4) / (fm.std() ** 4 + 1e-10)))

    # DWT 3-level Haar (31 dims)
    coeffs = pywt.wavedec2(gray_image, 'haar', level=3)
    for level, coeff in enumerate(coeffs):
        if level == 0:
            b = coeff
            features.extend([float(b.mean()), float(b.var()), float(b.max()), float(b.min())])
        else:
            for b in coeff:
                features.extend([
                    float(b.mean()), float(b.var()),
                    float(np.percentile(b, 95)), float(np.percentile(b, 5)),
                ])

    return np.array(features, dtype=np.float32)


class FQSCalibration:
    """Per-category calibration statistics (centroid + inverse covariance)."""

    def __init__(self, centroid: np.ndarray, cov_inv: np.ndarray):
        self.centroid = centroid.astype(np.float32)
        self.cov_inv = cov_inv.astype(np.float32)

    def mahalanobis(self, features: np.ndarray) -> float:
        """Compute Mahalanobis distance from the normal-image centroid."""
        diff = features - self.centroid
        return float(np.sqrt(max(0.0, diff @ self.cov_inv @ diff.T)))

    def save(self, path: str):
        np.savez_compressed(path, centroid=self.centroid, cov_inv=self.cov_inv)

    @classmethod
    def load(cls, path: str) -> "FQSCalibration":
        data = np.load(path)
        return cls(data["centroid"], data["cov_inv"])

    @classmethod
    def compute(cls, normal_images: List[np.ndarray],
               regularization: float = 1e-6) -> "FQSCalibration":
        """Compute calibration statistics from a set of normal (defect-free) images.

        Args:
            normal_images: List of 2D grayscale arrays from normal/training set.
            regularization: L2 regularization added to covariance diagonal.

        Returns:
            FQSCalibration with centroid and inverse covariance.

        Raises:
            ValueError: If fewer than 5 normal images provided (underdetermined covariance).
        """
        features = []
        for img in normal_images:
            gray = _to_gray(img) if img.ndim == 3 else img
            f = extract_frequency_features(gray)
            if not np.any(np.isnan(f)):
                features.append(f)

        if len(features) < 5:
            raise ValueError(
                f"Need at least 5 normal images for calibration, got {len(features)}"
            )

        X = np.array(features, dtype=np.float32)
        centroid = X.mean(axis=0)
        cov = np.cov(X, rowvar=False)
        cov_inv = np.linalg.inv(cov + np.eye(len(centroid)) * regularization)

        return cls(centroid, cov_inv)


class FQSScorer:
    """Fast FQS scorer for a single category with pre-computed calibration."""

    def __init__(self, calibration: Union[str, FQSCalibration]):
        if isinstance(calibration, str):
            self.calibration = FQSCalibration.load(calibration)
        else:
            self.calibration = calibration

    def score(self, image: Union[str, Image.Image, np.ndarray]) -> float:
        """Compute FQS for a single image.

        Args:
            image: File path, PIL Image, or numpy array (H,W) or (H,W,3).

        Returns:
            FQS score (higher = greater frequency discrepancy from normal).
        """
        if isinstance(image, str):
            image = Image.open(image)

        if isinstance(image, Image.Image):
            image = np.array(image.convert("RGB"))

        gray = _to_gray(image)
        features = extract_frequency_features(gray)
        return self.calibration.mahalanobis(features)

    def score_batch(self, images: List) -> np.ndarray:
        """Compute FQS for multiple images. Returns array of scores."""
        return np.array([self.score(img) for img in images])


class FQSMultiCategory:
    """Multi-category FQS scorer with per-category calibration lookup.

    Usage:
        fqs = FQSMultiCategory({
            "bottle": "calib/bottle.npz",
            "cable": "calib/cable.npz",
        })
        score = fqs.score(image, category="bottle")
    """

    def __init__(self, calibrations: Dict[str, Union[str, FQSCalibration]]):
        self.scorers = {}
        for cat, calib in calibrations.items():
            self.scorers[cat] = FQSScorer(calib)

    def score(self, image, category: str) -> float:
        if category not in self.scorers:
            raise KeyError(f"Category '{category}' not in calibration. Available: {list(self.scorers)}")
        return self.scorers[category].score(image)
