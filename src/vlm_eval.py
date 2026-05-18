"""VLM-Based Automated Quality Assessment for Industrial Defect Images.

Implements the VLM evaluation protocol from:
"Frequency-Discrepancy Scoring and VLM-Based Evaluation for Industrial Defect Generation"

Evaluated VLMs:
    - Claude-3.5-Sonnet (ρ=0.60 vs human, 100% valid, best reliability)
    - GPT-4o (ρ=0.54, best rating distribution)
    - Gemini-3-Flash (ρ=0.73, best correlation, 32% invalid)
    - Qwen-VL-Max (ρ=0.48, most conservative)

Usage:
    rater = VLMRater(api_key="...", model="gpt-4o")
    score, justification = rater.rate("path/to/image.png")
"""

import base64
import json
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image


# Standardized 1-5 rubric aligned with human rating protocol
RATING_PROMPT = """You are evaluating industrial defect images for quality. Rate on a scale of 1-5:

5 (Excellent): Looks like a real defect photo. No visible artifacts, natural defect shape, perfect background blending. Fully usable for training.

4 (Good): Overall good quality with minor imperfections. Slight artifacts visible only on close inspection. Still suitable for training.

3 (Fair): Noticeable quality issues but the defect is still identifiable. Visible artifacts (blur, noise, color shift, grid patterns). Marginally usable for training.

2 (Poor): Serious quality problems. Defect is hard to identify due to artifacts. Structure distortion, obvious "pasted-on" look. Not recommended for training.

1 (Very Poor): Completely unusable. Defect invisible or image destroyed by artifacts (extreme noise, pure color blocks, complete structural failure).

Key artifacts to check: checkerboard patterns, unnatural blur/smear, color mismatch, structural distortion, noise patches, visible seams/boundaries, repeated textures, JPEG block artifacts (8x8 blocks).

Reply with ONLY the number (1-5) and a brief 3-5 word justification.
Example: "4 - slight blur on edges"
Example: "2 - severe checkerboard artifacts"
Example: "5 - indistinguishable from real\""""


def encode_image(path_or_image, max_size: int = 1024) -> str:
    """Encode image to base64 data URI string.

    Args:
        path_or_image: File path or PIL Image.
        max_size: Maximum dimension (resize if larger).
    """
    if isinstance(path_or_image, (str, Path)):
        img = Image.open(path_or_image).convert("RGB")
    else:
        img = path_or_image.convert("RGB")

    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_vlm_response(text: str) -> Tuple[Optional[int], str]:
    """Parse VLM response, extracting rating (1-5) and justification.

    Returns:
        (rating, justification) — rating is None if unparseable (invalid).
    """
    text = text.strip()

    # Try "N - text" pattern
    m = re.match(r'^\s*(\d)\s*[-–—:]\s*(.+)', text)
    if m:
        rating = int(m.group(1))
        if 1 <= rating <= 5:
            return rating, m.group(2).strip()

    # Try bare number
    m = re.match(r'^\s*(\d)\s*$', text)
    if m:
        rating = int(m.group(1))
        if 1 <= rating <= 5:
            return rating, ""

    # Try finding a number anywhere
    nums = re.findall(r'\b([1-5])\b', text)
    if nums:
        return int(nums[0]), text

    return None, text


class VLMRater:
    """Generic VLM quality rater using OpenAI-compatible API.

    Args:
        api_key: API key for the service.
        base_url: API base URL (default: OpenAI).
        model: Model name (e.g., "gpt-4o", "claude-3-5-sonnet").
        temperature: Sampling temperature (default 0 for reproducibility).
        max_retries: Retry count for transient failures.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_retries: int = 3,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def _call_api(self, image_b64: str, prompt: str = RATING_PROMPT) -> str:
        """Single API call with retry logic."""
        import urllib.request
        import urllib.error

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    ],
                }
            ],
            "temperature": self.temperature,
            "max_tokens": 16,
        }

        data = json.dumps(payload).encode("utf-8")
        last_error = None

        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=data,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                    },
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    result = json.loads(resp.read().decode())
                return result["choices"][0]["message"]["content"]
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

        raise RuntimeError(f"API call failed after {self.max_retries} retries: {last_error}")

    def rate(self, image) -> Tuple[Optional[int], str]:
        """Rate a single image. Returns (rating 1-5 or None, justification)."""
        image_b64 = encode_image(image)
        response = self._call_api(image_b64)
        return parse_vlm_response(response)

    def rate_batch(self, images, verbose: bool = True) -> Dict:
        """Rate multiple images. Returns dict with results and metadata.

        Args:
            images: List of file paths or PIL Images.
            verbose: Print progress.

        Returns:
            {
                "per_image": [{rating, justification, image_path}, ...],
                "stats": {mean, std, n_valid, invalid_rate, distribution},
                "model": str,
                "n_total": int,
            }
        """
        results = []
        for i, img in enumerate(images):
            rating, justification = self.rate(img)
            results.append({
                "index": i,
                "rating": rating,
                "justification": justification,
                "valid": rating is not None,
                "image_path": str(img) if isinstance(img, (str, Path)) else None,
            })
            if verbose and (i + 1) % 10 == 0:
                print(f"  Rated {i + 1}/{len(images)}...")

        valid_ratings = [r["rating"] for r in results if r["valid"]]
        dist = {i: 0 for i in range(1, 6)}
        for r in valid_ratings:
            dist[r] += 1

        return {
            "per_image": results,
            "stats": {
                "mean": float(np.mean(valid_ratings)) if valid_ratings else None,
                "std": float(np.std(valid_ratings)) if valid_ratings else None,
                "n_valid": len(valid_ratings),
                "n_invalid": len(results) - len(valid_ratings),
                "invalid_rate": (len(results) - len(valid_ratings)) / len(results),
                "distribution": dist,
            },
            "model": self.model,
            "n_total": len(results),
        }
