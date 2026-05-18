<p align="center">
  <h1 align="center">🔬 FADQD: Frequency-Aware Defect Quality Discriminator</h1>
  <p align="center">
    <b>Frequency-Discrepancy Scoring and VLM-Based Evaluation<br>for Industrial Defect Generation</b>
  </p>
  <p align="center">
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"></a>
    <a href="#"><img src="https://img.shields.io/badge/Python-3.8%2B-green.svg" alt="Python"></a>
    <img src="https://img.shields.io/badge/CPU-14.6ms/image-orange.svg" alt="Speed">
    <img src="https://img.shields.io/badge/Datasets-MVTec_VisA_BTAD-9cf.svg" alt="Datasets">
  </p>
</p>

---

## Why This Matters

> **The Blind Spot in Industrial Defect Generation**

Few-shot diffusion models can now synthesize plausible industrial defects from a single reference image. But **how do you evaluate whether the generated defect is any good?**

| Current Practice | Problem |
|:--|:--|
| Downstream detection AUROC | Conflates generator quality with detector capability |
| BRISQUE / NIQE (NR-IQA) | Designed for natural images; BRISQUE achieves near-chance AUROC=0.57 on our benchmark |
| CLIP-IQA | Semantic features mislead: AUROC=0.32, *below* chance |
| Human evaluation | Gold standard, but expensive (~$1/image), slow, hard to scale |

We provide a **two-pronged solution**: a fast frequency-domain metric for within-pipeline monitoring, and VLM-based automated raters for cross-method benchmarking.

---

## Key Results at a Glance

| Metric | Value | Context |
|:--|:--|:--|
| FQS AUROC (real vs generated) | **0.95** | Ranks 1st among 17 metrics (PIQE 0.87, NIQE 0.84, MUSIQ 0.79) |
| FQS Speed | **14.6 ms/image** | CPU-only, no GPU, no pretrained models |
| Cross-Dataset Transfer | **AUROC 0.76 (VisA) · 0.81 (BTAD)** | Zero-shot, no parameter adaptation |
| Claude-3.5-Sonnet vs Human | **ρ=0.60** | Exceeds mean human-human baseline (ρ=0.59) |
| VLM Cost | **~$0.001/image** | ~1000× cheaper than human annotation |
| Downstream Detection Gain | **+0.073 AUROC** | High-FQS selection improves detector in 9/10 categories |

---

## What is FQS?

**Frequency Discrepancy Score** measures how far an image deviates from normal industrial textures in a **67-dimensional FFT + DWT frequency feature space**. It computes the Mahalanobis distance from a per-category centroid estimated from defect-free training images.

<p align="center">
  <img src="figures/fig_iqa_comparison.pdf" width="90%" alt="IQA Benchmark">
</p>

### Design Principle

FQS is a **source-aware frequency-discrepancy scorer** — not a universal perceptual quality metric.

| Property | Meaning |
|:--|:--|
| ⚡ Training-free | Only requires per-category covariance estimation from normal images |
| 🎯 Within-pipeline reliable | ρ=+0.71–0.81 per guidance scale with human ratings |
| ⚠️ Signs flip across sources | ρ=+0.54 for generated, ρ=−0.51 for degraded (both valid within source) |
| 🔗 Calibrated for detection | High-FQS images improve downstream anomaly detection |

The sign-flip is not a bug — it reflects that Mahalanobis distance increases for both diffusion artifacts *and* signal degradation.

---

## Installation

```bash
git clone https://github.com/your-username/fadqd.git
cd fadqd
pip install -r requirements.txt
```

**Requirements:** NumPy, SciPy, Pillow, PyWavelets (CPU-only, no GPU needed for FQS).

---

## Quick Start

### 1. Compute FQS

```python
import numpy as np
from PIL import Image
from src.fqs import FQSCalibration, FQSScorer, extract_frequency_features

# Step A: Calibrate from normal images (once per category)
normal_images = [np.array(Image.open(f)) for f in normal_image_paths]
calibration = FQSCalibration.compute(normal_images)
calibration.save("calibration/bottle.npz")

# Step B: Score any image
scorer = FQSScorer("calibration/bottle.npz")
score = scorer.score("defect_image.png")
print(f"FQS: {score:.3f}")  # Higher = greater frequency discrepancy

# Step C: Batch scoring
scores = scorer.score_batch(["img1.png", "img2.png", "img3.png"])
```

### 2. Run VLM Evaluation

```python
from src.vlm_eval import VLMRater

rater = VLMRater(
    api_key="your-api-key",
    base_url="https://api.openai.com/v1",
    model="gpt-4o",
    temperature=0.0,
)

rating, justification = rater.rate("defect_image.png")
print(f"Rating: {rating}/5 — {justification}")

# Batch evaluate
results = rater.rate_batch(["img1.png", "img2.png", ...])
print(f"Mean: {results['stats']['mean']:.2f}, Valid: {results['stats']['n_valid']}/{results['stats']['n_total']}")
```

### 3. Multi-Category FQS

```python
from src.fqs import FQSMultiCategory

fqs = FQSMultiCategory({
    "bottle": "calib/bottle.npz",
    "cable": "calib/cable.npz",
    "capsule": "calib/capsule.npz",
})
score = fqs.score(image, category="bottle")
```

---

## Repository Structure

```
fadqd/
├── src/
│   ├── fqs.py                 # Core FQS computation (FFT+DWT features, Mahalanobis scoring)
│   └── vlm_eval.py            # VLM evaluation protocol (prompt, scoring, batch)
├── data/
│   ├── human_ratings.json     # 100 images × 3 human raters (anonymized)
│   ├── vlm_multi_model_results.json  # GPT-4o / Claude / Gemini / Qwen-VL results
│   ├── iqa_benchmark.json     # Full IQA comparison (17 metrics)
│   ├── calibration_results.json     # E8 degradation study (13,888 measurements)
│   ├── cross_dataset_results.json   # VisA + BTAD cross-dataset evaluation
│   └── RATING_GUIDE.md        # Human rating protocol (1-5 rubric with examples)
├── figures/                   # Paper figures
├── paper/                     # arXiv preprint
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Experiments Overview

| # | Experiment | Key Finding |
|:--|:--|:--|
| E1 | Human Perception Analysis | FQS ρ sign flips by source type; within-pipeline ρ=+0.71–0.81 |
| E2 | Cross-Generator Generalization | FQS fails across architectures (SD→DualAnoDiff: 25.9% accuracy) |
| E3 | Defect-Type Disentanglement | Within-type accuracy (91.6%) ≈ global (91.3%), FQS is type-agnostic |
| E4 | Representation Ablation | FFT+DWT (92.4%) > FFT-only (90.8%) > DWT-only (89.6%) > RGB (67.9%) |
| E5 | Frequency Forensic Evidence | Mid-high frequency bands show systematic real-vs-generated deviations |
| E6 | Partial Correlation | FQS signal complementary to spatial detector in 7/10 categories |
| E7 | IQA Benchmark | FQS ranks 1st of 17 metrics (AUROC=0.95); CLIP-IQA below chance |
| E8 | Calibration & Degradation | FQS monotonically increases with severity (mean ρ=+0.53, 30/30 positive) |
| E9 | VLM Quality Raters | Claude-3.5-Sonnet: ρ=0.60, 100% valid; Gemini: ρ=0.73, 32% invalid |
| E10 | Cross-Dataset | VisA AUROC=0.761 (12 cats), BTAD AUROC=0.814 (3 cats) |
| E11 | Downstream Detection | High-FQS beats Low-FQS in 9/10 categories (mean Δ=+0.073 AUROC) |

<p align="center">
  <img src="figures/fig_fqs_human_scatter.pdf" width="45%" alt="FQS vs Human">
  <img src="figures/fig_vlm_comparison.pdf" width="45%" alt="VLM Comparison">
</p>

---

## VLM Evaluation Protocol

All VLMs use the same 1–5 rubric aligned with human raters:

| Score | Label | Description |
|:--|:--|:--|
| 5 | Excellent | Indistinguishable from real defect photo |
| 4 | Good | Minor imperfections, still suitable for training |
| 3 | Fair | Noticeable artifacts, defect still identifiable |
| 2 | Poor | Serious quality problems, defect hard to identify |
| 1 | Very Poor | Completely unusable, defect destroyed by artifacts |

Full rubric with artifact descriptions and category-specific guidance in [data/RATING_GUIDE.md](data/RATING_GUIDE.md).

---

## VLM Comparison

| Rater | Spearman ρ | Mean | σ | Valid % |
|:--|:--|:--|:--|:--|
| **Gemini-3-Flash** ⚠️ | 0.73 [0.62,0.81] | 3.29 | 1.51 | 68% |
| **Claude-3.5-Sonnet** ✓ | 0.60 [0.45,0.73] | 3.39 | 1.16 | **100%** |
| GPT-4o | 0.54 [0.41,0.65] | 3.46 | 0.99 | 100% |
| Qwen-VL-Max | 0.48 [0.30,0.63] | 2.85 | 1.37 | 99% |
| *Human-Human (mean)* | *0.59* | — | — | — |

> ⚠️ Gemini achieves the highest numeric correlation but refuses/no-parse on 32% of images. Claude-3.5-Sonnet provides the best reliability.

---

## Datasets Evaluated

| Dataset | Categories | FQS AUROC | Notes |
|:--|:--|:--|:--|
| **MVTec AD** | 15 | 0.702 (defect vs normal) | Primary benchmark, 256×256 |
| **VisA** | 12 | 0.761 (overall) | Macaroni = challenging (AUROC 0.39–0.59) |
| **BTAD** | 3 | 0.814 (overall) | Best per-category transfer |

---

## Practical Recommendations

| Use Case | Recommended Tool |
|:--|:--|
| Within-pipeline quality monitoring | **FQS** — fast, CPU-only, per-category calibration |
| Cross-method benchmarking | **Claude-3.5-Sonnet** — reliable, human-aligned |
| Production deployment with strict budget | **FQS** — 14.6 ms/image, no API costs |
| Comparing different generators | **Multi-VLM ensemble** — best generalization |

---

## Limitations (Honest Assessment)

1. **FQS is source-aware**, not universal. Correlation sign flips across image sources.
2. **Human baseline is small** (3 raters, 100 images, ICC=0.55). VLM-human ρ values should be interpreted cautiously.
3. **Generator-specific.** FQS calibrated on SD inpainting does not transfer to DualAnoDiff.
4. **Texture-dominant failure mode.** Categories where defects are subtle shape deformations (e.g., VisA macaroni) challenge FQS.

See the paper for a complete discussion.

---

## Citation

```bibtex
@article{jiang2025fadqd,
  title={Frequency-Discrepancy Scoring and VLM-Based Evaluation for Industrial Defect Generation},
  author={Jiang, Ruibo and Chen, Jiaxin and Liu, Shouqiang},
  note={Under review},
  year={2025}
}
```

---

## Related Work

- **SeaS** ([arXiv:2410.14987](https://arxiv.org/abs/2410.14987)) — Few-shot industrial anomaly generation with separation and sharing
- **AnomalyDiffusion** ([arXiv:2312.05767](https://arxiv.org/abs/2312.05767)) — Diffusion-based few-shot anomaly generation
- **DualAnoDiff** ([arXiv:2408.13509](https://arxiv.org/abs/2408.13509)) — Dual-interrelated diffusion for anomaly generation
- **MVTec AD** ([CVPR 2019](https://www.mvtec.com/company/research/datasets/mvtec-ad)) — Benchmark dataset for anomaly detection

---

<p align="center">
  <sub>South China Normal University, School of Artificial Intelligence</sub>
</p>
