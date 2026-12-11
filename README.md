# ML-Sandbox-Studio · Interactive Browser Visual ML Failure Explorer

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-3%20Pytest%20Passing-brightgreen.svg)]()
[![Zero Setup Web App](https://img.shields.io/badge/Browser-HTML5%20Canvas%20App-0EA5E9.svg)](index.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Three classic machine learning intuition traps—interactive in HTML5 Canvas (`index.html`) and verified with deterministic Python benchmarks (`pytest`).**

![Three Visual ML Failure Modes](assets/three_ml_traps.png)

---

## Verified Numerical Benchmarks

### 1. Narrow Ravine Optimization (`f(x, y) = 0.08x² + 4.0y²`, 60 Steps)
* **Vanilla SGD:** Final loss `0.02681` (oscillates along steep `y` axis)
* **Adam:** Final loss `0.01461`
* **Heavy-Ball Momentum:** Final loss **`0.00013`**

### 2. Rare-Event Accuracy Illusion (`5%` Positive Prevalence, 1,000 Samples)
* **Majority Baseline:** `95.0%` Accuracy · `0.0%` Recall
* **Default Threshold (`0.50`):** `95.50%` Accuracy · only **`16.00%` Recall** (`F1 = 0.262`)
* **Tuned Threshold (`0.35`):** `96.20%` Accuracy · **`62.00%` Recall** (`F1 = 0.620`)
* **High-Capture Threshold (`0.25`):** **`90.00%` Recall** (`30.61%` Precision, `F1 = 0.457`)

### 3. Polynomial Overfitting vs L2 Ridge (`n_train = 14`, Degree 1 → 11)
* **Degree 11 (Unregularized):** Train RMSE drops to `0.0649`, while Test RMSE climbs to **`0.4688`**
* **Degree 11 (`L2 Ridge, alpha=0.05`):** Test RMSE stabilizes at **`0.3640`**

---

## Quickstart

```bash
# Open interactive zero-setup HTML5 Canvas playground
start index.html

# Or run Python benchmark suite & pytest
pip install -r requirements.txt
py generate_visuals.py
py -m pytest -v
```
