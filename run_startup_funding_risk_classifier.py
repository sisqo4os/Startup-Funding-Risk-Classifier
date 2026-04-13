#!/usr/bin/env python3
# =========================================================
# Model  119: Startup Funding Risk Classifier
# Domain : Finance & Crypto
# File   : startup_funding_risk_classifier.onnx
# Output : startup_risk_score
# =========================================================
# Assesses the risk level of investing in an early-stage startup from five due-diligence signals.
#
# Input features (shape [1, 5]):
#   [0] team_experience_inv            — 1 - combined_years_experience/20
#   [1] market_size_inv                — 1 - tam_log/12
#   [2] burn_rate_norm                 — Monthly burn / funding / 12
#   [3] competition_intensity          — Market competition 0–1
#   [4] revenue_traction_inv           — 1 - mrr/target_mrr
#
# Score < 0.5 → LOWER RISK ✅
# Score ≥ 0.5 → HIGHER RISK ⚠️
#
# Run : py run_startup_funding_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "startup_funding_risk_classifier.onnx")

print(f"\nLoading startup_funding_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGHER RISK ⚠️" if score >= 0.5 else "LOWER RISK ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Startup Funding Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Experienced team strong traction", "values": [0.1, 0.1, 0.2, 0.3, 0.1], "expected": "LOWER RISK"},
    {"label": "First-time founders burning fast", "values": [0.9, 0.5, 0.9, 0.7, 0.9], "expected": "HIGHER RISK"},
    {"label": "Moderate team competitive market", "values": [0.4, 0.3, 0.5, 0.6, 0.5], "expected": "HIGHER RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: team_experience_inv, market_size_inv, burn_rate_norm, competition_intensity, revenue_traction_inv\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
