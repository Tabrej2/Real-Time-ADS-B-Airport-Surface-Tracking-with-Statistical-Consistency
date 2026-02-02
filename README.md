Real-Time ADS-B Surface Tracking with ML-Calibrated Sensor Reliability

A lightweight research stack for airport surface tracking using ADS-B as the primary sensor and an optional simulated surface sensor (radar-like) whose reliability is adaptively calibrated by a small ML model.
Machine learning never predicts state; it only scales measurement covariance inside a Kalman filter, preserving interpretability and safety alignment.

The system is designed to answer a specific question:

Can uncertainty-aware tracking from ADS-B be made statistically consistent and robust under degraded surface sensing, without labels or ground radar truth?

Key Contributions

ADS-B–only surface tracking in a local ENU frame without ASDE-X / A-SMGCS inputs

State-transparent adaptive Kalman filtering where ML outputs a bounded reliability scalar (α)

Statistical consistency evaluation using Normalized Innovation Squared (NIS) and χ² bounds

Stress-tested generalization across noise, dropout, latency, and outliers

Realtime validation on unseen ADSB.lol streams (not just offline replay)

High-Level Architecture
ADSB.lol CSV / meta / raw
        ↓
Preprocess → ENU tracklets
        ↓
ADS-B CV Kalman Filter
(+ consistency-based Q inflation)
        ↓
Optional RTS smoother (reference)
        ↓
+----------------------+---------------------------+
|                      |                           |
Surface sensor sim     ML dataset builder          Stress sweeps
(noise/drop/lat/out)   features + log(alpha)       metrics / plots / JSON
|                      |                           |
v                      v                           v
Fusion engines      TinyMLP → α(t)          sweep_results / summary
- ADS-B only        (reliability scalar)    RMSE, p95, NIS, continuity
- Fixed R           R_eff = α · R_base
- ML-adaptive R

Design Philosophy (Important)

No end-to-end learning

No ML state prediction

Kalman filter remains the estimator of record

ML is limited to mitigation, not decision-making

Every adaptive behavior is auditable and logged

This mirrors how adaptive logic is introduced in certifiable tracking systems.

Components (What Lives Where)

main.py – Modular CLI (import-csv, preprocess, reference, train-ml, sweep)

src/preprocess/ – ENU conversion, tracklet segmentation, consistency-aware reference builder

src/sim/surface_sensor_simulator.py – Configurable surface sensor degradation model

src/filter/fusion.py – Asynchronous fusion with:

explicit Mahalanobis outlier detection

fixed-R and ML-adaptive-R modes

src/ml/

features.py – innovation-based features (full / minimal)

model.py – TinyMLP regressing log(α)

train.py – replay-based training from simulated degradations

src/experiments/sweep_runner.py – Stress sweeps and metric aggregation

test.py – Realtime ADSB.lol harness comparing fixed vs ML fusion

What the ML Model Actually Does

Input (per usable update):

Normalized Innovation Squared (NIS)

Δt since last surface sensor update

Ground speed

Optional SNR proxy

Output:

log(alpha) → bounded to [α_min, α_max]

Usage:

R_eff = alpha · R_base


That’s it.
No state, velocity, or acceleration is ever learned.

Evaluation Metrics (Why These Matter)

Beyond standard error metrics, the system evaluates filter correctness, not just accuracy.

Accuracy

RMSE (meters)

95th percentile error (p95)

Max error

Track continuity

Statistical Consistency

NIS mean

NIS 95th percentile

Fraction of time NIS ∈ χ² bounds

This answers:

Is the filter honest about its uncertainty?

Results Summary (Representative Airport Sweep)

Average across stress sweeps (noise, dropout, latency, outliers):

Metric	Fixed Covariance	ML-Adaptive Covariance
RMSE (m)	9.39	5.72
p95 Error (m)	14.47	8.78
Max Error (m)	15.51	9.40
NIS Mean	16.06	8.69
NIS p95	52.44	31.38
NIS In-Bounds Fraction	0.37	0.50
Track Continuity	1.00	1.00

Relative improvement vs fixed baseline:

~39% RMSE reduction

~40% p95 reduction

~46% reduction in NIS mean

~37% increase in statistical consistency

Interpreting the Results (Important Nuance)

Fixed-covariance filters are over-confident under degradation

ML does not make tracks smoother by cheating—it:

inflates uncertainty when innovation consistency breaks

brings NIS distributions closer to χ² expectations

Accuracy improves because the filter stops trusting bad measurements

This is the correct failure mode for safety-critical tracking.

Realtime Validation (Unseen Data)

test.py runs the same fusion engines on live ADSB.lol data:

Fixed vs ML-adaptive tracked side-by-side

Same metrics computed on rolling buffers

NIS plots confirm:

fixed filter remains over-confident

ML-adaptive filter maintains bounded consistency

This confirms generalization beyond the offline dataset.

Limitations & Future Work

Surface sensor simulator is idealized (no clutter, simple latency model)

ADS-B dropouts vary by geography and receiver density

ML model intentionally small; focus is interpretability, not SOTA accuracy

Future extensions:

IMM (CV ↔ CA) reference

runway-aligned frames

incursion risk scoring