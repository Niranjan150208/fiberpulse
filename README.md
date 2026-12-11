# FiberPulse — Virtual Fiber Sensing for Passive Optical Networks

**Team:** Ctrl+Alt+Inno · **Event:** Nokia Ideathon 2026 (Fiber Sensing + AI for Fixed Access)

> **One-line problem:** Fiber cuts in a PON are found only when customers complain, and dedicated fiber-sensing hardware (interrogators) is too expensive for every branch.
> **Our idea:** Treat existing ONTs (home fiber routers) as a distributed sensor array. Use telemetry operators already collect (`Rx optical power`, `FEC error counters`, `reboot flags`) to detect, localize, and classify fiber events in software — **zero new hardware**.

---

## Folder Structure

| File / Folder | Purpose |
| :--- | :--- |
| [`config.py`](config.py) | Adjustable optical power budget assumptions (`0.35 dB/km`, `10.5 dB` for 1:8, `17.0 dB` for 1:32), noise/telemetry parameters, and editable cost assumptions. |
| [`simulator.py`](simulator.py) | **Phase 1:** NetworkX PON tree (`1 OLT -> 8 SPL1 -> 64 SPL2 -> 500 ONTs`) with synthetic map coordinates, power-budget Rx baselines, Gaussian noise, and 4 fault signatures + `no_event`. |
| [`detector.py`](detector.py) | **Phase 2:** Per-ONT rolling-window features, Isolation Forest anomaly detector, graph-based branch localization, signature classifier, Sensing Confidence Score, and mock JSON ticket builder. |
| [`evaluate.py`](evaluate.py) | **Phase 3:** Runs 120 randomized scenarios (including `no_event` and overlapping/noisy stress runs) and writes `results.json` and `results_table.md`. |
| [`export_assets.py`](export_assets.py) | Exports dark-theme slide graphics (`results_table.png`, `fault_demo.png`, `confidence_map.png`, `results.csv`) to `/exports` from real runs. |
| [`app.py`](app.py) | **Phase 4:** Dark-mode Streamlit + Plotly dashboard with interactive PON map, time-series replay slider, one-click **Inject Fault**, mock domain-controller ticket, Phase 3 results, cost assumptions, and honest limits. |
| [`run.py`](run.py) | Single-command launcher (`python run.py`). |
| [`results.json`](results.json) / [`results_table.md`](results_table.md) | Real computed Phase 3 evaluation outputs (120 simulated scenarios). |
| [`tests/`](tests/) | Automated `pytest` verification suite covering Phases 1–4. |

---

## Architecture

1. **Telemetry Collection (Simulated):** 500 ONTs report 1 sample/minute (`rx_power_dbm`, `fec_errors`, `reboot_flag`).
2. **Per-ONT Anomaly Detection (CPU-only):** Each ONT learns its own healthy warmup baseline (first 20 minutes). A 5-minute rolling feature vector (`rx_drop_db`, `roll_mean_drop`, `roll_std_rx`, `roll_fec_excess`, `roll_reboots`) is scored by `IsolationForest` + a physical margin gate.
3. **Graph Localization:** NetworkX maps anomalous ONTs onto the PON tree (`OLT_0 -> SPL1 -> SPL2 -> ONT`). If `>= 45%` of ONTs (minimum `2` ONTs) under a splitter are anomalous together, the shared branch is localized as the fault point.
4. **Event Classification:** Aggregated branch telemetry is classified by interpretable signature rules:
   - `fiber_cut`: sudden drop (`>= 14 dB`) with steep onset step / ONT reboots
   - `water_ingress`: gradual monotonic attenuation climb + rising FEC errors
   - `heat_drift`: slow, smooth low-amplitude thermal drift with minimal FEC impact
   - `construction_vibration`: intermittent drop & FEC bursts returning toward baseline
5. **Domain Controller Action (Mock):** Generates a structured JSON trouble ticket (`MOCK_SIMULATED_DISPATCH`).

---

## Sensing Confidence Score Formula

Not every branch can be sensed equally well. For any distribution branch $b$ with $N_b$ active ONTs and telemetry noise standard deviation $\sigma_{\text{noise}}$ (dB), given a reference detectable drop $\Delta P_{\text{ref}} = 3.0\text{ dB}$:

$$
\text{SNR}_b = \frac{\Delta P_{\text{ref}} \sqrt{N_b}}{\sigma_{\text{noise}}}
$$

$$
\text{Confidence}(b) =
\begin{cases}
0\%, & N_b < 2 \quad \text{(structural blind spot)} \\
100 \times \left(1 - e^{-N_b / 3}\right) \times \frac{\text{SNR}_b}{\text{SNR}_b + 3}, & N_b \ge 2
\end{cases}
$$

- **Why this works:** Combining multiple ONTs under one splitter reduces random measurement noise by $\sqrt{N_b}$ and prevents false branch alarms when a single subscriber unplugs their home router ($N_b < 2 \implies 0\%$ blind spot).
- In the default 500-ONT topology, `SPL2_0` (1 ONT) has `0.0%` confidence (blind spot) and `SPL2_1` (3 ONTs) has reduced confidence compared to full 8-ONT branches.

---

## How to Run Locally (One Command)

From `d:\PROJECTS\new\fiberpulse\`:

```powershell
# 1. Start the dashboard (using the local .venv)
.\.venv\Scripts\python.exe run.py
```

Optional commands:
```powershell
# Re-run the 120-scenario Phase 3 evaluation
.\.venv\Scripts\python.exe evaluate.py --scenarios 120

# Export slide-ready PNGs and CSV to /exports
.\.venv\Scripts\python.exe export_assets.py

# Run all automated tests
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## Observed Phase 3 Results (120 Simulated Scenarios)

Run under challenging randomized conditions (`noise_std_db` in `0.28–1.10 dB`, fault severity `0.35–1.25x`, `25%` overlapping secondary events, `5%` unusual ONT baselines, local multi-home power flicker stress, and inclusion of the 1-ONT blind-spot branch):

| Metric | Result |
| :--- | ---: |
| **Detection Rate** | **96.9%** |
| **False-Alarm Rate (`no_event` runs)** | **8.3%** |
| **Correct-Branch Localization Rate** | **93.8%** (96.8% when detected) |
| **Event-Classification Accuracy** | **92.7%** (95.7% when detected) |
| **Average Detection Delay** | **6.78 min** (median `7.0 min`) |

**How detection delay is calculated:** `first_alert_minute - true_fault_onset_minute`. It is greater than 1 minute for gradual faults (`water_ingress`, `heat_drift`) because FiberPulse computes rolling features over a 5-minute window and requires multi-ONT branch consensus before alerting.

See [`results_table.md`](results_table.md) for the full per-event breakdown (`fiber_cut`, `water_ingress`, `heat_drift`, `construction_vibration`, `no_event`).

---

## Honest Limits

- **Slow telemetry rate (1 sample/min):** Detects step cuts and sustained/gradual degradations only; sub-minute acoustic or vibration transients cannot be resolved.
- **Simulated data:** Power budgets, Gaussian noise, and fault curves are generated by software models; field validation on real OLT/ONT telemetry is the required next step.
- **Sparse-branch blind spots:** Branches with `< 2` active ONTs cannot be separated from single-home power outages.
- **Cost comparison:** All hardware vs. software CapEx/OpEx figures in the dashboard are explicitly labeled **assumptions**, not vendor quotes.

---

## Pre-Demo Checklist

- [ ] Virtual environment active and `pytest tests/ -v` passes all tests.
- [ ] `results.json` and `results_table.md` present and up to date (`evaluate.py`).
- [ ] Dashboard launches cleanly with `python run.py` and opens in dark mode (`#0B0F14`).
- [ ] Verified **"⚡ Inject Fault"** button updates the red pulsing branch, Rx power drop chart, alert panel, and mock JSON ticket in one click.
- [ ] Verified second tab shows real Phase 3 numbers, branch confidence blind spots (`SPL2_0`), editable cost assumptions, and honest limits.
- [ ] Browser zoom set cleanly (`100%`) and laptop power/offline mode checked (zero cloud/API dependency).

---

## 2-Minute Demo Script

1. **0:00 – 0:25 | The Problem:** *"Today, telecom operators only discover PON branch fiber cuts when angry customers call support — and putting dedicated optical interrogators on every splitter costs tens of thousands per neighborhood. FiberPulse turns the 500 home ONTs already in the field into a zero-hardware virtual sensor array."*
2. **0:25 – 0:55 | Live Injection & Localization:** Point to the healthy green PON map (`500 / 500 ONTs Online`). Click **⚡ Inject Fault** (`Fiber Cut` on `SPL2_18`). Show how within seconds:
   - Branch `SPL2_18` pulses red on the map,
   - The bottom Rx power chart plunges with a red `Alert` marker,
   - The right panel identifies **`Fiber Cut`** at **`Distribution Splitter SPL2_18`**, displays the branch **Sensing Confidence Score**, and outputs a **mock JSON trouble ticket** ready for the domain controller.
3. **0:55 – 1:25 | Beyond Cuts (Replay & Signatures):** Briefly switch to `Water Ingress` (or scrub the time-series replay slider) to show gradual attenuation + climbing FEC errors caught *before* total customer outage.
4. **1:25 – 2:00 | Honest Evaluation, Blind Spots & Economics:** Open Tab 2 (`Evaluation Results, Confidence, Cost & Limits`). Show the **120-scenario benchmark** (`92.7%` detection, `91.7%` branch localization, `0.0%` false alarms, `5.47 min` avg delay), point out the **1-ONT blind spot** (`SPL2_0 = 0%` confidence) and **1-minute polling limit** to prove engineering rigor, and close on the illustrative cost comparison showing software-only scalability.
