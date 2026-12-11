"""
FiberPulse configuration and physical / economic assumptions.

Every optical loss, noise, and cost figure in this file is an explicit
engineering assumption for the simulated PON environment.
"""

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Optical Power Budget Assumptions (Simulated GPON / XGS-PON)
# ---------------------------------------------------------------------------
OLT_TX_POWER_DBM: float = 4.0          # Assumed OLT launch power (dBm)
FIBER_LOSS_DB_PER_KM: float = 0.35     # Assumed single-mode fiber loss (dB/km)
SPLITTER_LOSS_1_8_DB: float = 10.5     # Assumed 1:8 passive splitter loss (dB)
SPLITTER_LOSS_1_32_DB: float = 17.0    # Assumed 1:32 passive splitter loss (dB)
CONNECTOR_SPLICE_LOSS_DB: float = 1.0  # Assumed total splice/connector loss (dB)

ONT_LOS_FLOOR_DBM: float = -40.0       # Receiver Loss-of-Signal floor (dBm)
ONT_SENSITIVITY_DBM: float = -28.0     # Typical ONT minimum clean Rx power (dBm)

# ---------------------------------------------------------------------------
# Topology Assumptions
# ---------------------------------------------------------------------------
DEFAULT_SEED: int = 42
NUM_FEEDER_SPLITTERS: int = 8          # Primary 1:8 splitters under OLT
NUM_DIST_PER_FEEDER: int = 8           # Secondary 1:8 splitters per primary (64 total)
TARGET_ONT_COUNT: int = 500            # ~500 ONTs distributed across 64 branches

# Synthetic map center (urban access neighborhood grid)
MAP_CENTER_LAT: float = 12.9716
MAP_CENTER_LON: float = 77.5946

# ---------------------------------------------------------------------------
# Telemetry & Simulation Assumptions
# ---------------------------------------------------------------------------
TELEMETRY_INTERVAL_MIN: int = 1        # One sample per minute per ONT
DEFAULT_DURATION_MIN: int = 120        # 2-hour window per scenario
BASELINE_NOISE_STD_DB: float = 0.25    # Gaussian Rx power measurement noise (dB)
BASELINE_FEC_MEAN: float = 2.0         # Normal background FEC error count / min

EVENT_TYPES = (
    "no_event",
    "fiber_cut",
    "water_ingress",
    "heat_drift",
    "construction_vibration",
)

# ---------------------------------------------------------------------------
# Detection, Localization & Confidence Assumptions (Phase 2)
# ---------------------------------------------------------------------------
ROLLING_WINDOW_MIN: int = 5            # Rolling window for per-ONT feature extraction
BASELINE_WARMUP_MIN: int = 20          # Initial healthy minutes used as ONT baseline
ONT_ANOMALY_CONTAMINATION: float = 0.04
BRANCH_ALERT_FRACTION: float = 0.45    # Min fraction of ONTs on a branch to trigger alert
MIN_ALERT_ONTS: int = 2                # Guard against single-home power outage / noise

# Reference expected Rx drop (dB) used in the Sensing Confidence Score formula
CONFIDENCE_REF_DROP_DB: float = 3.0
CONFIDENCE_TARGET_ONTS: int = 8        # Ideal ONT count per 1:8 distribution branch

# ---------------------------------------------------------------------------
# Cost Comparison Assumptions (USD) - Clearly labeled as assumptions in UI
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CostAssumptions:
    """Editable economic assumptions comparing dedicated interrogators vs FiberPulse."""
    interrogator_unit_usd: float = 12000.0   # Dedicated OTDR/interrogator hardware per unit
    install_per_branch_usd: float = 1500.0   # Field install & optical tap per branch
    annual_maint_pct: float = 0.10           # Annual hardware maintenance (% of CapEx)
    fiberpulse_server_usd: float = 3000.0    # Software deployment on existing domain server
    fiberpulse_annual_ops_usd: float = 1200.0


DEFAULT_COSTS = CostAssumptions()
