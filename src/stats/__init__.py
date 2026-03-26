"""Statistical signal detection module for ADR mining."""

from .signal_detector import (
    SignalDetector,
    SignalDetectorConfig,
    BCPNNDetector,
    BCPNNConfig,
    build_2x2_table,
    calculate_prr,
    calculate_chi2,
    calculate_bcpnn_ic,
    classify_signal_bcpnn,
)

__all__ = [
    "SignalDetector",
    "SignalDetectorConfig",
    "BCPNNDetector",
    "BCPNNConfig",
    "build_2x2_table",
    "calculate_prr",
    "calculate_chi2",
    "calculate_bcpnn_ic",
    "classify_signal_bcpnn",
]
