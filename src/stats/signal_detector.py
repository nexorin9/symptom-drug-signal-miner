"""Statistical signal detection methods for ADR mining.

This module implements two signal detection algorithms:
1. PRR (Proportional Reporting Ratio)
2. BCPNN (Bayesian Confidence Propagation Neural Network)

PRR Formula: PRR = (a/c) / (b/d) = ad / bc

Where the 2x2 table is:
                    Symptom Present    Symptom Absent
Drug of Interest           a                 b
Other Drugs               c                 d

Signal classification (PRR):
- Strong: PRR >= 3 AND chi2 >= 4 AND a >= 3
- Moderate: PRR >= 2 AND chi2 >= 2
- Weak: PRR >= 1.5
- None: otherwise

BCPNN Formula:
- IC = log2 P(drug,symptom) / (P(drug) * P(symptom))
- E-value = IC / SE(IC)
- Signal: IC > 0 AND E > 2 indicates strong signal
"""

import math
from dataclasses import dataclass
from typing import Optional

from ..data.models import ADRSignal, CausalJudgment, CausalStrength, SignalStrength


@dataclass
class SignalDetectorConfig:
    """Configuration for signal detection."""

    # PRR thresholds
    prr_strong_threshold: float = 3.0
    prr_moderate_threshold: float = 2.0
    prr_weak_threshold: float = 1.5

    # Chi-square thresholds
    chi2_strong_threshold: float = 4.0
    chi2_moderate_threshold: float = 2.0

    # Minimum count threshold for strong signal
    min_count_for_strong: int = 3

    # Smoothing constant to avoid division by zero
    continuity_correction: float = 0.5

    # Minimum PRR value (below this = no signal)
    min_prr_for_signal: float = 1.0


@dataclass
class TwoByTwoTable:
    """2x2 contingency table for PRR calculation.

    Structure:
                    Symptom Present    Symptom Absent
    Drug of Interest       a                 b
    Other Drugs           c                 d
    """

    a: int  # Drug + Symptom co-occurrence
    b: int  # Drug without Symptom
    c: int  # Other drugs + Symptom
    d: int  # Other drugs without Symptom

    @property
    def total_drug_of_interest(self) -> int:
        """Total cases with drug of interest."""
        return self.a + self.b

    @property
    def total_other_drugs(self) -> int:
        """Total cases with other drugs."""
        return self.c + self.d

    @property
    def total_symptom_present(self) -> int:
        """Total cases with symptom."""
        return self.a + self.c

    @property
    def total_symptom_absent(self) -> int:
        """Total cases without symptom."""
        return self.b + self.d

    @property
    def total(self) -> int:
        """Total number of cases."""
        return self.a + self.b + self.c + self.d

    def validate(self) -> bool:
        """Check if the table has valid values (non-negative, reasonable)."""
        return all(v >= 0 for v in [self.a, self.b, self.c, self.d]) and self.total > 0


def build_2x2_table(
    causal_judgments: list[CausalJudgment],
    target_drug: str,
    target_symptom: str,
    all_drugs: set[str],
    all_symptoms: set[str],
    smoothing: float = 0.5,
) -> TwoByTwoTable:
    """Build a 2x2 contingency table for PRR calculation.

    Args:
        causal_judgments: List of causal judgments from LLM extraction.
        target_drug: The drug to analyze.
        target_symptom: The symptom to analyze.
        all_drugs: Set of all drugs in the dataset.
        all_symptoms: Set of all symptoms in the dataset.
        smoothing: Smoothing constant to avoid division by zero.

    Returns:
        TwoByTwoTable with counts.
    """
    # Count drug-symptom pairs with strong or weak causal relationship
    # as positive (associated) cases

    # a: drug of interest + symptom (causal relationship is STRONG or WEAK)
    a = sum(
        1 for j in causal_judgments
        if j.drug_name == target_drug
        and j.symptom_name == target_symptom
        and j.causal_strength in (CausalStrength.STRONG, CausalStrength.WEAK)
    )

    # b: drug of interest + symptom absent (causal relationship is NONE)
    b = sum(
        1 for j in causal_judgments
        if j.drug_name == target_drug
        and j.symptom_name != target_symptom
        and j.causal_strength == CausalStrength.NONE
    )

    # c: other drugs + target symptom
    c = sum(
        1 for j in causal_judgments
        if j.drug_name != target_drug
        and j.symptom_name == target_symptom
        and j.causal_strength in (CausalStrength.STRONG, CausalStrength.WEAK)
    )

    # d: other drugs + symptom absent
    d = sum(
        1 for j in causal_judgments
        if j.drug_name != target_drug
        and j.symptom_name != target_symptom
        and j.causal_strength == CausalStrength.NONE
    )

    # Apply smoothing to avoid division by zero
    if smoothing > 0:
        a = max(0, a)
        b = max(0, b)
        c = max(0, c)
        d = max(0, d)

    return TwoByTwoTable(a=a, b=b, c=c, d=d)


def calculate_prr(table: TwoByTwoTable, smoothing: float = 0.5) -> float:
    """Calculate Proportional Reporting Ratio (PRR).

    PRR = (a/(a+b)) / (c/(c+d)) = ad / bc

    Args:
        table: 2x2 contingency table.
        smoothing: Smoothing constant to avoid division by zero.

    Returns:
        PRR value. Returns 0 if denominator is zero.
    """
    a, b, c, d = table.a, table.b, table.c, table.d

    # Apply smoothing
    a_s = a + smoothing
    b_s = b + smoothing
    c_s = c + smoothing
    d_s = d + smoothing

    numerator = a_s * d_s
    denominator = b_s * c_s

    if denominator == 0:
        return 0.0

    return numerator / denominator


def calculate_prr_variance(table: TwoByTwoTable) -> float:
    """Calculate variance of log(PRR) for confidence interval.

    Var[log(PRR)] = 1/a + 1/b + 1/c + 1/d

    Args:
        table: 2x2 contingency table.

    Returns:
        Variance of log(PRR).
    """
    a, b, c, d = max(1, table.a), max(1, table.b), max(1, table.c), max(1, table.d)
    return 1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d


def calculate_chi2(table: TwoByTwoTable, continuity_correction: float = 0.5) -> float:
    """Calculate chi-square statistic with Yates continuity correction.

    χ² = Σ((|O - E| - 0.5)² / E)

    Args:
        table: 2x2 contingency table.
        continuity_correction: Continuity correction constant.

    Returns:
        Chi-square value.
    """
    a, b, c, d = table.a, table.b, table.c, table.d

    # Calculate expected values
    total = a + b + c + d
    if total == 0:
        return 0.0

    # Expected for cell a
    row_a = a + b
    col_a = a + c
    expected_a = (row_a * col_a) / total

    # Expected for cell b
    row_b = a + b
    col_b = b + d
    expected_b = (row_b * col_b) / total

    # Expected for cell c
    row_c = c + d
    col_c = a + c
    expected_c = (row_c * col_c) / total

    # Expected for cell d
    row_d = c + d
    col_d = b + d
    expected_d = (row_d * col_d) / total

    # Calculate chi-square with continuity correction
    chi2 = 0.0

    for observed, expected in [(a, expected_a), (b, expected_b), (c, expected_c), (d, expected_d)]:
        if expected > 0:
            diff = abs(observed - expected) - continuity_correction
            chi2 += (diff * diff) / expected

    return chi2


def classify_signal_prr(
    prr: float,
    chi2: float,
    count_a: int,
    config: SignalDetectorConfig,
) -> SignalStrength:
    """Classify signal strength based on PRR and chi-square.

    Classification criteria:
    - Strong: PRR >= 3 AND chi2 >= 4 AND a >= 3
    - Moderate: PRR >= 2 AND chi2 >= 2
    - Weak: PRR >= 1.5
    - None: otherwise

    Args:
        prr: Calculated PRR value.
        chi2: Chi-square value.
        count_a: Count in cell 'a' (drug + symptom co-occurrence).
        config: Signal detection configuration.

    Returns:
        SignalStrength classification.
    """
    if prr < config.min_prr_for_signal:
        return SignalStrength.NONE

    if (
        prr >= config.prr_strong_threshold
        and chi2 >= config.chi2_strong_threshold
        and count_a >= config.min_count_for_strong
    ):
        return SignalStrength.STRONG

    if prr >= config.prr_moderate_threshold and chi2 >= config.chi2_moderate_threshold:
        return SignalStrength.MODERATE

    if prr >= config.prr_weak_threshold:
        return SignalStrength.WEAK

    return SignalStrength.NONE


# BCPNN (Bayesian Confidence Propagation Neural Network) implementation


@dataclass
class BCPNNConfig:
    """Configuration for BCPNN signal detection."""

    # IC thresholds
    ic_positive_threshold: float = 0.0  # IC > 0 indicates positive association
    ic_strong_threshold: float = 1.0  # IC > 1 indicates strong association

    # E-value threshold (IC / standard error)
    e_value_strong_threshold: float = 2.0

    # Minimum count for strong signal
    min_count_for_strong: int = 3

    # Smoothing constant to avoid division by zero
    smoothing: float = 0.5

    # Minimum IC for signal
    min_ic_for_signal: float = -2.0


def calculate_bcpnn_ic(table: TwoByTwoTable, smoothing: float = 0.5) -> tuple[float, float]:
    """Calculate BCPNN Information Component (IC) and its standard error.

    IC = log2 P(drug,symptom) / (P(drug) * P(symptom))

    The IC measures the log-odds ratio of observing the drug-symptom pair
    compared to what would be expected if they were independent.

    Formula with smoothing:
    - P(drug, symptom) = (a + 0.5) / (N + 1)
    - P(drug) = (a + b + 0.5) / (N + 2)
    - P(symptom) = (a + c + 0.5) / (N + 2)

    Args:
        table: 2x2 contingency table.
        smoothing: Smoothing constant to avoid zero counts.

    Returns:
        Tuple of (IC value, E-value).
    """
    a, b, c, d = table.a, table.b, table.c, table.d
    n = a + b + c + d

    if n == 0:
        return 0.0, 0.0

    # Apply smoothing to avoid division by zero
    # Using the standard BCPNN prior (Jeffreys prior)
    alpha = smoothing  # typically 0.5

    # Posterior counts with smoothing (Jeffreys prior)
    n11 = a + alpha           # drug AND symptom
    n10 = b + alpha           # drug AND NOT symptom
    n01 = c + alpha           # NOT drug AND symptom
    n00 = d + alpha           # NOT drug AND NOT symptom

    # Total with smoothing
    n_total = n + 4 * alpha

    # Expected counts under independence
    # E[n11] = (a+b)(a+c)/N = n_drug * n_symptom / N

    # Calculate probabilities with smoothing
    p11 = n11 / n_total  # P(drug AND symptom)
    p10 = n10 / n_total  # P(drug AND NOT symptom)
    p01 = n01 / n_total  # P(NOT drug AND symptom)
    p00 = n00 / n_total  # P(NOT drug AND NOT symptom)

    # Marginal probabilities
    p_drug = (n11 + n10) / n_total  # P(drug)
    p_symptom = (n11 + n01) / n_total  # P(symptom)

    # Avoid log of zero
    if p11 <= 0 or p_drug <= 0 or p_symptom <= 0:
        return 0.0, 0.0

    # Calculate IC = log2 P(drug,symptom) / (P(drug) * P(symptom))
    ic = math.log2(p11 / (p_drug * p_symptom))

    # Calculate standard error of IC using delta method
    # Var(IC) ≈ 1/(ln(2)^2) * (1/n11 + 1/n10 + 1/n01 + 1/n00)
    # SE(IC) = sqrt(Var(IC))
    se_squared = 1.0/n11 + 1.0/n10 + 1.0/n01 + 1.0/n00
    if se_squared <= 0:
        return ic, 0.0

    se_ic = math.sqrt(se_squared)

    # Calculate E-value = IC / SE(IC)
    e_value = abs(ic) / se_ic if se_ic > 0 else 0.0

    return ic, e_value


def calculate_bcpnn_confidence_interval(
    table: TwoByTwoTable,
    confidence: float = 0.95,
    smoothing: float = 0.5,
) -> tuple[float, float]:
    """Calculate confidence interval for IC using Monte Carlo simulation.

    Args:
        table: 2x2 contingency table.
        confidence: Confidence level (default 0.95 for 95% CI).
        smoothing: Smoothing constant.

    Returns:
        Tuple of (lower_bound, upper_bound) of IC confidence interval.
    """
    import random

    a, b, c, d = table.a, table.b, table.c, table.d
    n = a + b + c + d

    if n < 5:  # Not enough data for reliable CI
        return -float('inf'), float('inf')

    # Bootstrap sampling
    n_samples = 1000
    ic_samples = []

    for _ in range(n_samples):
        # Sample from multinomial distribution based on observed proportions
        # This is a simplified bootstrap
        observed = [a, b, c, d]
        sampled = [
            max(0, int(random.gauss(obs, math.sqrt(obs) + 0.5)))
            for obs in observed
        ]
        sampled_table = TwoByTwoTable(
            a=sampled[0], b=sampled[1], c=sampled[2], d=sampled[3]
        )
        ic, _ = calculate_bcpnn_ic(sampled_table, smoothing)
        if not math.isnan(ic) and not math.isinf(ic):
            ic_samples.append(ic)

    if len(ic_samples) < 10:
        return -float('inf'), float('inf')

    ic_samples.sort()
    alpha = 1 - confidence
    lower_idx = int(len(ic_samples) * alpha / 2)
    upper_idx = int(len(ic_samples) * (1 - alpha / 2))

    return ic_samples[lower_idx], ic_samples[upper_idx]


def classify_signal_bcpnn(
    ic: float,
    e_value: float,
    count_a: int,
    config: BCPNNConfig,
) -> SignalStrength:
    """Classify signal strength based on BCPNN IC and E-value.

    Classification criteria:
    - Strong: IC >= 1.0 AND E >= 2 AND a >= 3
    - Moderate: IC > 0 AND E >= 2
    - Weak: IC > 0
    - None: otherwise

    Args:
        ic: Information Component value.
        e_value: E-value (IC / standard error).
        count_a: Count in cell 'a' (drug + symptom co-occurrence).
        config: BCPNN configuration.

    Returns:
        SignalStrength classification.
    """
    if ic <= config.min_ic_for_signal:
        return SignalStrength.NONE

    # Strong signal: high IC, credible (high E-value), sufficient count
    if (
        ic >= config.ic_strong_threshold
        and e_value >= config.e_value_strong_threshold
        and count_a >= config.min_count_for_strong
    ):
        return SignalStrength.STRONG

    # Moderate signal: positive IC with credible E-value
    if ic > config.ic_positive_threshold and e_value >= config.e_value_strong_threshold:
        return SignalStrength.MODERATE

    # Weak signal: positive IC but not statistically credible
    if ic > config.ic_positive_threshold:
        return SignalStrength.WEAK

    return SignalStrength.NONE


class BCPNNDetector:
    """ADR signal detector using BCPNN (Bayesian Confidence Propagation Neural Network).

    BCPNN is a Bayesian statistical method that calculates the Information Component (IC)
    to detect signals of adverse drug reactions. It provides a credibilty measure (E-value)
    alongside the signal strength.
    """

    def __init__(self, config: Optional[BCPNNConfig] = None):
        """Initialize BCPNN detector.

        Args:
            config: BCPNN configuration. Uses defaults if not provided.
        """
        self.config = config or BCPNNConfig()

    def detect_signal(
        self,
        drug_name: str,
        symptom_name: str,
        causal_judgments: list[CausalJudgment],
    ) -> ADRSignal:
        """Detect ADR signal using BCPNN for a specific drug-symptom pair.

        Args:
            drug_name: Name of the drug to analyze.
            symptom_name: Name of the symptom to analyze.
            causal_judgments: All causal judgments from the dataset.

        Returns:
            ADRSignal with BCPNN metrics and classification.
        """
        # Get all unique drugs and symptoms for 2x2 table construction
        all_drugs = set(j.drug_name for j in causal_judgments)
        all_symptoms = set(j.symptom_name for j in causal_judgments)

        # Build 2x2 table
        table = build_2x2_table(
            causal_judgments=causal_judgments,
            target_drug=drug_name,
            target_symptom=symptom_name,
            all_drugs=all_drugs,
            all_symptoms=all_symptoms,
            smoothing=self.config.smoothing,
        )

        # Calculate BCPNN metrics
        ic, e_value = calculate_bcpnn_ic(table, smoothing=self.config.smoothing)

        # Calculate confidence interval
        ci_lower, ci_upper = calculate_bcpnn_confidence_interval(
            table, confidence=0.95, smoothing=self.config.smoothing
        )

        # Classify signal
        signal_strength = classify_signal_bcpnn(
            ic=ic,
            e_value=e_value,
            count_a=table.a,
            config=self.config,
        )

        # Count temporal window distribution
        window_counts = self._count_temporal_windows(
            causal_judgments, drug_name, symptom_name
        )

        # Build ADR signal
        signal = ADRSignal(
            drug_name=drug_name,
            symptom_name=symptom_name,
            # BCPNN metrics
            ic=ic,
            ic_e_value=e_value,
            # 2x2 table counts
            a=table.a,
            b=table.b,
            c=table.c,
            d=table.d,
            # Signal classification
            signal_strength=signal_strength,
            bcppn_signal=signal_strength,
            # Temporal window distribution
            short_window_count=window_counts["short"],
            delayed_window_count=window_counts["delayed"],
            long_window_count=window_counts["long"],
            total_patients=table.a + table.b,
        )

        return signal

    def _count_temporal_windows(
        self,
        judgments: list[CausalJudgment],
        drug_name: str,
        symptom_name: str,
    ) -> dict[str, int]:
        """Count occurrences in each temporal window.

        Args:
            judgments: List of causal judgments.
            drug_name: Target drug name.
            symptom_name: Target symptom name.

        Returns:
            Dict with counts for each temporal window.
        """
        counts = {"short": 0, "delayed": 0, "long": 0}

        for j in judgments:
            if j.drug_name == drug_name and j.symptom_name == symptom_name:
                window = j.temporal_window
                if window in counts:
                    counts[window] += 1

        return counts

    def detect_batch(
        self,
        drug_symptom_pairs: list[tuple[str, str]],
        causal_judgments: list[CausalJudgment],
    ) -> list[ADRSignal]:
        """Batch detect signals using BCPNN for multiple drug-symptom pairs.

        Args:
            drug_symptom_pairs: List of (drug_name, symptom_name) tuples.
            causal_judgments: All causal judgments from the dataset.

        Returns:
            List of ADRSignal objects.
        """
        signals = []
        for drug, symptom in drug_symptom_pairs:
            signal = self.detect_signal(
                drug_name=drug,
                symptom_name=symptom,
                causal_judgments=causal_judgments,
            )
            signals.append(signal)
        return signals

    def get_significant_signals(
        self,
        signals: list[ADRSignal],
        min_strength: SignalStrength = SignalStrength.WEAK,
    ) -> list[ADRSignal]:
        """Filter signals by minimum strength.

        Args:
            signals: List of ADRSignal objects.
            min_strength: Minimum strength to include.

        Returns:
            Filtered list of signals.
        """
        strength_order = {
            SignalStrength.NONE: 0,
            SignalStrength.WEAK: 1,
            SignalStrength.MODERATE: 2,
            SignalStrength.STRONG: 3,
        }

        min_level = strength_order.get(min_strength, 0)
        return [
            s for s in signals
            if strength_order.get(s.signal_strength, 0) >= min_level
        ]

    def get_top_signals(
        self,
        signals: list[ADRSignal],
        top_n: int = 20,
        strength: SignalStrength = SignalStrength.WEAK,
    ) -> list[ADRSignal]:
        """Get top N signals sorted by IC value.

        Args:
            signals: List of ADRSignal objects.
            top_n: Number of top signals to return.
            strength: Minimum strength threshold.

        Returns:
            List of top signals sorted by IC descending.
        """
        significant = self.get_significant_signals(signals, min_strength=strength)
        # Sort by IC descending, then by count (a) descending
        significant.sort(key=lambda s: (s.ic or 0, s.a), reverse=True)
        return significant[:top_n]


class SignalDetector:
    """ADR signal detector using PRR (Proportional Reporting Ratio).

    This class analyzes causal judgments from LLM extraction and computes
    statistical signals for drug-symptom pairs.
    """

    def __init__(self, config: Optional[SignalDetectorConfig] = None):
        """Initialize signal detector.

        Args:
            config: Signal detection configuration. Uses defaults if not provided.
        """
        self.config = config or SignalDetectorConfig()

    def detect_signal(
        self,
        drug_name: str,
        symptom_name: str,
        causal_judgments: list[CausalJudgment],
    ) -> ADRSignal:
        """Detect ADR signal for a specific drug-symptom pair.

        Args:
            drug_name: Name of the drug to analyze.
            symptom_name: Name of the symptom to analyze.
            causal_judgments: All causal judgments from the dataset.

        Returns:
            ADRSignal with PRR metrics and classification.
        """
        # Get all unique drugs and symptoms for 2x2 table construction
        all_drugs = set(j.drug_name for j in causal_judgments)
        all_symptoms = set(j.symptom_name for j in causal_judgments)

        # Build 2x2 table
        table = build_2x2_table(
            causal_judgments=causal_judgments,
            target_drug=drug_name,
            target_symptom=symptom_name,
            all_drugs=all_drugs,
            all_symptoms=all_symptoms,
            smoothing=self.config.continuity_correction,
        )

        # Calculate PRR
        prr = calculate_prr(table, smoothing=self.config.continuity_correction)

        # Calculate chi-square
        chi2 = calculate_chi2(table, continuity_correction=self.config.continuity_correction)

        # Classify signal
        signal_strength = classify_signal_prr(
            prr=prr,
            chi2=chi2,
            count_a=table.a,
            config=self.config,
        )

        # Count temporal window distribution
        window_counts = self._count_temporal_windows(
            causal_judgments, drug_name, symptom_name
        )

        # Build ADR signal
        signal = ADRSignal(
            drug_name=drug_name,
            symptom_name=symptom_name,
            # PRR metrics
            prr=prr,
            prr_chi2=chi2,
            # 2x2 table counts
            a=table.a,
            b=table.b,
            c=table.c,
            d=table.d,
            # Signal classification
            signal_strength=signal_strength,
            prr_signal=signal_strength,
            # Temporal window distribution
            short_window_count=window_counts["short"],
            delayed_window_count=window_counts["delayed"],
            long_window_count=window_counts["long"],
            total_patients=table.a + table.b,
        )

        return signal

    def _count_temporal_windows(
        self,
        judgments: list[CausalJudgment],
        drug_name: str,
        symptom_name: str,
    ) -> dict[str, int]:
        """Count occurrences in each temporal window.

        Args:
            judgments: List of causal judgments.
            drug_name: Target drug name.
            symptom_name: Target symptom name.

        Returns:
            Dict with counts for each temporal window.
        """
        counts = {"short": 0, "delayed": 0, "long": 0}

        for j in judgments:
            if j.drug_name == drug_name and j.symptom_name == symptom_name:
                window = j.temporal_window
                if window in counts:
                    counts[window] += 1

        return counts

    def detect_batch(
        self,
        drug_symptom_pairs: list[tuple[str, str]],
        causal_judgments: list[CausalJudgment],
    ) -> list[ADRSignal]:
        """Batch detect signals for multiple drug-symptom pairs.

        Args:
            drug_symptom_pairs: List of (drug_name, symptom_name) tuples.
            causal_judgments: All causal judgments from the dataset.

        Returns:
            List of ADRSignal objects.
        """
        signals = []
        for drug, symptom in drug_symptom_pairs:
            signal = self.detect_signal(
                drug_name=drug,
                symptom_name=symptom,
                causal_judgments=causal_judgments,
            )
            signals.append(signal)
        return signals

    def get_significant_signals(
        self,
        signals: list[ADRSignal],
        min_strength: SignalStrength = SignalStrength.WEAK,
    ) -> list[ADRSignal]:
        """Filter signals by minimum strength.

        Args:
            signals: List of ADRSignal objects.
            min_strength: Minimum strength to include.

        Returns:
            Filtered list of signals.
        """
        strength_order = {
            SignalStrength.NONE: 0,
            SignalStrength.WEAK: 1,
            SignalStrength.MODERATE: 2,
            SignalStrength.STRONG: 3,
        }

        min_level = strength_order.get(min_strength, 0)
        return [
            s for s in signals
            if strength_order.get(s.signal_strength, 0) >= min_level
        ]

    def get_top_signals(
        self,
        signals: list[ADRSignal],
        top_n: int = 20,
        strength: SignalStrength = SignalStrength.WEAK,
    ) -> list[ADRSignal]:
        """Get top N signals sorted by PRR.

        Args:
            signals: List of ADRSignal objects.
            top_n: Number of top signals to return.
            strength: Minimum strength threshold.

        Returns:
            List of top signals sorted by PRR descending.
        """
        significant = self.get_significant_signals(signals, min_strength=strength)
        # Sort by PRR descending, then by count (a) descending
        significant.sort(key=lambda s: (s.prr or 0, s.a), reverse=True)
        return significant[:top_n]


def main():
    """CLI entry point for signal detection testing."""
    import argparse
    import json
    from datetime import datetime

    parser = argparse.ArgumentParser(
        description="药物-症状信号检测（PRR方法）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--judgments",
        required=True,
        help="因果判断结果JSON文件路径",
    )
    parser.add_argument(
        "--drug",
        required=True,
        help="目标药物名称",
    )
    parser.add_argument(
        "--symptom",
        required=True,
        help="目标症状名称",
    )
    parser.add_argument(
        "--output",
        help="输出JSON文件路径",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细输出",
    )

    args = parser.parse_args()

    # Load causal judgments
    with open(args.judgments, "r", encoding="utf-8") as f:
        judgments_data = json.load(f)

    # Parse judgments into CausalJudgment objects
    causal_judgments = []
    for item in judgments_data:
        judgment = CausalJudgment(
            patient_id=item.get("patient_id", ""),
            drug_name=item.get("drug_name", ""),
            symptom_name=item.get("symptom_name", ""),
            causal_strength=CausalStrength(item.get("causal_strength", "none")),
            reason=item.get("reason", ""),
            temporal_window=item.get("temporal_window", "short"),
            llm_model=item.get("llm_model"),
        )
        causal_judgments.append(judgment)

    # Detect signal
    detector = SignalDetector()
    signal = detector.detect_signal(
        drug_name=args.drug,
        symptom_name=args.symptom,
        causal_judgments=causal_judgments,
    )

    # Output results
    result = signal.model_dump(mode="json")
    result["signal_interpretation"] = _interpret_signal(signal)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Results written to: {args.output}")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


def _interpret_signal(signal: ADRSignal) -> str:
    """Provide human-readable interpretation of the signal."""
    prr = signal.prr or 0
    chi2 = signal.prr_chi2 or 0
    strength = signal.signal_strength.value

    interpretation = f"信号强度: {strength}\n"
    interpretation += f"PRR值: {prr:.2f} (阈值: 强>=3, 中>=2, 弱>=1.5)\n"
    interpretation += f"χ²值: {chi2:.2f} (阈值: 强>=4, 中>=2)\n"
    interpretation += f"药物-症状共现数(a): {signal.a}\n"

    if strength == "strong":
        interpretation += "结论: 检测到强信号，建议药剂科重点关注和核实。"
    elif strength == "moderate":
        interpretation += "结论: 检测到中等信号，建议进一步观察和收集病例。"
    elif strength == "weak":
        interpretation += "结论: 检测到弱信号，建议持续监测。"
    else:
        interpretation += "结论: 未检测到明显信号。"

    return interpretation


if __name__ == "__main__":
    main()
