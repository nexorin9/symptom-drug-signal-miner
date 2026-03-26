"""Department-level signal summary report generator."""

from typing import Optional

from src.data.models import (
    ADRSignal,
    DepartmentSignalSummary,
    SignalReport,
    SignalStrength,
)


class DepartmentSignalSummaryGenerator:
    """Generate department-level signal summary reports."""

    def __init__(self, signals: list[ADRSignal]):
        """Initialize with a list of ADR signals.

        Args:
            signals: List of ADRSignal objects from signal detection.
        """
        self.signals = signals
        self._department_cache: dict[str, DepartmentSignalSummary] = {}

    def generate_summary(self) -> SignalReport:
        """Generate complete signal report with department summaries.

        Returns:
            SignalReport containing all department summaries and signals.
        """
        report = SignalReport(
            total_signals=len(self.signals),
            strong_signals=sum(1 for s in self.signals if s.is_strong_signal()),
            all_signals=self.signals.copy(),
        )

        # Group signals by department
        dept_signals: dict[str, list[ADRSignal]] = {}
        for signal in self.signals:
            dept = signal.department or "未知科室"
            if dept not in dept_signals:
                dept_signals[dept] = []
            dept_signals[dept].append(signal)

        # Generate summary for each department
        for dept, dept_signal_list in dept_signals.items():
            summary = self._generate_department_summary(dept, dept_signal_list)
            report.department_summaries[dept] = summary

        return report

    def _generate_department_summary(
        self, department: str, signals: list[ADRSignal]
    ) -> DepartmentSignalSummary:
        """Generate summary for a specific department.

        Args:
            department: Department name.
            signals: List of signals for this department.

        Returns:
            DepartmentSignalSummary for the department.
        """
        summary = DepartmentSignalSummary(department=department)

        # Count signal strengths
        summary.total_signals = len(signals)
        summary.strong_signals = sum(1 for s in signals if s.signal_strength == SignalStrength.STRONG)
        summary.moderate_signals = sum(1 for s in signals if s.signal_strength == SignalStrength.MODERATE)
        summary.weak_signals = sum(1 for s in signals if s.signal_strength == SignalStrength.WEAK)

        # Collect unique drugs and symptoms
        drugs: set[str] = set()
        symptoms: set[str] = set()
        drug_counts: dict[str, int] = {}
        symptom_counts: dict[str, int] = {}

        for signal in signals:
            drugs.add(signal.drug_name)
            symptoms.add(signal.symptom_name)

            drug_counts[signal.drug_name] = drug_counts.get(signal.drug_name, 0) + 1
            symptom_counts[signal.symptom_name] = symptom_counts.get(signal.symptom_name, 0) + 1

        summary.drugs_involved = len(drugs)
        summary.symptoms_involved = len(symptoms)
        summary.drug_distribution = drug_counts
        summary.symptom_distribution = symptom_counts

        # Get top signals (strongest first, then by PRR/IC)
        sorted_signals = sorted(
            signals,
            key=lambda s: (
                -int(s.signal_strength == SignalStrength.STRONG),
                -int(s.signal_strength == SignalStrength.MODERATE),
                -(s.prr or 0),
                -(s.ic or 0),
            ),
        )
        summary.top_signals = sorted_signals[:10]

        return summary

    def get_department_ranking(self) -> list[tuple[str, int, float]]:
        """Get department ranking by number of strong signals.

        Returns:
            List of tuples (department, total_signals, strong_signal_ratio),
            sorted by strong signal ratio descending.
        """
        summaries = []
        for dept, summary in self.generate_summary().department_summaries.items():
            ratio = summary.strong_signals / summary.total_signals if summary.total_signals > 0 else 0
            summaries.append((dept, summary.total_signals, ratio))

        return sorted(summaries, key=lambda x: (-x[2], -x[1]))

    def get_top_signals_by_department(
        self, department: str, limit: int = 10
    ) -> list[ADRSignal]:
        """Get top signals for a specific department.

        Args:
            department: Department name.
            limit: Maximum number of signals to return.

        Returns:
            List of top ADRSignal objects for the department.
        """
        report = self.generate_summary()
        if department in report.department_summaries:
            return report.department_summaries[department].top_signals[:limit]
        return []

    def get_strong_signals_by_department(
        self, department: str
    ) -> list[ADRSignal]:
        """Get all strong signals for a specific department.

        Args:
            department: Department name.

        Returns:
            List of strong ADRSignal objects for the department.
        """
        return [
            s for s in self.signals
            if (s.department or "未知科室") == department and s.is_strong_signal()
        ]

    def format_markdown_report(self, report: Optional[SignalReport] = None) -> str:
        """Format signal report as Markdown.

        Args:
            report: SignalReport to format. If None, generates a new one.

        Returns:
            Markdown-formatted report string.
        """
        if report is None:
            report = self.generate_summary()

        lines = [
            "# 药物-症状信号分析报告",
            "",
            f"生成时间: {report.generated_at.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## 总体概览",
            "",
            f"- 总信号数: {report.total_signals}",
            f"- 强信号数: {report.strong_signals}",
            f"- 涉及科室数: {len(report.department_summaries)}",
            "",
        ]

        # Department ranking
        lines.extend([
            "## 科室信号排行榜",
            "",
            "| 排名 | 科室 | 总信号数 | 强信号数 | 强信号占比 | 涉及药品数 | 涉及症状数 |",
            "|------|------|----------|----------|-----------|-----------|-----------|",
        ])

        ranking = self.get_department_ranking()
        for rank, (dept, total, ratio) in enumerate(ranking, 1):
            summary = report.department_summaries[dept]
            lines.append(
                f"| {rank} | {dept} | {total} | {summary.strong_signals} | "
                f"{ratio:.1%} | {summary.drugs_involved} | {summary.symptoms_involved} |"
            )

        # Detailed department reports
        for dept in ranking:
            dept_name = dept[0]
            summary = report.department_summaries[dept_name]

            lines.extend([
                "",
                f"## {dept_name}",
                "",
                f"**总信号数**: {summary.total_signals} | "
                f"**强信号**: {summary.strong_signals} | "
                f"**中信号**: {summary.moderate_signals} | "
                f"**弱信号**: {summary.weak_signals}",
                "",
            ])

            # Top signals
            if summary.top_signals:
                lines.extend([
                    "### 强信号 Top 10",
                    "",
                    "| 药品 | 症状 | PRR | IC | 信号强度 | 时间窗口分布 |",
                    "|------|------|-----|-----|---------|------------|",
                ])
                for signal in summary.top_signals:
                    window_dist = (
                        f"短:{signal.short_window_count}/"
                        f"延:{signal.delayed_window_count}/"
                        f"长:{signal.long_window_count}"
                    )
                    prr_str = f"{signal.prr:.2f}" if signal.prr is not None else "-"
                    ic_str = f"{signal.ic:.2f}" if signal.ic is not None else "-"
                    lines.append(
                        f"| {signal.drug_name} | {signal.symptom_name} | "
                        f"{prr_str} | {ic_str} | "
                        f"{signal.signal_strength.value} | {window_dist} |"
                    )

            # Drug distribution
            if summary.drug_distribution:
                lines.extend([
                    "",
                    "### 涉及药品分布",
                    "",
                ])
                sorted_drugs = sorted(
                    summary.drug_distribution.items(),
                    key=lambda x: -x[1]
                )
                for drug, count in sorted_drugs[:5]:
                    lines.append(f"- {drug}: {count} 个信号")

        return "\n".join(lines)
