"""CLI entry point for symptom-drug signal mining.

This module provides the main CLI interface with the following subcommands:
- extract: Extract symptoms from EMR and causal relationships
- detect: Run statistical signal detection
- report: Generate signal reports
- all: Run the complete pipeline (load -> extract -> detect -> report -> graph)

Usage:
    python -m src.cli.main extract --his-data data/his.csv --emr-data data/emr.json
    python -m src.cli.main detect --judgments data/judgments.json
    python -m src.cli.main report --signals data/signals.json
    python -m src.cli.main all --his-data data/his.csv --emr-data data/emr.json
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Version info
__version__ = "1.0.0"

# Import logging configuration
from ..logging_config import setup_logging, get_logger

# Set up root logger
logger = get_logger("cli")

# Import all modules for integration
from ..data.his_loader import HisDrugRecordLoader
from ..data.emr_loader import EmrRecordLoader
from ..data.timeline_builder import PatientTimelineBuilder
from ..data.models import (
    DrugRecord,
    SymptomMention,
    CausalJudgment,
    CausalStrength,
    ADRSignal,
    SignalStrength,
)
from ..nlp.symptom_extractor import SymptomExtractor
from ..nlp.symptom_keywords import SymptomKeywordExtractor
from ..nlp.causal_extractor import CausalExtractor
from ..stats.signal_detector import SignalDetector, BCPNNDetector
from ..report.department_summary import DepartmentSignalSummaryGenerator
from ..report.signal_narrative import SignalNarrativeGenerator
from ..graph.knowledge_graph import DrugSymptomGraph
from ..graph.visualizer import GraphVisualizer


def print_step(step_num: int, total: int, message: str, verbose: bool = True) -> None:
    """Print a pipeline step message."""
    if verbose:
        print(f"\n[Step {step_num}/{total}] {message}")
        print("-" * 50)


def cmd_extract(args) -> int:
    """Execute the extract subcommand: symptom extraction + causal extraction.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    total_steps = 3
    verbose = args.verbose

    # Step 1: Load HIS drug records
    print_step(1, total_steps, "Loading HIS drug records...", verbose)
    try:
        his_loader = HisDrugRecordLoader(args.his_data)
        drug_records = his_loader.load()
        if verbose:
            print(f"  Loaded {len(drug_records)} drug records")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Step 2: Load EMR records and extract symptoms
    print_step(2, total_steps, "Extracting symptoms from EMR...", verbose)
    try:
        emr_loader = EmrRecordLoader(args.emr_data)
        emr_records = emr_loader.load()

        # Extract symptoms using LLM or keyword fallback
        if not args.no_llm:
            extractor = SymptomExtractor()
        else:
            extractor = SymptomKeywordExtractor()

        all_symptoms: list[SymptomMention] = []
        for record in emr_records:
            patient_id = record.get(emr_loader._column_map.get("patient_id", "patient_id"), "")
            admission_time = None
            admission_field = emr_loader._column_map.get("admission_time")
            if admission_field and admission_field in record:
                admission_time = emr_loader._parse_datetime(record.get(admission_field))

            sections = emr_loader.get_text_sections(record)

            if sections:
                symptoms = extractor.extract_from_patient(
                    patient_id=str(patient_id),
                    emr_sections=sections,
                    admission_time=admission_time,
                )
                all_symptoms.extend(symptoms)

        if verbose:
            print(f"  Extracted {len(all_symptoms)} symptom mentions")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Step 3: Build timelines and extract causal relationships
    print_step(3, total_steps, "Extracting causal relationships...", verbose)
    try:
        builder = PatientTimelineBuilder()
        timelines = builder.merge_records(drug_records, all_symptoms)

        # Generate drug-symptom pairs for all patients
        all_pairs = []
        for patient_id in builder.get_all_patient_ids():
            pairs = builder.get_drug_symptom_pairs(patient_id)
            all_pairs.extend(pairs)

        if verbose:
            print(f"  Generated {len(all_pairs)} drug-symptom pairs")

        # Extract causal relationships using LLM
        if not args.no_llm:
            causal_extractor = CausalExtractor()
            judgments = causal_extractor.judge_batch(all_pairs)
        else:
            # Without LLM, mark all as NONE (no causal relationship)
            judgments = [
                CausalJudgment(
                    patient_id=p.patient_id,
                    drug_name=p.drug_name,
                    symptom_name=p.symptom_name,
                    temporal_window=p.temporal_window,
                    time_delta_hours=p.time_delta_hours,
                    causal_strength=CausalStrength.NONE,
                    reason="No LLM available",
                )
                for p in all_pairs
            ]

        if verbose:
            print(f"  Generated {len(judgments)} causal judgments")
    except Exception as e:
        print(f"Error during causal extraction: {e}", file=sys.stderr)
        return 1

    # Save outputs
    output_dir = Path(args.output_dir) if args.output_dir else Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save drug records
    drugs_path = output_dir / "drug_records.json"
    with open(drugs_path, "w", encoding="utf-8") as f:
        json.dump([r.model_dump(mode="json") for r in drug_records], f, ensure_ascii=False, indent=2, default=str)
    if verbose:
        print(f"  Drug records saved to: {drugs_path}")

    # Save symptoms
    symptoms_path = output_dir / "symptoms.json"
    with open(symptoms_path, "w", encoding="utf-8") as f:
        json.dump([s.model_dump(mode="json") for s in all_symptoms], f, ensure_ascii=False, indent=2, default=str)
    if verbose:
        print(f"  Symptoms saved to: {symptoms_path}")

    # Save judgments
    judgments_path = output_dir / "judgments.json"
    with open(judgments_path, "w", encoding="utf-8") as f:
        json.dump([j.model_dump(mode="json") for j in judgments], f, ensure_ascii=False, indent=2, default=str)
    if verbose:
        print(f"  Judgments saved to: {judgments_path}")

    print(f"\n✓ Extract completed. Outputs saved to: {output_dir}")
    return 0


def cmd_detect(args) -> int:
    """Execute the detect subcommand: statistical signal detection.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    total_steps = 2
    verbose = args.verbose

    # Step 1: Load causal judgments
    print_step(1, total_steps, "Loading causal judgments...", verbose)
    try:
        with open(args.judgments, "r", encoding="utf-8") as f:
            judgments_data = json.load(f)

        # Convert to CausalJudgment objects
        judgments = []
        for item in judgments_data:
            # Parse datetime fields
            if "drug_admin_time" in item and item["drug_admin_time"]:
                item["drug_admin_time"] = datetime.fromisoformat(item["drug_admin_time"])
            if "symptom_mention_time" in item and item["symptom_mention_time"]:
                item["symptom_mention_time"] = datetime.fromisoformat(item["symptom_mention_time"])
            judgments.append(CausalJudgment(**item))

        if verbose:
            print(f"  Loaded {len(judgments)} judgments")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except (ValueError, TypeError) as e:
        print(f"Error parsing judgments: {e}", file=sys.stderr)
        return 1

    # Step 2: Run signal detection
    print_step(2, total_steps, "Running signal detection...", verbose)
    try:
        method = args.method.lower()

        # Extract unique drug-symptom pairs from judgments
        drug_symptom_pairs = list(set((j.drug_name, j.symptom_name) for j in judgments))

        if method == "prr":
            detector = SignalDetector()
            signals = detector.detect_batch(drug_symptom_pairs, judgments)
        elif method == "bcpnn":
            detector = BCPNNDetector()
            signals = detector.detect_batch(drug_symptom_pairs, judgments)
        elif method == "both":
            # Run both and merge results
            prr_detector = SignalDetector()
            prr_signals = prr_detector.detect_batch(drug_symptom_pairs, judgments)

            bcpnn_detector = BCPNNDetector()
            bcpnn_signals = bcpnn_detector.detect_batch(drug_symptom_pairs, judgments)

            # Merge: use PRR as base, update with BCPNN values
            signals = []
            prr_dict = {(s.drug_name, s.symptom_name): s for s in prr_signals}
            for bcpnn_sig in bcpnn_signals:
                key = (bcpnn_sig.drug_name, bcpnn_sig.symptom_name)
                if key in prr_dict:
                    prr_sig = prr_dict[key]
                    # Update BCPNN fields
                    prr_sig.ic = bcpnn_sig.ic
                    prr_sig.ic_e_value = bcpnn_sig.ic_e_value
                    # Re-classify based on both
                    if bcpnn_sig.signal_strength == SignalStrength.STRONG and prr_sig.signal_strength == SignalStrength.STRONG:
                        prr_sig.signal_strength = SignalStrength.STRONG
                    elif bcpnn_sig.signal_strength == SignalStrength.NONE and prr_sig.signal_strength != SignalStrength.NONE:
                        pass  # Keep PRR signal
                    signals.append(prr_sig)
                else:
                    signals.append(bcpnn_sig)
        else:
            print(f"Error: Unknown method '{method}'", file=sys.stderr)
            return 1

        # Filter to significant signals if requested
        if args.significant_only:
            signals = [s for s in signals if s.signal_strength != SignalStrength.NONE]

        strong_count = sum(1 for s in signals if s.signal_strength == SignalStrength.STRONG)
        moderate_count = sum(1 for s in signals if s.signal_strength == SignalStrength.MODERATE)
        weak_count = sum(1 for s in signals if s.signal_strength == SignalStrength.WEAK)

        if verbose:
            print(f"  Detected {len(signals)} signals")
            print(f"    Strong: {strong_count}")
            print(f"    Moderate: {moderate_count}")
            print(f"    Weak: {weak_count}")
    except Exception as e:
        print(f"Error during signal detection: {e}", file=sys.stderr)
        return 1

    # Save outputs
    output_path = Path(args.output) if args.output else Path("output/signals.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump([s.model_dump(mode="json") for s in signals], f, ensure_ascii=False, indent=2, default=str)

    print(f"\n✓ Detection completed. Signals saved to: {output_path}")
    return 0


def cmd_report(args) -> int:
    """Execute the report subcommand: generate signal reports.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    total_steps = 3
    verbose = args.verbose

    # Step 1: Load signals
    print_step(1, total_steps, "Loading signals...", verbose)
    try:
        with open(args.signals, "r", encoding="utf-8") as f:
            signals_data = json.load(f)

        signals = []
        for item in signals_data:
            signals.append(ADRSignal(**item))

        if verbose:
            print(f"  Loaded {len(signals)} signals")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except (ValueError, TypeError) as e:
        print(f"Error parsing signals: {e}", file=sys.stderr)
        return 1

    # Step 2: Generate department summary report
    print_step(2, total_steps, "Generating department summary...", verbose)
    try:
        summary_generator = DepartmentSignalSummaryGenerator(signals)
        report = summary_generator.generate_summary()

        if verbose:
            print(f"  Generated summary for {len(report.department_summaries)} departments")
    except Exception as e:
        print(f"Error generating summary: {e}", file=sys.stderr)
        return 1

    # Step 3: Generate narrative reports (optional)
    if not args.no_narrative and not args.no_llm:
        print_step(3, total_steps, "Generating signal narratives...", verbose)
        try:
            narrative_generator = SignalNarrativeGenerator()
            strong_signals = [s for s in signals if s.signal_strength == SignalStrength.STRONG]

            narratives = []
            for signal in strong_signals[:args.max_narratives]:
                narrative = narrative_generator.generate_narrative(signal)
                narratives.append(narrative)

            if verbose:
                print(f"  Generated {len(narratives)} narratives")
        except Exception as e:
            print(f"Warning: Narrative generation failed: {e}", file=sys.stderr)
            narratives = []
    else:
        narratives = []
        if verbose:
            if args.no_llm:
                print("  Skipping narratives (no LLM available)")
            else:
                print("  Skipping narratives (--no-narrative specified)")

    # Save outputs
    output_dir = Path(args.output_dir) if args.output_dir else Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save markdown report
    report_md = summary_generator.format_markdown_report()
    report_path = output_dir / "signal_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    if verbose:
        print(f"  Report saved to: {report_path}")

    # Save JSON report
    report_json_path = output_dir / "signal_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report.model_dump(mode="json"), f, ensure_ascii=False, indent=2, default=str)
    if verbose:
        print(f"  JSON report saved to: {report_json_path}")

    # Save narratives
    if narratives:
        narratives_path = output_dir / "narratives.json"
        with open(narratives_path, "w", encoding="utf-8") as f:
            json.dump(narratives, f, ensure_ascii=False, indent=2, default=str)
        if verbose:
            print(f"  Narratives saved to: {narratives_path}")

    print(f"\n✓ Report completed. Outputs saved to: {output_dir}")
    return 0


def cmd_all(args) -> int:
    """Execute the all subcommand: run the complete pipeline.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    total_steps = 6
    verbose = args.verbose

    # Create output directory
    output_dir = Path(args.output_dir) if args.output_dir else Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load HIS drug records
    print_step(1, total_steps, "Loading HIS drug records...", verbose)
    try:
        his_loader = HisDrugRecordLoader(args.his_data)
        drug_records = his_loader.load()
        if verbose:
            print(f"  Loaded {len(drug_records)} drug records")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Step 2: Load EMR and extract symptoms
    print_step(2, total_steps, "Extracting symptoms from EMR...", verbose)
    try:
        emr_loader = EmrRecordLoader(args.emr_data)
        emr_records = emr_loader.load()

        if not args.no_llm:
            extractor = SymptomExtractor()
        else:
            extractor = SymptomKeywordExtractor()

        all_symptoms: list[SymptomMention] = []
        for record in emr_records:
            patient_id = record.get(emr_loader._column_map.get("patient_id", "patient_id"), "")
            admission_time = None
            admission_field = emr_loader._column_map.get("admission_time")
            if admission_field and admission_field in record:
                admission_time = emr_loader._parse_datetime(record.get(admission_field))

            sections = emr_loader.get_text_sections(record)

            if sections:
                symptoms = extractor.extract_from_patient(
                    patient_id=str(patient_id),
                    emr_sections=sections,
                    admission_time=admission_time,
                )
                all_symptoms.extend(symptoms)

        if verbose:
            print(f"  Extracted {len(all_symptoms)} symptom mentions")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Step 3: Build timelines and extract causal relationships
    print_step(3, total_steps, "Extracting causal relationships...", verbose)
    try:
        builder = PatientTimelineBuilder()
        timelines = builder.merge_records(drug_records, all_symptoms)

        all_pairs = []
        for patient_id in builder.get_all_patient_ids():
            pairs = builder.get_drug_symptom_pairs(patient_id)
            all_pairs.extend(pairs)

        if verbose:
            print(f"  Generated {len(all_pairs)} drug-symptom pairs")

        if not args.no_llm:
            causal_extractor = CausalExtractor()
            judgments = causal_extractor.judge_batch(all_pairs)
        else:
            judgments = [
                CausalJudgment(
                    patient_id=p.patient_id,
                    drug_name=p.drug_name,
                    symptom_name=p.symptom_name,
                    temporal_window=p.temporal_window,
                    time_delta_hours=p.time_delta_hours,
                    causal_strength=CausalStrength.NONE,
                    reason="No LLM available",
                )
                for p in all_pairs
            ]

        if verbose:
            print(f"  Generated {len(judgments)} causal judgments")
    except Exception as e:
        print(f"Error during causal extraction: {e}", file=sys.stderr)
        return 1

    # Step 4: Run signal detection
    print_step(4, total_steps, "Running signal detection...", verbose)
    try:
        method = args.method.lower()

        # Extract unique drug-symptom pairs from judgments
        drug_symptom_pairs = list(set((j.drug_name, j.symptom_name) for j in judgments))

        if method == "prr":
            detector = SignalDetector()
            signals = detector.detect_batch(drug_symptom_pairs, judgments)
        elif method == "bcpnn":
            detector = BCPNNDetector()
            signals = detector.detect_batch(drug_symptom_pairs, judgments)
        elif method == "both":
            prr_detector = SignalDetector()
            prr_signals = prr_detector.detect_batch(drug_symptom_pairs, judgments)
            bcpnn_detector = BCPNNDetector()
            bcpnn_signals = bcpnn_detector.detect_batch(drug_symptom_pairs, judgments)

            signals = []
            prr_dict = {(s.drug_name, s.symptom_name): s for s in prr_signals}
            for bcpnn_sig in bcpnn_signals:
                key = (bcpnn_sig.drug_name, bcpnn_sig.symptom_name)
                if key in prr_dict:
                    prr_sig = prr_dict[key]
                    prr_sig.ic = bcpnn_sig.ic
                    prr_sig.ic_e_value = bcpnn_sig.ic_e_value
                    signals.append(prr_sig)
                else:
                    signals.append(bcpnn_sig)

        strong_count = sum(1 for s in signals if s.signal_strength == SignalStrength.STRONG)
        if verbose:
            print(f"  Detected {len(signals)} signals ({strong_count} strong)")
    except Exception as e:
        print(f"Error during signal detection: {e}", file=sys.stderr)
        return 1

    # Step 5: Generate reports
    print_step(5, total_steps, "Generating reports...", verbose)
    try:
        summary_generator = DepartmentSignalSummaryGenerator(signals)
        report = summary_generator.generate_summary()

        # Save markdown report
        report_md = summary_generator.format_markdown_report()
        report_path = output_dir / "signal_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_md)

        # Save JSON report
        report_json_path = output_dir / "signal_report.json"
        with open(report_json_path, "w", encoding="utf-8") as f:
            json.dump(report.model_dump(mode="json"), f, ensure_ascii=False, indent=2, default=str)

        if verbose:
            print(f"  Reports saved to: {output_dir}")
    except Exception as e:
        print(f"Error generating reports: {e}", file=sys.stderr)
        return 1

    # Step 6: Build and visualize knowledge graph
    if args.output_graph:
        print_step(6, total_steps, "Building knowledge graph...", verbose)
        try:
            graph_builder = DrugSymptomGraph()
            graph_builder.build_from_signals(signals)

            # Save graph
            graph_path = output_dir / "knowledge_graph.json"
            graph_builder.export_to_json(str(graph_path))
            if verbose:
                print(f"  Graph saved to: {graph_path}")

            # Visualize if possible
            try:
                visualizer = GraphVisualizer(graph_builder)
                fig = visualizer.visualize()
                graph_img_path = output_dir / "knowledge_graph.png"
                visualizer.save_figure(fig, str(graph_img_path), dpi=150)
                if verbose:
                    print(f"  Graph visualization saved to: {graph_img_path}")
            except Exception as e:
                if verbose:
                    print(f"  Warning: Could not generate visualization: {e}")
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not build knowledge graph: {e}")

    print(f"\n✓ Complete pipeline finished. All outputs saved to: {output_dir}")
    return 0


def create_parser() -> argparse.ArgumentParser:
    """Create the main argument parser with all subcommands.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="symptom-drug-signal-miner",
        description="症状-药物信号挖掘系统：从电子病历中自动提取症状变化与用药的时序关联，构建科室级药物不良反应信号知识图谱。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Global options
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="显示详细输出",
    )

    # Create subparsers
    subparsers = parser.add_subparsers(
        dest="command",
        title="子命令",
        description="可用子命令",
    )

    # Extract subcommand
    extract_parser = subparsers.add_parser(
        "extract",
        help="提取症状和因果关系",
        description="从HIS给药记录和电子病历中提取症状和因果关系",
    )
    extract_parser.add_argument(
        "--his-data",
        required=True,
        help="HIS给药记录文件路径 (CSV或Excel)",
    )
    extract_parser.add_argument(
        "--emr-data",
        required=True,
        help="电子病历文件路径 (JSON或CSV)",
    )
    extract_parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不使用LLM（使用关键词规则兜底）",
    )
    extract_parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="输出目录路径 (默认: output)",
    )
    extract_parser.set_defaults(func=cmd_extract)

    # Detect subcommand
    detect_parser = subparsers.add_parser(
        "detect",
        help="运行统计信号检测",
        description="运行PRR/BCPNN统计信号检测算法",
    )
    detect_parser.add_argument(
        "--judgments",
        required=True,
        help="因果判断结果文件路径 (JSON)",
    )
    detect_parser.add_argument(
        "--method",
        type=str,
        choices=["prr", "bcpnn", "both"],
        default="both",
        help="信号检测方法 (默认: both)",
    )
    detect_parser.add_argument(
        "--significant-only",
        action="store_true",
        help="只输出显著信号（非NONE）",
    )
    detect_parser.add_argument(
        "--output",
        type=str,
        default="output/signals.json",
        help="输出文件路径 (默认: output/signals.json)",
    )
    detect_parser.set_defaults(func=cmd_detect)

    # Report subcommand
    report_parser = subparsers.add_parser(
        "report",
        help="生成信号报告",
        description="生成科室级信号汇总报告和叙述性分析",
    )
    report_parser.add_argument(
        "--signals",
        required=True,
        help="信号检测结果文件路径 (JSON)",
    )
    report_parser.add_argument(
        "--no-narrative",
        action="store_true",
        help="不生成叙述性分析",
    )
    report_parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不使用LLM生成叙述",
    )
    report_parser.add_argument(
        "--max-narratives",
        type=int,
        default=10,
        help="最大叙述生成数量 (默认: 10)",
    )
    report_parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="输出目录路径 (默认: output)",
    )
    report_parser.set_defaults(func=cmd_report)

    # All subcommand (full pipeline)
    all_parser = subparsers.add_parser(
        "all",
        help="运行完整流程",
        description="运行完整流程：加载数据→提取症状→因果判断→信号检测→报告生成→知识图谱",
    )
    all_parser.add_argument(
        "--his-data",
        required=True,
        help="HIS给药记录文件路径 (CSV或Excel)",
    )
    all_parser.add_argument(
        "--emr-data",
        required=True,
        help="电子病历文件路径 (JSON或CSV)",
    )
    all_parser.add_argument(
        "--method",
        type=str,
        choices=["prr", "bcpnn", "both"],
        default="both",
        help="信号检测方法 (默认: both)",
    )
    all_parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不使用LLM（使用关键词规则兜底）",
    )
    all_parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="输出目录路径 (默认: output)",
    )
    all_parser.add_argument(
        "--output-graph",
        action="store_true",
        help="生成知识图谱和可视化",
    )
    all_parser.set_defaults(func=cmd_all)

    return parser


def main():
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Set up logging based on verbose flag
    verbose = getattr(args, "verbose", False)
    setup_logging(verbose=verbose, module_name="cli")

    if not args.command:
        parser.print_help()
        print("\n示例用法:")
        print("  python -m src.cli.main extract --his-data data/his.csv --emr-data data/emr.json")
        print("  python -m src.cli.main detect --judgments output/judgments.json")
        print("  python -m src.cli.main report --signals output/signals.json")
        print("  python -m src.cli.main all --his-data data/his.csv --emr-data data/emr.json --output-graph")
        sys.exit(1)

    if verbose:
        logger.info(f"Starting command: {args.command}")
        logger.info(f"Verbose mode enabled")

    try:
        exit_code = args.func(args)
        if verbose:
            logger.info(f"Command completed with exit code: {exit_code}")
        sys.exit(exit_code)
    except Exception as e:
        logger.exception(f"Unexpected error during {args.command}: {e}")
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
