"""LLM-based signal narrative report generator.

This module generates narrative reports for ADR signals using LLM,
providing background, possible mechanisms, and verification suggestions.
"""

import json
import os
import sys
from datetime import datetime
from typing import Optional

from ..data.models import ADRSignal, SignalStrength
from .department_summary import DepartmentSignalSummaryGenerator


# Prompt template for signal narrative generation
SIGNAL_NARRATIVE_PROMPT = """你是一个药物警戒专家，负责为检测到的药物-症状不良反应信号生成分析报告。

任务：根据以下信号统计数据，生成专业的叙述性分析报告，供药剂科工作人员参考核实。

信号基本信息：
- 药物名称：{drug_name}
- 症状名称：{symptom_name}
- 科室：{department}
- 信号强度：{signal_strength}

统计分析结果：
- PRR（比例报告比）：{prr:.2f}（阈值：强信号≥3，中信号≥2，弱信号≥1.5）
- χ²值：{chi2:.2f}（阈值：强信号≥4，中信号≥2）
- IC（信息成分）：{ic:.2f}
- E值：{e_value:.2f}

四格表数据：
- 药物+症状同现数(a)：{a}
- 药物+症状不伴数(b)：{b}
- 其他药物+症状数(c)：{c}
- 其他药物+症状不伴数(d)：{d}

时间窗口分布：
- 短期（0-24小时）：{short_window} 例
- 延迟（24-72小时）：{delayed_window} 例
- 长期（72小时以上）：{long_window} 例

涉及患者数：{total_patients}

请生成一份叙述性分析报告，包含以下部分：

1. **信号背景**：描述该信号的基本情况和统计意义
2. **可能机制**：基于时间窗口分布和药物-症状关联性，分析可能的不良反应机制
3. **核实建议**：建议药剂科如何进一步核实该信号
4. **参考文献提示**：提示可以查阅哪些药物警戒数据库或文献

输出格式（JSON）：
{{
  "signal_background": "信号背景描述（100-200字）",
  "possible_mechanism": "可能机制分析（100-300字）",
  "verification_suggestions": "核实建议（100-200字）",
  "literature_hints": "文献/数据库提示（50-100字）",
  "priority": "high|medium|low",
  "key_findings": ["要点1", "要点2", "要点3"]
}}

请仅输出JSON格式，不要包含其他文字。"""


def call_llm(prompt: str, config: dict, verbose: bool = False) -> str:
    """Call LLM API (OpenAI or Anthropic) based on configuration.

    Args:
        prompt: The prompt to send.
        config: LLM configuration dict.
        verbose: Whether to print debug info.

    Returns:
        The model's response text.

    Raises:
        ValueError: If no API key is configured.
    """
    provider = config.get("provider")
    if not provider or not config.get("api_key"):
        raise ValueError(
            "No LLM API key configured. Set OPENAI_API_KEY or ANTHROPIC_API_KEY "
            "in your environment or .env file."
        )

    if verbose:
        print(f"Calling {provider} model: {config['model']}")

    if provider == "openai":
        return _call_openai(prompt, config["model"], config["api_key"])
    elif provider == "anthropic":
        return _call_anthropic(prompt, config["model"], config["api_key"])
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


def _call_openai(prompt: str, model: str, api_key: str, temperature: float = 0.0) -> str:
    """Call OpenAI API."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("OpenAI SDK not installed. Install with: pip install openai")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个专业的药物警戒专家。"},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content


def _call_anthropic(prompt: str, model: str, api_key: str, temperature: float = 0.0) -> str:
    """Call Anthropic API."""
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError("Anthropic SDK not installed. Install with: pip install anthropic")

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        messages=[
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return response.content[0].text


def load_llm_config() -> dict:
    """Load LLM configuration from environment variables."""
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        return {
            "provider": "openai",
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "api_key": openai_key,
        }

    anthropic_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_KEY")
    if anthropic_key:
        return {
            "provider": "anthropic",
            "model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
            "api_key": anthropic_key,
        }

    return {"provider": None, "model": None, "api_key": None}


class SignalNarrativeGenerator:
    """Generate LLM-based narrative reports for ADR signals."""

    def __init__(
        self,
        use_llm: bool = True,
        model: Optional[str] = None,
        verbose: bool = False,
    ):
        """Initialize the narrative generator.

        Args:
            use_llm: Whether to use LLM for generation.
            model: Override model name (optional).
            verbose: Whether to print debug info.
        """
        self.use_llm = use_llm
        self.verbose = verbose
        self._llm_config = None

        if use_llm:
            self._llm_config = load_llm_config()
            if model:
                self._llm_config["model"] = model
            if not self._llm_config.get("api_key"):
                if verbose:
                    print(
                        "Warning: No LLM API key found. "
                        "Narrative generation will return template results.",
                        file=sys.stderr,
                    )

    def generate_narrative(
        self,
        signal: ADRSignal,
        verbose: bool = False,
    ) -> dict:
        """Generate narrative for a single signal.

        Args:
            signal: The ADR signal to generate narrative for.
            verbose: Whether to print debug info.

        Returns:
            Dict containing narrative sections.
        """
        if not self.use_llm or not self._llm_config.get("api_key"):
            return self._generate_template_narrative(signal)

        # Build prompt
        prompt = SIGNAL_NARRATIVE_PROMPT.format(
            drug_name=signal.drug_name,
            symptom_name=signal.symptom_name,
            department=signal.department or "未知科室",
            signal_strength=signal.signal_strength.value,
            prr=signal.prr or 0.0,
            chi2=signal.prr_chi2 or 0.0,
            ic=signal.ic or 0.0,
            e_value=signal.ic_e_value or 0.0,
            a=signal.a,
            b=signal.b,
            c=signal.c,
            d=signal.d,
            short_window=signal.short_window_count,
            delayed_window=signal.delayed_window_count,
            long_window=signal.long_window_count,
            total_patients=signal.total_patients,
        )

        try:
            response = call_llm(prompt, self._llm_config, verbose=verbose or self.verbose)
            return self._parse_narrative_response(response)
        except Exception as e:
            if verbose or self.verbose:
                print(f"Narrative generation failed: {e}", file=sys.stderr)
            return self._generate_template_narrative(signal)

    def _parse_narrative_response(self, response: str) -> dict:
        """Parse JSON response from LLM.

        Args:
            response: Raw LLM response text.

        Returns:
            Parsed narrative dict.
        """
        try:
            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            json_str = json_str.strip()
            return json.loads(json_str)
        except json.JSONDecodeError:
            return {
                "signal_background": f"信号分析：{response[:200]}...",
                "possible_mechanism": "解析失败，使用模板生成",
                "verification_suggestions": "请人工核实",
                "literature_hints": "暂无",
                "priority": "medium",
                "key_findings": ["LLM解析失败"],
            }

    def _generate_template_narrative(self, signal: ADRSignal) -> dict:
        """Generate template-based narrative when LLM is unavailable.

        Args:
            signal: The ADR signal.

        Returns:
            Template narrative dict.
        """
        strength = signal.signal_strength.value
        prr = signal.prr or 0.0
        chi2 = signal.prr_chi2 or 0.0

        if strength == "strong":
            priority = "high"
            background = (
                f"检测到强信号：{signal.drug_name}与{signal.symptom_name}的关联具有统计学意义。"
                f"PRR={prr:.2f}，χ²={chi2:.2f}，超过强信号阈值。"
                f"该药物-症状组合在数据库中出现频次较高，需要重点关注。"
            )
            mechanism = (
                f"从时间窗口分布看，短期（0-24h）{signal.short_window_count}例，"
                f"延迟（24-72h）{signal.delayed_window_count}例，"
                f"长期（72h+）{signal.long_window_count}例。"
                f"短期出现频次较高，提示可能为药物直接导致的不良反应。"
            )
        elif strength == "moderate":
            priority = "medium"
            background = (
                f"检测到中等信号：{signal.drug_name}与{signal.symptom_name}存在一定关联。"
                f"PRR={prr:.2f}，χ²={chi2:.2f}，达到中等信号阈值。"
                f"建议进一步收集病例信息。"
            )
            mechanism = (
                f"时间窗口分布：短期{signal.short_window_count}例，"
                f"延迟{signal.delayed_window_count}例，长期{signal.long_window_count}例。"
                f"需要结合临床背景综合判断。"
            )
        else:
            priority = "low"
            background = (
                f"检测到弱信号：{signal.drug_name}与{signal.symptom_name}可能存在关联。"
                f"PRR={prr:.2f}，建议持续监测。"
            )
            mechanism = (
                "信号较弱，需要更多病例数据支持进一步判断。"
            )

        suggestions = (
            f"1. 调阅相关病例，确认{signal.symptom_name}与{signal.drug_name}的时间关联性；"
            f"2. 查阅药品说明书和药物警戒数据库；"
            f"3. 如有多例类似报告，建议上报药物警戒部门。"
        )

        literature = (
            f"可查阅：药品说明书、《药物不良反应报告表》、"
            f"WHO-UMC药物警戒数据库、中国药物不良反应监测网。"
        )

        return {
            "signal_background": background,
            "possible_mechanism": mechanism,
            "verification_suggestions": suggestions,
            "literature_hints": literature,
            "priority": priority,
            "key_findings": [
                f"药物：{signal.drug_name}",
                f"症状：{signal.symptom_name}",
                f"信号强度：{strength}",
                f"涉及患者数：{signal.total_patients}",
            ],
        }

    def generate_batch_narratives(
        self,
        signals: list[ADRSignal],
        verbose: bool = False,
    ) -> dict[str, dict]:
        """Generate narratives for multiple signals.

        Args:
            signals: List of ADR signals.
            verbose: Whether to print progress.

        Returns:
            Dict mapping (drug_name, symptom_name) to narrative dict.
        """
        narratives = {}
        total = len(signals)

        for i, signal in enumerate(signals):
            key = (signal.drug_name, signal.symptom_name)
            if verbose:
                print(f"Generating narrative {i+1}/{total}: {key}")

            narratives[key] = self.generate_narrative(signal, verbose=verbose)

        return narratives

    def format_markdown_report(
        self,
        signals: list[ADRSignal],
        narratives: dict[str, dict],
    ) -> str:
        """Format complete narrative report as Markdown.

        Args:
            signals: List of ADR signals.
            narratives: Dict of narratives from generate_batch_narratives.

        Returns:
            Markdown-formatted report string.
        """
        lines = [
            "# 药物-症状信号详细分析报告",
            "",
            f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            f"共分析 {len(signals)} 个信号",
            "",
            "---",
            "",
        ]

        # Sort signals by strength (strong first)
        sorted_signals = sorted(
            signals,
            key=lambda s: (
                -int(s.signal_strength == SignalStrength.STRONG),
                -int(s.signal_strength == SignalStrength.MODERATE),
                -(s.prr or 0),
            ),
        )

        for signal in sorted_signals:
            key = (signal.drug_name, signal.symptom_name)
            narrative = narratives.get(key, {})

            strength_badge = {
                "strong": "🔴 强信号",
                "moderate": "🟡 中信号",
                "weak": "🟢 弱信号",
                "none": "⚪ 无信号",
            }.get(signal.signal_strength.value, signal.signal_strength.value)

            lines.extend([
                f"## {signal.drug_name} → {signal.symptom_name}",
                "",
                f"**{strength_badge}** | 科室：{signal.department or '未知'}",
                "",
            ])

            # Statistics table
            lines.extend([
                "| 指标 | 值 |",
                "|------|-----|",
                f"| PRR | {signal.prr:.2f if signal.prr else '-'} |",
                f"| χ² | {signal.prr_chi2:.2f if signal.prr_chi2 else '-'} |",
                f"| IC | {signal.ic:.2f if signal.ic else '-'} |",
                f"| E值 | {signal.ic_e_value:.2f if signal.ic_e_value else '-'} |",
                f"| 涉及患者 | {signal.total_patients} |",
                "",
            ])

            # Time window distribution
            lines.extend([
                "### 时间窗口分布",
                "",
                f"- 短期（0-24小时）：{signal.short_window_count} 例",
                f"- 延迟（24-72小时）：{signal.delayed_window_count} 例",
                f"- 长期（72小时以上）：{signal.long_window_count} 例",
                "",
            ])

            # LLM narrative sections
            if narrative:
                priority_emoji = {
                    "high": "🔴 高优先级",
                    "medium": "🟡 中优先级",
                    "low": "🟢 低优先级",
                }.get(narrative.get("priority", "medium"), "")

                lines.extend([
                    "### 信号背景",
                    "",
                    narrative.get("signal_background", "暂无"),
                    "",
                    "### 可能机制",
                    "",
                    narrative.get("possible_mechanism", "暂无"),
                    "",
                    "### 核实建议",
                    "",
                    narrative.get("verification_suggestions", "暂无"),
                    "",
                    "### 文献提示",
                    "",
                    narrative.get("literature_hints", "暂无"),
                    "",
                    f"**优先级**：{priority_emoji}",
                    "",
                ])

                key_findings = narrative.get("key_findings", [])
                if key_findings:
                    lines.append("**关键发现**：")
                    for finding in key_findings:
                        lines.append(f"- {finding}")
                    lines.append("")

            lines.append("---")
            lines.append("")

        return "\n".join(lines)

    def save_report(
        self,
        signals: list[ADRSignal],
        narratives: dict[str, dict],
        output_path: str,
    ) -> None:
        """Save narrative report to file.

        Args:
            signals: List of ADR signals.
            narratives: Dict of narratives.
            output_path: Output file path (supports .md, .txt, .json).
        """
        if output_path.endswith(".json"):
            # Save as JSON
            data = {
                "generated_at": datetime.now().isoformat(),
                "signal_count": len(signals),
                "narratives": {
                    f"{drug}_{symptom}": narrative
                    for (drug, symptom), narrative in narratives.items()
                },
            }
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        else:
            # Save as Markdown
            content = self.format_markdown_report(signals, narratives)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(content)


def main():
    """CLI entry point for narrative generation testing."""
    import argparse

    parser = argparse.ArgumentParser(
        description="药物-症状信号叙述性报告生成（使用LLM）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--signals",
        required=True,
        help="信号JSON文件路径",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="输出文件路径（.md 或 .json）",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不使用LLM（仅返回模板结果）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细输出",
    )

    args = parser.parse_args()

    # Load signals
    with open(args.signals, "r", encoding="utf-8") as f:
        signals_data = json.load(f)

    # Parse signals
    signals = []
    for item in signals_data if isinstance(signals_data, list) else signals_data.get("signals", []):
        signal = ADRSignal(
            drug_name=item.get("drug_name", ""),
            symptom_name=item.get("symptom_name", ""),
            department=item.get("department"),
            prr=item.get("prr"),
            prr_chi2=item.get("prr_chi2"),
            ic=item.get("ic"),
            ic_e_value=item.get("ic_e_value"),
            a=item.get("a", 0),
            b=item.get("b", 0),
            c=item.get("c", 0),
            d=item.get("d", 0),
            signal_strength=SignalStrength(item.get("signal_strength", "none")),
            short_window_count=item.get("short_window_count", 0),
            delayed_window_count=item.get("delayed_window_count", 0),
            long_window_count=item.get("long_window_count", 0),
            total_patients=item.get("total_patients", 0),
        )
        signals.append(signal)

    # Generate narratives
    generator = SignalNarrativeGenerator(use_llm=not args.no_llm, verbose=args.verbose)

    print(f"Generating narratives for {len(signals)} signals...")
    narratives = generator.generate_batch_narratives(signals, verbose=args.verbose)

    # Save report
    generator.save_report(signals, narratives, args.output)
    print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()
