"""Drug-symptom causal relationship extraction using LLM with temporal window logic."""

import json
import os
import sys
from datetime import datetime
from typing import Optional

from ..data.models import (
    CausalJudgment,
    CausalStrength,
    DrugSymptomPair,
)
from ..llm_utils import (
    LLMCaller,
    LLMRetryError,
    LLMTimeoutError,
    create_llm_caller,
)
from ..logging_config import get_logger, log_exception

logger = get_logger("causal_extractor")


# Prompt template for causal relationship judgment
CAUSAL_JUDGMENT_PROMPT = """你是一个药物警戒专家，负责判断药物与症状之间的时间关联性。

任务：根据以下信息，判断该症状是否可能与指定药物存在因果关系。

药物信息：
- 药物名称：{drug_name}
- 给药时间：{drug_time}

症状信息：
- 症状名称：{symptom_name}
- 症状出现时间：{symptom_time}
- 时间间隔：{time_delta_hours:.1f} 小时（症状出现在给药后）
- 时间窗口类型：{temporal_window}

时间窗口说明：
- 短期（0-24小时）：症状出现在给药后24小时内，药物作为直接诱因的可能性较高
- 延迟（24-72小时）：症状出现在给药后24-72小时，药物作为诱因的可能性中等
- 长期（72小时以上）：症状出现在给药后72小时以后，直接因果关联的可能性较低

请分析以下因素进行判断：
1. 时间关联性（时间窗口是否合理）
2. 药理学已知性（该药物是否已知可能引起此症状）
3. 症状与药物的特异性和一致性
4. 其他可能的混杂因素（如基础疾病、其他用药）

输出格式（JSON）：
{{
  "causal_strength": "strong|weak|none",
  "reason": "判断理由（50-200字）",
  "temporal_plausibility": "high|medium|low",
  "alternative_explanation": "其他可能的解释（如有）"
}}

判断标准：
- strong：时间窗口合理（短期或延迟）、药理学上已知该药物可引起此症状、无明显混杂因素
- weak：时间窗口部分合理、药理学上可能相关但不确定、存在一定混杂因素
- none：时间窗口不合理（长期）、症状与药物无已知关联、有明显其他原因

请仅输出JSON格式，不要包含其他文字。"""


def call_llm(prompt: str, config: dict, verbose: bool = False, timeout: float = 60.0) -> str:
    """Call LLM API (OpenAI or Anthropic) based on configuration with retry logic.

    Args:
        prompt: The prompt to send.
        config: LLM configuration dict.
        verbose: Whether to print debug info.
        timeout: Request timeout in seconds.

    Returns:
        The model's response text.

    Raises:
        ValueError: If no API key is configured.
        LLMRetryError: If all retry attempts fail.
    """
    provider = config.get("provider")
    if not provider or not config.get("api_key"):
        raise ValueError(
            "No LLM API key configured. Set OPENAI_API_KEY or ANTHROPIC_API_KEY "
            "in your environment or .env file."
        )

    if verbose:
        logger.debug(f"Calling {provider} model: {config['model']} (timeout={timeout}s)")

    try:
        if provider == "openai":
            caller = create_llm_caller(verbose=verbose)
            return caller.call(
                _call_openai,
                prompt,
                config["model"],
                config["api_key"],
                timeout=timeout,
            )
        elif provider == "anthropic":
            caller = create_llm_caller(verbose=verbose)
            return caller.call(
                _call_anthropic,
                prompt,
                config["model"],
                config["api_key"],
                timeout=timeout,
            )
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")
    except LLMRetryError as e:
        logger.error(f"LLM call failed after retries: {e}")
        raise
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        raise


def _call_openai(prompt: str, model: str, api_key: str, temperature: float = 0.0, timeout: float = 60.0) -> str:
    """Call OpenAI API with timeout support.

    Args:
        prompt: The prompt to send.
        model: Model name.
        api_key: API key.
        temperature: Sampling temperature.
        timeout: Request timeout in seconds.

    Returns:
        The model's response text.

    Raises:
        ImportError: If OpenAI SDK is not installed.
        Exception: Any error from the OpenAI API.
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("OpenAI SDK not installed. Install with: pip install openai")

    client = OpenAI(api_key=api_key, timeout=timeout)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个专业的药物警戒专家。"},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content


def _call_anthropic(prompt: str, model: str, api_key: str, temperature: float = 0.0, timeout: float = 60.0) -> str:
    """Call Anthropic API with timeout support.

    Args:
        prompt: The prompt to send.
        model: Model name.
        api_key: API key.
        temperature: Sampling temperature.
        timeout: Request timeout in seconds.

    Returns:
        The model's response text.

    Raises:
        ImportError: If Anthropic SDK is not installed.
        Exception: Any error from the Anthropic API.
    """
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError("Anthropic SDK not installed. Install with: pip install anthropic")

    client = Anthropic(api_key=api_key, timeout=timeout)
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


def judge_causal_relationship(
    drug_name: str,
    symptom_name: str,
    drug_time: datetime,
    symptom_time: datetime,
    time_delta_hours: float,
    temporal_window: str,
    patient_id: str = "UNKNOWN",
    use_llm: bool = True,
    verbose: bool = False,
) -> CausalJudgment:
    """Judge causal relationship between a drug and symptom pair using LLM.

    Args:
        drug_name: Name of the drug.
        symptom_name: Name of the symptom.
        drug_time: Drug administration time.
        symptom_time: Symptom mention time.
        time_delta_hours: Time difference in hours.
        temporal_window: Temporal window type ('short', 'delayed', 'long').
        patient_id: Patient identifier for context.
        use_llm: Whether to use LLM. If False, returns NONE.
        verbose: Whether to print debug info.

    Returns:
        CausalJudgment object with the judgment result.
    """
    if not use_llm:
        return CausalJudgment(
            patient_id=patient_id,
            drug_name=drug_name,
            symptom_name=symptom_name,
            causal_strength=CausalStrength.NONE,
            reason="LLM disabled, defaulting to no causal relationship",
            temporal_window=temporal_window,
        )

    # Map temporal window to description
    window_desc = {
        "short": "短期（0-24小时）",
        "delayed": "延迟（24-72小时）",
        "long": "长期（72小时以上）",
    }.get(temporal_window, temporal_window)

    # Build prompt
    prompt = CAUSAL_JUDGMENT_PROMPT.format(
        drug_name=drug_name,
        drug_time=drug_time.strftime("%Y-%m-%d %H:%M:%S"),
        symptom_name=symptom_name,
        symptom_time=symptom_time.strftime("%Y-%m-%d %H:%M:%S"),
        time_delta_hours=time_delta_hours,
        temporal_window=window_desc,
    )

    # Call LLM
    config = load_llm_config()

    try:
        response = call_llm(prompt, config, verbose=verbose)
    except Exception as e:
        if verbose:
            print(f"LLM call failed: {e}", file=sys.stderr)
        return CausalJudgment(
            patient_id=patient_id,
            drug_name=drug_name,
            symptom_name=symptom_name,
            causal_strength=CausalStrength.NONE,
            reason=f"LLM call failed: {str(e)}",
            temporal_window=temporal_window,
            llm_model=config.get("model"),
        )

    # Parse JSON response
    try:
        json_str = response.strip()
        if json_str.startswith("```"):
            json_str = json_str.split("```")[1]
            if json_str.startswith("json"):
                json_str = json_str[4:]
        json_str = json_str.strip()

        result_data = json.loads(json_str)
    except json.JSONDecodeError as e:
        if verbose:
            print(f"JSON parse error: {e}\nResponse: {response[:500]}", file=sys.stderr)
        return CausalJudgment(
            patient_id=patient_id,
            drug_name=drug_name,
            symptom_name=symptom_name,
            causal_strength=CausalStrength.NONE,
            reason=f"Failed to parse LLM response: {str(e)}",
            temporal_window=temporal_window,
            llm_model=config.get("model"),
        )

    # Map causal strength string to enum
    strength_str = result_data.get("causal_strength", "none").lower()
    strength_map = {
        "strong": CausalStrength.STRONG,
        "weak": CausalStrength.WEAK,
        "none": CausalStrength.NONE,
    }
    causal_strength = strength_map.get(strength_str, CausalStrength.NONE)

    return CausalJudgment(
        patient_id=patient_id,
        drug_name=drug_name,
        symptom_name=symptom_name,
        causal_strength=causal_strength,
        reason=result_data.get("reason", "No reason provided"),
        temporal_window=temporal_window,
        llm_model=config.get("model"),
    )


def judge_from_pair(
    pair: DrugSymptomPair,
    use_llm: bool = True,
    verbose: bool = False,
) -> CausalJudgment:
    """Judge causal relationship from a DrugSymptomPair object.

    Args:
        pair: DrugSymptomPair object with temporal information.
        use_llm: Whether to use LLM.
        verbose: Whether to print debug info.

    Returns:
        CausalJudgment object.
    """
    return judge_causal_relationship(
        drug_name=pair.drug_name,
        symptom_name=pair.symptom_name,
        drug_time=pair.drug_admin_time,
        symptom_time=pair.symptom_mention_time,
        time_delta_hours=pair.time_delta_hours,
        temporal_window=pair.temporal_window,
        patient_id=pair.patient_id,
        use_llm=use_llm,
        verbose=verbose,
    )


class CausalExtractor:
    """LLM-based causal relationship extractor for drug-symptom pairs."""

    def __init__(
        self,
        use_llm: bool = True,
        model: Optional[str] = None,
        verbose: bool = False,
    ):
        """Initialize the causal extractor.

        Args:
            use_llm: Whether to use LLM for extraction.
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
                        "Causal extraction will return NONE results.",
                        file=sys.stderr,
                    )

    def judge_batch(
        self,
        pairs: list[DrugSymptomPair],
        verbose: bool = False,
    ) -> list[CausalJudgment]:
        """Batch process drug-symptom pairs for causal judgment.

        Args:
            pairs: List of DrugSymptomPair objects.
            verbose: Whether to print progress.

        Returns:
            List of CausalJudgment objects.
        """
        judgments = []
        total = len(pairs)

        for i, pair in enumerate(pairs):
            if verbose:
                print(f"Processing pair {i+1}/{total}: {pair.drug_name} -> {pair.symptom_name}")

            judgment = judge_from_pair(
                pair=pair,
                use_llm=self.use_llm,
                verbose=self.verbose or verbose,
            )
            judgments.append(judgment)

        return judgments

    def judge_by_patient(
        self,
        pairs: list[DrugSymptomPair],
        patient_id: str,
        verbose: bool = False,
    ) -> list[CausalJudgment]:
        """Judge causal relationships for a specific patient.

        Args:
            pairs: List of DrugSymptomPair objects.
            patient_id: Patient ID to filter by.
            verbose: Whether to print progress.

        Returns:
            List of CausalJudgment objects for the patient.
        """
        patient_pairs = [p for p in pairs if p.patient_id == patient_id]
        return self.judge_batch(patient_pairs, verbose=verbose)

    def get_significant_pairs(
        self,
        judgments: list[CausalJudgment],
        min_strength: CausalStrength = CausalStrength.WEAK,
    ) -> list[CausalJudgment]:
        """Filter judgments to significant causal relationships.

        Args:
            judgments: List of CausalJudgment objects.
            min_strength: Minimum strength to include (default WEAK).

        Returns:
            Filtered list of judgments.
        """
        strength_order = {
            CausalStrength.NONE: 0,
            CausalStrength.WEAK: 1,
            CausalStrength.STRONG: 2,
        }

        min_level = strength_order.get(min_strength, 0)
        return [
            j for j in judgments
            if strength_order.get(j.causal_strength, 0) >= min_level
        ]


def main():
    """CLI entry point for causal extraction testing."""
    import argparse
    from datetime import timedelta

    parser = argparse.ArgumentParser(
        description="药物-症状因果关系抽取（使用LLM）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--drug-name",
        default="阿司匹林",
        help="药物名称（默认：阿司匹林）",
    )
    parser.add_argument(
        "--symptom-name",
        default="恶心",
        help="症状名称（默认：恶心）",
    )
    parser.add_argument(
        "--drug-time",
        default="2024-01-15 08:00:00",
        help="给药时间（默认：2024-01-15 08:00:00）",
    )
    parser.add_argument(
        "--symptom-time",
        default="2024-01-15 12:00:00",
        help="症状出现时间（默认：2024-01-15 12:00:00）",
    )
    parser.add_argument(
        "--patient-id",
        default="TEST001",
        help="患者ID（默认：TEST001）",
    )
    parser.add_argument(
        "--output",
        help="输出JSON文件路径",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不使用LLM（仅返回NONE结果，用于测试）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细输出",
    )

    args = parser.parse_args()

    # Parse times
    drug_time = datetime.strptime(args.drug_time, "%Y-%m-%d %H:%M:%S")
    symptom_time = datetime.strptime(args.symptom_time, "%Y-%m-%d %H:%M:%S")

    # Calculate time delta
    delta = symptom_time - drug_time
    time_delta_hours = delta.total_seconds() / 3600

    # Determine temporal window
    if time_delta_hours <= 24:
        temporal_window = "short"
    elif time_delta_hours <= 72:
        temporal_window = "delayed"
    else:
        temporal_window = "long"

    # Judge causal relationship
    judgment = judge_causal_relationship(
        drug_name=args.drug_name,
        symptom_name=args.symptom_name,
        drug_time=drug_time,
        symptom_time=symptom_time,
        time_delta_hours=time_delta_hours,
        temporal_window=temporal_window,
        patient_id=args.patient_id,
        use_llm=not args.no_llm,
        verbose=args.verbose,
    )

    # Output results
    result = judgment.model_dump(mode="json")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Results written to: {args.output}")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
