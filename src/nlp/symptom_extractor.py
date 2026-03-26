"""Symptom entity extraction using LLM (OpenAI/Anthropic) with zero-shot prompting."""

import json
import os
import re
import sys
from datetime import datetime
from typing import Optional

import pandas as pd
from dateutil import parser as date_parser

from ..data.models import SymptomMention, SymptomIntensity
from ..llm_utils import (
    LLMCaller,
    LLMRetryError,
    LLMTimeoutError,
    create_llm_caller,
)
from ..logging_config import get_logger, log_exception

logger = get_logger("symptom_extractor")


# Zero-shot prompt template for symptom extraction
SYMPTOM_EXTRACTION_PROMPT = """你是一个医学文本症状提取专家。请从以下病历文本中提取所有症状实体。

任务要求：
1. 提取症状名称、出现时间、描述强度
2. 强度分为：mild（轻度）、moderate（中度）、severe（重度）
3. 注意是否定表达（如"无恶心"、"未诉腹痛"），这类不应作为症状出现
4. 时间参照入院时间：{admission_time_str}
5. 只提取明确的症状描述，不提取检查结果、诊断结论

输出格式（JSON数组）：
[
  {{
    "symptom_name": "症状名称",
    "mention_time": "YYYY-MM-DD HH:MM:SS 或 null（如无法确定）",
    "intensity": "mild|moderate|severe|unknown",
    "description": "原文中描述该症状的语句",
    "source_section": "主诉|现病史|病程记录|其他",
    "negated": false
  }}
]

如果未发现任何症状，返回空数组：[]

病历文本：
{emr_text}

请仅输出JSON数组，不要包含其他文字。"""


def parse_datetime_flexible(value) -> Optional[datetime]:
    """Parse datetime from various formats, including Chinese date expressions."""
    if pd.isna(value) or value is None:
        return None
    if isinstance(value, datetime):
        return value

    value_str = str(value).strip()

    # Try common formats
    date_formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d",
    ]

    for fmt in date_formats:
        try:
            return datetime.strptime(value_str, fmt)
        except ValueError:
            continue

    # Handle Chinese format: 2023年10月15日 14:30
    chinese_pattern = r"(\d+)年(\d+)月(\d+)日\s*(\d+)?:?\d*"
    match = re.match(chinese_pattern, value_str)
    if match:
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        hour = int(match.group(4)) if match.group(4) else 0
        return datetime(year, month, day, hour)

    # Fallback to dateutil
    try:
        return date_parser.parse(value_str, fuzzy=True)
    except:
        return None


def load_llm_config() -> dict:
    """Load LLM configuration from environment variables.

    Returns:
        Dictionary with 'provider' (openai|anthropic), 'model', 'api_key'.
    """
    # Check for OpenAI
    openai_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if openai_key:
        return {
            "provider": "openai",
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "api_key": openai_key,
        }

    # Check for Anthropic
    anthropic_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_KEY")
    if anthropic_key:
        return {
            "provider": "anthropic",
            "model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
            "api_key": anthropic_key,
        }

    return {"provider": None, "model": None, "api_key": None}


def call_openai(prompt: str, model: str, api_key: str, temperature: float = 0.0, timeout: float = 60.0) -> str:
    """Call OpenAI API for symptom extraction with timeout support.

    Args:
        prompt: The prompt to send to the model.
        model: Model name (e.g., gpt-4o-mini).
        api_key: API key.
        temperature: Sampling temperature.
        timeout: Request timeout in seconds.

    Returns:
        The model's response text.
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "OpenAI SDK not installed. Install with: pip install openai"
        )

    client = OpenAI(api_key=api_key, timeout=timeout)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个专业的医学文本分析助手。"},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content


def call_anthropic(prompt: str, model: str, api_key: str, temperature: float = 0.0, timeout: float = 60.0) -> str:
    """Call Anthropic API for symptom extraction with timeout support.

    Args:
        prompt: The prompt to send to the model.
        model: Model name (e.g., claude-sonnet-4-20250514).
        api_key: API key.
        temperature: Sampling temperature.
        timeout: Request timeout in seconds.

    Returns:
        The model's response text.
    """
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError(
            "Anthropic SDK not installed. Install with: pip install anthropic"
        )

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


def call_llm(prompt: str, config: dict, verbose: bool = False, timeout: float = 60.0) -> str:
    """Call LLM API (OpenAI or Anthropic) based on configuration with retry logic.

    Args:
        prompt: The prompt to send.
        config: LLM configuration dict from load_llm_config().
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
                call_openai,
                prompt,
                config["model"],
                config["api_key"],
                timeout=timeout,
            )
        elif provider == "anthropic":
            caller = create_llm_caller(verbose=verbose)
            return caller.call(
                call_anthropic,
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


def extract_symptoms_from_text(
    emr_text: str,
    patient_id: str,
    admission_time: Optional[datetime] = None,
    section: str = "未知",
    use_llm: bool = True,
    verbose: bool = False,
) -> list[SymptomMention]:
    """Extract symptom entities from EMR text using LLM.

    Args:
        emr_text: The EMR text content to analyze.
        patient_id: Patient identifier.
        admission_time: Admission time for temporal reference.
        section: EMR section name (e.g., '主诉', '现病史').
        use_llm: Whether to use LLM. If False, returns empty list.
        verbose: Whether to print debug info.

    Returns:
        List of SymptomMention objects.
    """
    if not use_llm:
        return []

    # Prepare admission time string
    if admission_time:
        admission_time_str = admission_time.strftime("%Y-%m-%d %H:%M:%S")
    else:
        admission_time_str = "未知（请从文本中推断时间）"

    # Build prompt
    prompt = SYMPTOM_EXTRACTION_PROMPT.format(
        admission_time_str=admission_time_str,
        emr_text=emr_text[:8000],  # Limit text length to avoid token overflow
    )

    # Call LLM
    config = load_llm_config()

    try:
        response = call_llm(prompt, config, verbose=verbose)
    except Exception as e:
        if verbose:
            print(f"LLM call failed: {e}", file=sys.stderr)
        return []

    # Parse JSON response
    try:
        # Try to extract JSON from response (handle potential markdown code blocks)
        json_str = response.strip()
        if json_str.startswith("```"):
            json_str = re.sub(r"```json\s*", "", json_str)
            json_str = re.sub(r"```\s*$", "", json_str)
        json_str = json_str.strip()

        symptoms_data = json.loads(json_str)
    except json.JSONDecodeError as e:
        if verbose:
            print(f"JSON parse error: {e}\nResponse: {response[:500]}", file=sys.stderr)
        return []

    # Convert to SymptomMention objects
    symptoms = []
    for item in symptoms_data:
        if not isinstance(item, dict):
            continue

        # Parse mention time
        mention_time = None
        if item.get("mention_time"):
            mention_time = parse_datetime_flexible(item["mention_time"])

        # Map intensity string to enum
        intensity_str = item.get("intensity", "unknown").lower()
        intensity_map = {
            "mild": SymptomIntensity.MILD,
            "moderate": SymptomIntensity.MODERATE,
            "severe": SymptomIntensity.SEVERE,
        }
        intensity = intensity_map.get(intensity_str, SymptomIntensity.UNKNOWN)

        symptom = SymptomMention(
            patient_id=patient_id,
            symptom_name=item.get("symptom_name", "").strip(),
            mention_time=mention_time,
            intensity=intensity,
            description=item.get("description", ""),
            source_section=item.get("source_section", section),
            negated=item.get("negated", False),
        )
        symptoms.append(symptom)

    return symptoms


class SymptomExtractor:
    """LLM-based symptom entity extractor for EMR text."""

    def __init__(
        self,
        use_llm: bool = True,
        model: Optional[str] = None,
        verbose: bool = False,
    ):
        """Initialize the symptom extractor.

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
                        "Symptom extraction will return empty results.",
                        file=sys.stderr,
                    )

    def extract_from_patient(
        self,
        patient_id: str,
        emr_sections: dict[str, str],
        admission_time: Optional[datetime] = None,
    ) -> list[SymptomMention]:
        """Extract symptoms from all sections of a patient's EMR.

        Args:
            patient_id: Patient identifier.
            emr_sections: Dictionary mapping section name to section text.
            admission_time: Admission time for temporal reference.

        Returns:
            List of extracted SymptomMention objects.
        """
        all_symptoms = []

        for section_name, section_text in emr_sections.items():
            if not section_text or not section_text.strip():
                continue

            symptoms = extract_symptoms_from_text(
                emr_text=section_text,
                patient_id=patient_id,
                admission_time=admission_time,
                section=section_name,
                use_llm=self.use_llm,
                verbose=self.verbose,
            )
            all_symptoms.extend(symptoms)

        return all_symptoms

    def extract_batch(
        self,
        patients_data: list[dict],
        text_field: str = "text",
        patient_id_field: str = "patient_id",
        admission_time_field: Optional[str] = "admission_time",
        section_field: Optional[str] = "section",
    ) -> list[SymptomMention]:
        """Batch extract symptoms from multiple patient records.

        Args:
            patients_data: List of patient record dictionaries.
            text_field: Field name containing the text to analyze.
            patient_id_field: Field name for patient ID.
            admission_time_field: Field name for admission time (optional).
            section_field: Field name for section name (optional).

        Returns:
            List of all extracted SymptomMention objects.
        """
        all_symptoms = []

        for record in patients_data:
            patient_id = str(record.get(patient_id_field, ""))
            if not patient_id:
                continue

            # Get admission time
            admission_time = None
            if admission_time_field and admission_time_field in record:
                admission_time = parse_datetime_flexible(record[admission_time_field])

            # Get text content
            text = record.get(text_field, "")
            if not text:
                continue

            # Get section name
            section = record.get(section_field, "未知") if section_field else "未知"

            symptoms = extract_symptoms_from_text(
                emr_text=text,
                patient_id=patient_id,
                admission_time=admission_time,
                section=section,
                use_llm=self.use_llm,
                verbose=self.verbose,
            )
            all_symptoms.extend(symptoms)

        return all_symptoms

    def extract_from_emr_loader(
        self,
        emr_loader,
        records: list[dict],
    ) -> list[SymptomMention]:
        """Extract symptoms from records loaded by EmrRecordLoader.

        Args:
            emr_loader: An EmrRecordLoader instance.
            records: List of EMR record dicts from emr_loader.

        Returns:
            List of SymptomMention objects.
        """
        all_symptoms = []

        for record in records:
            patient_id_field = emr_loader._column_map.get("patient_id", "patient_id")
            patient_id = str(record.get(patient_id_field, ""))
            if not patient_id:
                continue

            # Get admission time
            admission_time = None
            admission_field = emr_loader._column_map.get("admission_time")
            if admission_field and admission_field in record:
                admission_time = emr_loader._parse_datetime(record.get(admission_field))

            # Get text sections
            sections = emr_loader.get_text_sections(record)

            # Extract symptoms from each section
            for section_name, section_text in sections.items():
                if not section_text.strip():
                    continue

                symptoms = extract_symptoms_from_text(
                    emr_text=section_text,
                    patient_id=patient_id,
                    admission_time=admission_time,
                    section=section_name,
                    use_llm=self.use_llm,
                    verbose=self.verbose,
                )
                all_symptoms.extend(symptoms)

        return all_symptoms


def main():
    """CLI entry point for symptom extraction testing."""
    import argparse

    parser = argparse.ArgumentParser(
        description="从病历文本中抽取症状实体（使用LLM）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--text",
        help="病历文本内容（也可使用 --file 指定文件）",
    )
    parser.add_argument(
        "--file",
        help="病历文本文件路径",
    )
    parser.add_argument(
        "--patient-id",
        default="TEST001",
        help="患者ID（默认：TEST001）",
    )
    parser.add_argument(
        "--admission-time",
        help="入院时间（YYYY-MM-DD格式）",
    )
    parser.add_argument(
        "--output",
        help="输出JSON文件路径",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不使用LLM（仅返回空结果，用于测试）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细输出",
    )

    args = parser.parse_args()

    # Get text content
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    else:
        # Default test text
        text = """主诉：腹痛3天，加重伴恶心1天。

现病史：患者3天前无明显诱因出现腹痛，呈阵发性绞痛，以右下腹为著，伴有恶心，无呕吐。1天前腹痛加重，伴有腹胀，无发热。

入院时间：2024-01-15 09:00:00"""

    # Parse admission time
    admission_time = None
    if args.admission_time:
        admission_time = datetime.strptime(args.admission_time, "%Y-%m-%d")

    # Extract symptoms
    symptoms = extract_symptoms_from_text(
        emr_text=text,
        patient_id=args.patient_id,
        admission_time=admission_time,
        section="测试",
        use_llm=not args.no_llm,
        verbose=args.verbose,
    )

    # Output results
    result = [s.model_dump(mode="json") for s in symptoms]
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Results written to: {args.output}")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()