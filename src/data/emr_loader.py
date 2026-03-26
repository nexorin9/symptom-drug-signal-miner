"""EMR (Electronic Medical Record) text loader module."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from .models import SymptomMention, SymptomIntensity
from ..logging_config import get_logger, log_exception

# Get logger for this module
logger = get_logger("emr_loader")


class EmrRecordLoader:
    """Loader for Electronic Medical Records from JSON/CSV files."""

    # JSON field mappings (support various naming conventions)
    JSON_FIELD_MAPPINGS = {
        "patient_id": ["patient_id", "patientid", "患者ID", "患者编号", "pat_id", "id"],
        "admission_time": ["admission_time", "admittime", "入院时间", "入院日期", "in_time", "in_time"],
        "discharge_time": ["discharge_time", "dischargetime", "出院时间", "出院日期", "out_time"],
        "chief_complaint": ["chief_complaint", "chiefcomplaint", "主诉", "主诉内容"],
        "present_illness": ["present_illness", "presentillness", "现病史", "病史", "current_history"],
        "progress_notes": ["progress_notes", "progressnotes", "病程记录", "病程", "course"],
        "lab_results": ["lab_results", "labresults", "检验记录", "检验结果", "lab", "inspection"],
        "diagnosis": ["diagnosis", "diagnoses", "诊断", "出院诊断", "admission_diagnosis"],
        "department": ["department", "dept", "科室", "科室名称"],
    }

    # CSV field mappings (flat structure with section prefixes)
    CSV_FIELD_MAPPINGS = {
        "patient_id": ["patient_id", "patientid", "患者ID", "患者编号", "pat_id", "id"],
        "admission_time": ["admission_time", "入院时间"],
        "discharge_time": ["discharge_time", "出院时间"],
        "section": ["section", "章节", "内容类型", "record_type"],
        "content": ["content", "内容", "text", "记录内容"],
        "record_time": ["record_time", "记录时间", "时间"],
        "department": ["department", "科室"],
    }

    # Required fields for validation
    REQUIRED_FIELDS_JSON = ["patient_id"]
    REQUIRED_FIELDS_CSV = ["patient_id", "section", "content"]

    # Date formats to try
    DATE_FORMATS = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%Y年%m月%d日 %H:%M:%S",
        "%Y年%m月%d日 %H:%M",
        "%Y年%m月%d日",
    ]

    def __init__(self, file_path: str):
        """Initialize loader with file path.

        Args:
            file_path: Path to EMR file (JSON or CSV format).
        """
        self.file_path = Path(file_path)
        self._records: list[dict] = []
        self._column_map: dict[str, str] = {}
        self._file_type: Optional[str] = None

    def _validate_file(self) -> None:
        """Validate that file exists and has supported extension."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"EMR data file not found: {self.file_path}")

        suffix = self.file_path.suffix.lower()
        if suffix not in [".json", ".csv"]:
            raise ValueError(f"Unsupported file format: {suffix}. Use .json or .csv")

    def _parse_datetime(self, value) -> Optional[datetime]:
        """Parse datetime from various formats.

        Args:
            value: Datetime value to parse.

        Returns:
            Parsed datetime or None if parsing fails.
        """
        if pd.isna(value) or value is None:
            return None
        if isinstance(value, datetime):
            return value
        if isinstance(value, (int, float)):
            try:
                return pd.Timestamp(value).to_pydatetime()
            except:
                return None

        value_str = str(value).strip()
        for fmt in self.DATE_FORMATS:
            try:
                return datetime.strptime(value_str, fmt)
            except ValueError:
                continue

        try:
            return pd.to_datetime(value_str).to_pydatetime()
        except:
            return None

    def _detect_json_fields(self, data: list | dict) -> dict[str, str]:
        """Auto-detect field mappings from JSON structure.

        Args:
            data: Loaded JSON data.

        Returns:
            Mapping from standard field names to actual field names.
        """
        if isinstance(data, dict):
            fields = data.keys()
        elif isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
            fields = data[0].keys()
        else:
            return {}

        column_map = {}
        fields_lower = {f.lower().strip(): f for f in fields}

        for field, possible_names in self.JSON_FIELD_MAPPINGS.items():
            for name in possible_names:
                if name.lower() in fields_lower:
                    column_map[field] = fields_lower[name.lower()]
                    break

        return column_map

    def _detect_csv_columns(self, df: pd.DataFrame) -> dict[str, str]:
        """Auto-detect column mappings from CSV dataframe.

        Args:
            df: DataFrame with loaded data.

        Returns:
            Mapping from standard field names to actual column names.
        """
        column_map = {}
        df_columns_lower = {col.lower().strip(): col for col in df.columns}

        for field, possible_names in self.CSV_FIELD_MAPPINGS.items():
            for name in possible_names:
                if name.lower() in df_columns_lower:
                    column_map[field] = df_columns_lower[name.lower()]
                    break

        return column_map

    def _load_json(self) -> list[dict]:
        """Load and parse JSON format EMR file.

        Returns:
            List of EMR record dictionaries.

        Raises:
            FileNotFoundError: If file does not exist.
            json.JSONDecodeError: If JSON parsing fails.
            ValueError: If JSON structure is unexpected.
        """
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error in {self.file_path}: {e}")
            raise json.JSONDecodeError(
                f"Invalid JSON in {self.file_path}: {e.msg} at line {e.lineno}, column {e.colno}",
                e.doc,
                e.pos,
            )
        except FileNotFoundError:
            logger.error(f"EMR file not found: {self.file_path}")
            raise

        if isinstance(data, dict):
            # Single record or {"records": [...]}
            if "records" in data:
                logger.debug(f"Loaded EMR records from 'records' key in {self.file_path}")
                return data["records"]
            logger.debug(f"Loaded single EMR record from {self.file_path}")
            return [data]
        elif isinstance(data, list):
            logger.debug(f"Loaded {len(data)} EMR records from {self.file_path}")
            return data
        else:
            logger.error(f"Unexpected JSON structure type: {type(data)} in {self.file_path}")
            raise ValueError(f"Unexpected JSON structure in {self.file_path}")

    def _load_csv(self) -> list[dict]:
        """Load and parse CSV format EMR file.

        Returns:
            List of EMR record dictionaries.
        """
        df = pd.read_csv(self.file_path, dtype=str)
        df = df.fillna("")
        return df.to_dict("records")

    def load(self, start_time: Optional[datetime] = None, end_time: Optional[datetime] = None) -> list[dict]:
        """Load EMR records from file with optional time filtering.

        Args:
            start_time: Filter records with admission_time >= start_time (optional).
            end_time: Filter records with admission_time <= end_time (optional).

        Returns:
            List of EMR record dictionaries.

        Raises:
            FileNotFoundError: If file does not exist.
            ValueError: If file format is unsupported or required columns are missing.
        """
        self._validate_file()

        suffix = self.file_path.suffix.lower()
        self._file_type = suffix[1:]  # 'json' or 'csv'

        if suffix == ".json":
            self._records = self._load_json()
            self._column_map = self._detect_json_fields(self._records)
        else:
            df_records = self._load_csv()
            self._records = df_records
            self._column_map = self._detect_csv_columns(pd.DataFrame(self._records))

        # Validate required fields
        required = self.REQUIRED_FIELDS_JSON if suffix == ".json" else self.REQUIRED_FIELDS_CSV
        missing_fields = [f for f in required if f not in self._column_map]
        if missing_fields:
            raise ValueError(
                f"Missing required fields in EMR data: {missing_fields}. "
                f"Available fields: {list(self._column_map.keys()) if self._column_map else 'unknown'}. "
                f"Please ensure file has required fields."
            )

        # Apply time filtering if specified
        if start_time or end_time:
            filtered_records = []
            for record in self._records:
                admission_field = self._column_map.get("admission_time")
                if admission_field and admission_field in record:
                    record_time = self._parse_datetime(record.get(admission_field))
                    if record_time:
                        if start_time and record_time < start_time:
                            continue
                        if end_time and record_time > end_time:
                            continue
                filtered_records.append(record)
            self._records = filtered_records

        return self._records

    def get_records(self) -> list[dict]:
        """Get loaded records.

        Returns:
            List of raw EMR record dictionaries.
        """
        return self._records

    def get_text_sections(self, record: dict) -> dict[str, str]:
        """Extract text sections from a single EMR record.

        Args:
            record: Single EMR record dictionary.

        Returns:
            Dictionary with section names and their text content.
        """
        sections = {}

        # JSON format: extract known sections
        if self._file_type == "json":
            section_fields = [
                ("chief_complaint", "主诉"),
                ("present_illness", "现病史"),
                ("progress_notes", "病程记录"),
                ("lab_results", "检验记录"),
                ("diagnosis", "诊断"),
            ]
            for field_key, section_name in section_fields:
                actual_field = self._column_map.get(field_key, field_key)
                if actual_field in record:
                    content = record[actual_field]
                    if content and str(content).strip():
                        sections[section_name] = str(content).strip()

        # CSV format: section is in a column
        else:
            section_field = self._column_map.get("section", "section")
            content_field = self._column_map.get("content", "content")
            record_time_field = self._column_map.get("record_time")

            # Group by section
            current_section = None
            section_content = []

            for rec in self._records:
                if self._column_map.get("patient_id") in rec:
                    rec_patient = rec.get(self._column_map.get("patient_id", "patient_id"))
                    record_patient = record.get(self._column_map.get("patient_id", "patient_id"))
                    if rec_patient != record_patient:
                        continue

                sec = rec.get(section_field, "")
                content = rec.get(content_field, "")

                if sec != current_section:
                    if current_section and section_content:
                        sections[current_section] = "\n".join(section_content)
                    current_section = sec
                    section_content = []

                if content:
                    section_content.append(str(content))

            if current_section and section_content:
                sections[current_section] = "\n".join(section_content)

        return sections

    def extract_symptom_mentions(self, record: dict) -> list[SymptomMention]:
        """Extract symptom mentions from a single EMR record.

        Note: This is a placeholder that returns empty list.
        Actual symptom extraction is done by the NLP module.

        Args:
            record: Single EMR record dictionary.

        Returns:
            List of SymptomMention objects (empty from this loader).
        """
        # Get patient_id
        patient_id_field = self._column_map.get("patient_id", "patient_id")
        patient_id = record.get(patient_id_field, "")

        if not patient_id:
            return []

        # Get admission time for temporal reference
        admission_field = self._column_map.get("admission_time")
        admission_time = None
        if admission_field and admission_field in record:
            admission_time = self._parse_datetime(record.get(admission_field))

        # This loader just loads raw text; actual symptom extraction
        # is performed by the NLP module (symptom_extractor.py)
        # This method exists for API consistency
        return []

    def get_stats(self) -> dict:
        """Get statistics about loaded records.

        Returns:
            Dictionary with statistics.
        """
        return {
            "total_records": len(self._records),
            "file_type": self._file_type,
            "column_mapping": self._column_map,
        }


def main():
    """CLI entry point for EMR data loading."""
    parser = argparse.ArgumentParser(
        description="加载电子病历文本数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--emr-data",
        required=True,
        help="电子病历文件路径 (JSON或CSV格式)",
    )
    parser.add_argument(
        "--output",
        help="输出JSON文件路径 (可选，默认输出到stdout)",
    )
    parser.add_argument(
        "--start-time",
        help="起始时间过滤 (YYYY-MM-DD格式, 可选)",
    )
    parser.add_argument(
        "--end-time",
        help="结束时间过滤 (YYYY-MM-DD格式, 可选)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细输出",
    )

    args = parser.parse_args()

    try:
        # Parse time filters
        start_time = None
        end_time = None
        if args.start_time:
            start_time = datetime.strptime(args.start_time, "%Y-%m-%d")
        if args.end_time:
            end_time = datetime.strptime(args.end_time, "%Y-%m-%d")

        if args.verbose:
            print(f"Loading EMR data from: {args.emr_data}")
            if start_time:
                print(f"Filter: start_time >= {start_time}")
            if end_time:
                print(f"Filter: end_time <= {end_time}")

        loader = EmrRecordLoader(args.emr_data)
        records = loader.load(start_time=start_time, end_time=end_time)

        if args.verbose:
            stats = loader.get_stats()
            print(f"Loaded {len(records)} records")
            print(f"File type: {stats['file_type']}")
            print(f"Column mapping: {stats['column_mapping']}")

        # Output records
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
            if args.verbose:
                print(f"Output written to: {args.output}")
        else:
            print(json.dumps(records, ensure_ascii=False, indent=2, default=str))

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
