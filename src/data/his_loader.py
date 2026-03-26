"""HIS drug record loader module."""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from .models import DrugRecord
from ..logging_config import get_logger, log_exception

# Get logger for this module
logger = get_logger("his_loader")


class HisDrugRecordLoader:
    """Loader for HIS drug administration records from CSV/Excel files."""

    # Default column mappings (English/Chinese field names supported)
    COLUMN_MAPPINGS = {
        "patient_id": ["patient_id", "patientid", "患者ID", "患者编号", "pat_id"],
        "drug_name": ["drug_name", "drugname", "药品名称", "药物名称", "drug"],
        "admin_time": ["admin_time", "admintime", "给药时间", "用药时间", "time", "datetime"],
        "dosage": ["dosage", "dose", "剂量", "用量", "amount"],
        "department": ["department", "dept", "科室", "科室名称", "department_name"],
        "route": ["route", "route_of_admin", "给药途径", "用药途径", "administration_route"],
    }

    # Required fields for validation
    REQUIRED_FIELDS = ["patient_id", "drug_name", "admin_time"]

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
            file_path: Path to HIS drug record CSV/Excel file.
        """
        self.file_path = Path(file_path)
        self.df: Optional[pd.DataFrame] = None
        self._column_map: dict[str, str] = {}

    def _validate_file(self) -> None:
        """Validate that file exists and has supported extension."""
        if not self.file_path.exists():
            logger.error(f"HIS data file not found: {self.file_path}")
            raise FileNotFoundError(f"HIS data file not found: {self.file_path}")

        suffix = self.file_path.suffix.lower()
        if suffix not in [".csv", ".xlsx", ".xls"]:
            logger.error(f"Unsupported HIS file format: {suffix}")
            raise ValueError(f"Unsupported file format: {suffix}. Use .csv or .xlsx")

    def _detect_columns(self, df: pd.DataFrame) -> dict[str, str]:
        """Auto-detect column mappings from dataframe columns.

        Args:
            df: DataFrame with loaded data.

        Returns:
            Mapping from standard field names to actual column names.
        """
        column_map = {}
        df_columns_lower = {col.lower().strip(): col for col in df.columns}

        for field, possible_names in self.COLUMN_MAPPINGS.items():
            for name in possible_names:
                if name.lower() in df_columns_lower:
                    column_map[field] = df_columns_lower[name.lower()]
                    break
        return column_map

    def _parse_datetime(self, value) -> Optional[datetime]:
        """Parse datetime from various formats.

        Args:
            value: Datetime value to parse.

        Returns:
            Parsed datetime or None if parsing fails.
        """
        if pd.isna(value):
            return None
        if isinstance(value, datetime):
            return value
        if isinstance(value, (int, float)):
            # Handle Excel serial date format
            try:
                return pd.Timestamp(value).to_pydatetime()
            except:
                return None

        # Try parsing as string with various formats
        value_str = str(value).strip()
        for fmt in self.DATE_FORMATS:
            try:
                return datetime.strptime(value_str, fmt)
            except ValueError:
                continue

        # Try pandas parsing as fallback
        try:
            return pd.to_datetime(value_str).to_pydatetime()
        except:
            return None

    def load(self) -> list[DrugRecord]:
        """Load HIS drug records from file.

        Returns:
            List of DrugRecord objects.

        Raises:
            FileNotFoundError: If file does not exist.
            ValueError: If file format is unsupported or required columns are missing.
        """
        self._validate_file()

        # Read file
        suffix = self.file_path.suffix.lower()
        if suffix == ".csv":
            self.df = pd.read_csv(self.file_path, dtype=str)
        else:
            self.df = pd.read_excel(self.file_path, dtype=str)

        if self.df.empty:
            raise ValueError(f"HIS data file is empty: {self.file_path}")

        # Detect column mappings
        self._column_map = self._detect_columns(self.df)

        # Validate required fields
        missing_fields = [f for f in self.REQUIRED_FIELDS if f not in self._column_map]
        if missing_fields:
            raise ValueError(
                f"Missing required fields in HIS data: {missing_fields}. "
                f"Available columns: {list(self.df.columns)}. "
                f"Please ensure file has headers for: patient_id, drug_name, admin_time"
            )

        # Convert to DrugRecord list
        records = []
        errors = []

        for idx, row in self.df.iterrows():
            try:
                # Parse patient_id
                patient_id = str(row[self._column_map["patient_id"]]).strip()
                if not patient_id or patient_id.lower() == "nan":
                    errors.append(f"Row {idx + 2}: Missing patient_id")
                    continue

                # Parse drug_name
                drug_name = str(row[self._column_map["drug_name"]]).strip()
                if not drug_name or drug_name.lower() == "nan":
                    errors.append(f"Row {idx + 2}: Missing drug_name")
                    continue

                # Parse admin_time
                admin_time_raw = row[self._column_map["admin_time"]]
                admin_time = self._parse_datetime(admin_time_raw)
                if admin_time is None:
                    errors.append(f"Row {idx + 2}: Invalid admin_time format: {admin_time_raw}")
                    continue

                # Parse optional fields
                dosage = None
                if "dosage" in self._column_map:
                    dosage = str(row[self._column_map["dosage"]]).strip()
                    if dosage.lower() == "nan":
                        dosage = None

                department = None
                if "department" in self._column_map:
                    department = str(row[self._column_map["department"]]).strip()
                    if department.lower() == "nan":
                        department = None

                route = None
                if "route" in self._column_map:
                    route = str(row[self._column_map["route"]]).strip()
                    if route.lower() == "nan":
                        route = None

                record = DrugRecord(
                    patient_id=patient_id,
                    drug_name=drug_name,
                    admin_time=admin_time,
                    dosage=dosage,
                    department=department,
                    route=route,
                )
                records.append(record)

            except Exception as e:
                errors.append(f"Row {idx + 2}: {str(e)}")

        if errors and not records:
            raise ValueError(f"Failed to parse any records: {'; '.join(errors[:5])}")

        if errors:
            print(f"Warning: {len(errors)} rows had parsing errors (showing first 5):")
            for err in errors[:5]:
                print(f"  - {err}")
            if len(errors) > 5:
                print(f"  ... and {len(errors) - 5} more errors")

        return records

    def get_stats(self) -> dict:
        """Get statistics about loaded records.

        Returns:
            Dictionary with statistics.
        """
        if self.df is None:
            return {"total_rows": 0, "loaded_records": 0}

        return {
            "total_rows": len(self.df),
            "loaded_records": len(self.df) if self.df is not None else 0,
            "columns": list(self.df.columns),
            "column_mapping": self._column_map,
        }


def main():
    """CLI entry point for HIS data loading."""
    parser = argparse.ArgumentParser(
        description="加载HIS给药记录数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--his-data",
        required=True,
        help="HIS给药记录文件路径 (CSV或Excel格式)",
    )
    parser.add_argument(
        "--output",
        help="输出JSON文件路径 (可选，默认输出到stdout)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细输出",
    )

    args = parser.parse_args()

    try:
        if args.verbose:
            print(f"Loading HIS data from: {args.his_data}")

        loader = HisDrugRecordLoader(args.his_data)
        records = loader.load()

        if args.verbose:
            stats = loader.get_stats()
            print(f"Loaded {len(records)} records from {stats['total_rows']} rows")
            print(f"Column mapping: {stats['column_mapping']}")

        # Output records
        import json
        records_data = [r.model_dump(mode="json") for r in records]

        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(records_data, f, ensure_ascii=False, indent=2)
            if args.verbose:
                print(f"Output written to: {args.output}")
        else:
            print(json.dumps(records_data, ensure_ascii=False, indent=2, default=str))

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
