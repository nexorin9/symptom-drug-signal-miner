"""Patient timeline builder - merges HIS drug records and EMR symptom mentions."""

import argparse
import sys
from datetime import datetime, timedelta
from typing import Optional

from .models import (
    DrugRecord,
    DrugSymptomPair,
    PatientTimeline,
    PatientTimelineEvent,
    SymptomMention,
)


class PatientTimelineBuilder:
    """Builds unified patient timelines from drug records and symptom mentions."""

    def __init__(self):
        self.timelines: dict[str, PatientTimeline] = {}

    def add_drug_records(self, records: list[DrugRecord]) -> int:
        """Add drug records to timelines.

        Returns:
            Number of drug records added.
        """
        count = 0
        for record in records:
            patient_id = record.patient_id
            if patient_id not in self.timelines:
                self.timelines[patient_id] = PatientTimeline(patient_id=patient_id)
            self.timelines[patient_id].add_drug_record(record)
            count += 1
        return count

    def add_symptom_mentions(self, mentions: list[SymptomMention]) -> int:
        """Add symptom mentions to timelines.

        Returns:
            Number of symptom mentions added (excluding negated ones).
        """
        count = 0
        for mention in mentions:
            patient_id = mention.patient_id
            if patient_id not in self.timelines:
                self.timelines[patient_id] = PatientTimeline(patient_id=patient_id)
            self.timelines[patient_id].add_symptom(mention)
            if not mention.negated:
                count += 1
        return count

    def merge_records(
        self,
        drug_records: list[DrugRecord],
        symptom_mentions: list[SymptomMention]
    ) -> dict[str, PatientTimeline]:
        """Merge drug records and symptom mentions into patient timelines.

        Args:
            drug_records: List of drug administration records from HIS.
            symptom_mentions: List of symptom mentions extracted from EMR.

        Returns:
            Dictionary mapping patient_id to PatientTimeline.
        """
        self.timelines.clear()

        self.add_drug_records(drug_records)
        self.add_symptom_mentions(symptom_mentions)

        for timeline in self.timelines.values():
            timeline.sort_events()

        self._filter_abnormal_times()

        return self.timelines

    def _filter_abnormal_times(self) -> None:
        """Filter out events with abnormal timestamps (future dates or far past)."""
        now = datetime.now()
        far_past = now - timedelta(days=365 * 10)  # 10 years ago

        for timeline in self.timelines.values():
            filtered_events = []
            for event in timeline.events:
                if far_past <= event.event_time <= now:
                    filtered_events.append(event)
            timeline.events = filtered_events

    def get_timeline(self, patient_id: str) -> Optional[PatientTimeline]:
        """Get timeline for a specific patient.

        Args:
            patient_id: Patient identifier.

        Returns:
            PatientTimeline if exists, None otherwise.
        """
        return self.timelines.get(patient_id)

    def get_all_patient_ids(self) -> list[str]:
        """Get all patient IDs in the builder.

        Returns:
            List of patient IDs.
        """
        return list(self.timelines.keys())

    def get_drug_symptom_pairs(
        self,
        patient_id: str,
        short_window_hours: float = 24.0,
        delayed_window_hours: float = 72.0
    ) -> list[DrugSymptomPair]:
        """Generate drug-symptom pairs for a patient based on temporal proximity.

        Args:
            patient_id: Patient identifier.
            short_window_hours: Upper bound for short temporal window (default 24h).
            delayed_window_hours: Upper bound for delayed temporal window (default 72h).

        Returns:
            List of DrugSymptomPair objects.
        """
        timeline = self.timelines.get(patient_id)
        if not timeline:
            return []

        pairs: list[DrugSymptomPair] = []
        seen: set[tuple[str, str, str]] = set()  # (drug, symptom, window) to avoid duplicates

        drug_events = [e for e in timeline.events if e.event_type.name == "DRUG_ADMIN"]
        symptom_events = [e for e in timeline.events if e.event_type.name == "SYMPTOM"]

        for drug_event in drug_events:
            drug_time = drug_event.event_time
            drug_name = drug_event.content.replace("给药: ", "").split()[0]

            for symptom_event in symptom_events:
                symptom_time = symptom_event.event_time
                symptom_name = symptom_event.content.replace("症状: ", "").split()[0]

                time_delta = symptom_time - drug_time
                if time_delta.total_seconds() < 0:
                    continue

                time_delta_hours = time_delta.total_seconds() / 3600

                if time_delta_hours <= short_window_hours:
                    window = "short"
                elif time_delta_hours <= delayed_window_hours:
                    window = "delayed"
                else:
                    window = "long"

                key = (drug_name, symptom_name, window)
                if key not in seen:
                    seen.add(key)
                    pairs.append(DrugSymptomPair(
                        patient_id=patient_id,
                        drug_name=drug_name,
                        symptom_name=symptom_name,
                        drug_admin_time=drug_time,
                        symptom_mention_time=symptom_time,
                        time_delta_hours=time_delta_hours,
                        temporal_window=window
                    ))

        return pairs

    def get_stats(self) -> dict:
        """Get statistics about the built timelines.

        Returns:
            Dictionary with statistics.
        """
        total_patients = len(self.timelines)
        total_events = sum(len(t.events) for t in self.timelines.values())
        total_drug_events = sum(
            sum(1 for e in t.events if e.event_type.name == "DRUG_ADMIN")
            for t in self.timelines.values()
        )
        total_symptom_events = sum(
            sum(1 for e in t.events if e.event_type.name == "SYMPTOM")
            for t in self.timelines.values()
        )

        return {
            "total_patients": total_patients,
            "total_events": total_events,
            "total_drug_events": total_drug_events,
            "total_symptom_events": total_symptom_events,
        }


def load_and_build(
    drug_records: list[DrugRecord],
    symptom_mentions: list[SymptomMention]
) -> dict[str, PatientTimeline]:
    """Convenience function to build timelines from records.

    Args:
        drug_records: List of drug records from HIS.
        symptom_mentions: List of symptom mentions from EMR.

    Returns:
        Dictionary of patient timelines.
    """
    builder = PatientTimelineBuilder()
    return builder.merge_records(drug_records, symptom_mentions)


def main():
    """CLI entry point for timeline builder."""
    parser = argparse.ArgumentParser(
        description="Patient timeline builder - merge HIS drug records and EMR symptoms"
    )
    parser.add_argument(
        "--drugs-json",
        type=str,
        help="Path to JSON file containing drug records"
    )
    parser.add_argument(
        "--symptoms-json",
        type=str,
        help="Path to JSON file containing symptom mentions"
    )
    parser.add_argument(
        "--patient-id",
        type=str,
        help="Filter to specific patient ID"
    )

    args = parser.parse_args()

    if not args.drugs_json and not args.symptoms_json:
        parser.print_help()
        print("\nError: Must provide at least one of --drugs-json or --symptoms-json")
        sys.exit(1)

    drug_records: list[DrugRecord] = []
    symptom_mentions: list[SymptomMention] = []

    if args.drugs_json:
        import json
        with open(args.drugs_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            for item in data:
                item["admin_time"] = datetime.fromisoformat(item["admin_time"])
                drug_records.append(DrugRecord(**item))

    if args.symptoms_json:
        import json
        with open(args.symptoms_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            for item in data:
                if item.get("mention_time"):
                    item["mention_time"] = datetime.fromisoformat(item["mention_time"])
                symptom_mentions.append(SymptomMention(**item))

    builder = PatientTimelineBuilder()
    timelines = builder.merge_records(drug_records, symptom_mentions)

    if args.patient_id:
        if args.patient_id in timelines:
            timeline = timelines[args.patient_id]
            print(f"\n=== Timeline for patient {args.patient_id} ===")
            print(f"Total events: {len(timeline.events)}")
            for event in timeline.events:
                print(f"  [{event.event_time.isoformat()}] {event.event_type.value}: {event.content}")
        else:
            print(f"Patient {args.patient_id} not found")
    else:
        stats = builder.get_stats()
        print("\n=== Timeline Builder Statistics ===")
        print(f"Total patients: {stats['total_patients']}")
        print(f"Total events: {stats['total_events']}")
        print(f"  Drug events: {stats['total_drug_events']}")
        print(f"  Symptom events: {stats['total_symptom_events']}")


if __name__ == "__main__":
    main()
