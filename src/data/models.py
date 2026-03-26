"""Data models for symptom-drug signal mining."""

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class EventType(str, Enum):
    """Event type in patient timeline."""
    DRUG_ADMIN = "drug_admin"
    SYMPTOM = "symptom"
    LAB_RESULT = "lab_result"
    DIAGNOSIS = "diagnosis"


class SymptomIntensity(str, Enum):
    """Symptom intensity level."""
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    UNKNOWN = "unknown"


class CausalStrength(str, Enum):
    """Causal relationship strength."""
    STRONG = "strong"
    WEAK = "weak"
    NONE = "none"


class SignalStrength(str, Enum):
    """Statistical signal strength."""
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    NONE = "none"


class DrugRecord(BaseModel):
    """HIS drug administration record."""
    patient_id: str = Field(..., description="Patient identifier")
    drug_name: str = Field(..., description="Drug name")
    admin_time: datetime = Field(..., description="Administration time")
    dosage: Optional[str] = Field(None, description="Dosage (e.g., '100mg')")
    department: Optional[str] = Field(None, description="Department name")
    route: Optional[str] = Field(None, description="Administration route (e.g., 'iv', 'oral')")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class SymptomMention(BaseModel):
    """Symptom entity extracted from EMR text."""
    patient_id: str = Field(..., description="Patient identifier")
    symptom_name: str = Field(..., description="Symptom name (e.g., '恶心', '腹痛')")
    mention_time: Optional[datetime] = Field(None, description="Time when symptom was mentioned")
    intensity: SymptomIntensity = Field(SymptomIntensity.UNKNOWN, description="Symptom intensity")
    description: Optional[str] = Field(None, description="Original text describing the symptom")
    source_section: Optional[str] = Field(None, description="EMR section (e.g., '现病史', '病程记录')")
    negated: bool = Field(False, description="Whether symptom was negated (e.g., '无恶心')")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class DrugSymptomPair(BaseModel):
    """Drug-symptom pair with temporal relationship."""
    patient_id: str
    drug_name: str
    symptom_name: str
    drug_admin_time: datetime
    symptom_mention_time: datetime
    time_delta_hours: float = Field(..., description="Time difference in hours (symptom - drug)")
    temporal_window: str = Field(..., description="Temporal window: 'short' (0-24h), 'delayed' (24-72h), 'long' (72h+)")


class CausalJudgment(BaseModel):
    """LLM causal judgment result."""
    patient_id: str
    drug_name: str
    symptom_name: str
    causal_strength: CausalStrength
    reason: str = Field(..., description="Reasoning for the judgment")
    temporal_window: str
    llm_model: Optional[str] = None

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class ADRSignal(BaseModel):
    """ADR (Adverse Drug Reaction) signal with statistical evidence."""
    drug_name: str = Field(..., description="Drug name")
    symptom_name: str = Field(..., description="Symptom name")
    department: Optional[str] = Field(None, description="Department")

    # PRR metrics
    prr: Optional[float] = Field(None, description="Proportional Reporting Ratio")
    prr_chi2: Optional[float] = Field(None, description="Chi-square value for PRR")

    # BCPNN metrics
    ic: Optional[float] = Field(None, description="Information Component")
    ic_e_value: Optional[float] = Field(None, description="E-value for IC")

    # Counts (2x2 table)
    a: int = Field(0, description="Drug + Symptom co-occurrence count")
    b: int = Field(0, description="Drug without Symptom count")
    c: int = Field(0, description="Other drugs + Symptom count")
    d: int = Field(0, description="Other drugs without Symptom count")

    # Signal classification
    signal_strength: SignalStrength = Field(SignalStrength.NONE, description="Overall signal strength")
    prr_signal: SignalStrength = Field(SignalStrength.NONE, description="PRR-based signal")
    bcppn_signal: SignalStrength = Field(SignalStrength.NONE, description="BCPNN-based signal")

    # Temporal window distribution
    short_window_count: int = Field(0, description="Count in 0-24h window")
    delayed_window_count: int = Field(0, description="Count in 24-72h window")
    long_window_count: int = Field(0, description="Count in 72h+ window")

    total_patients: int = Field(0, description="Total patients exposed to this drug-symptom pair")

    def is_strong_signal(self) -> bool:
        """Check if this is a strong signal by either PRR or BCPNN."""
        return (
            self.prr_signal == SignalStrength.STRONG or
            self.bcppn_signal == SignalStrength.STRONG
        )


class PatientTimelineEvent(BaseModel):
    """Single event in patient timeline."""
    patient_id: str
    event_time: datetime
    event_type: EventType
    content: str = Field(..., description="Event content description")
    source: Optional[str] = Field(None, description="Source record or file")


class PatientTimeline(BaseModel):
    """Unified timeline for a patient combining drug admin and symptom events."""
    patient_id: str
    events: list[PatientTimelineEvent] = Field(default_factory=list)
    drug_records: list[DrugRecord] = Field(default_factory=list)
    symptom_mentions: list[SymptomMention] = Field(default_factory=list)

    def add_drug_record(self, record: DrugRecord) -> None:
        """Add a drug record and corresponding timeline event."""
        self.drug_records.append(record)
        self.events.append(PatientTimelineEvent(
            patient_id=record.patient_id,
            event_time=record.admin_time,
            event_type=EventType.DRUG_ADMIN,
            content=f"给药: {record.drug_name} {record.dosage or ''}"
        ))

    def add_symptom(self, symptom: SymptomMention) -> None:
        """Add a symptom mention and corresponding timeline event if not negated."""
        self.symptom_mentions.append(symptom)
        if not symptom.negated:
            self.events.append(PatientTimelineEvent(
                patient_id=symptom.patient_id,
                event_time=symptom.mention_time or datetime.now(),
                event_type=EventType.SYMPTOM,
                content=f"症状: {symptom.symptom_name} ({symptom.intensity.value})",
                source=f"EMR-{symptom.source_section}"
            ))

    def sort_events(self) -> None:
        """Sort all events by time."""
        self.events.sort(key=lambda e: e.event_time)

    def get_events_by_time_range(
        self,
        start_time: datetime,
        end_time: datetime
    ) -> list[PatientTimelineEvent]:
        """Get events within a time range."""
        return [
            e for e in self.events
            if start_time <= e.event_time <= end_time
        ]


class DepartmentSignalSummary(BaseModel):
    """Summary of signals for a department."""
    department: str
    total_signals: int = 0
    strong_signals: int = 0
    moderate_signals: int = 0
    weak_signals: int = 0
    drugs_involved: int = 0
    symptoms_involved: int = 0
    top_signals: list[ADRSignal] = Field(default_factory=list)

    drug_distribution: dict[str, int] = Field(
        default_factory=dict,
        description="Drug -> signal count mapping"
    )
    symptom_distribution: dict[str, int] = Field(
        default_factory=dict,
        description="Symptom -> signal count mapping"
    )


class SignalReport(BaseModel):
    """Complete signal analysis report."""
    generated_at: datetime = Field(default_factory=datetime.now)
    total_patients: int = 0
    total_drug_records: int = 0
    total_symptom_mentions: int = 0
    total_signals: int = 0
    strong_signals: int = 0

    department_summaries: dict[str, DepartmentSignalSummary] = Field(default_factory=dict)
    all_signals: list[ADRSignal] = Field(default_factory=list)

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
