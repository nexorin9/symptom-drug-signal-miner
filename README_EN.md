# Symptom-Drug Signal Mining System

Automatically extract temporal correlations between symptom changes and medication from electronic medical records, construct department-level adverse drug reaction signal knowledge graphs, and generate suspicious signal reports for pharmacy department verification.

## Project Overview

**Symptom-Drug Signal Mining System** (Symptom-Drug Signal Miner) is a data analysis tool for hospital pharmacy departments, information departments, and clinical researchers. By analyzing HIS medication records and electronic medical record text, the system automatically mines drug-symptom correlation signals, helping pharmacists quickly identify potential adverse drug reactions.

### Core Features

- **Symptom Entity Extraction**: Automatically extract symptom descriptions from medical record text (supports LLM intelligent extraction + rule-based keyword fallback)
- **Temporal Causal Analysis**: Determine drug-symptom correlation strength based on the temporal relationship between medication time and symptom onset
- **Statistical Signal Detection**: Uses PRR (Proportional Reporting Ratio) and BCPNN (Bayesian Confidence Propagation Neural Network) dual-algorithm cross-validation
- **Knowledge Graph Construction**: Build drug-symptom knowledge graphs by department, supporting visual export
- **Signal Report Generation**: Automatically generate department-level signal rankings and detailed suspicious signal reports

### Applicable Scenarios

- Daily adverse drug reaction monitoring by pharmacy department
- Drug safety self-inspection by clinical departments
- Drug-related indicator analysis by hospital quality control departments
- Drug signal mining for clinical research

## Tech Stack

- **Python**: Data processing, NLP causal extraction, statistical signal detection, knowledge graph construction
- **Node.js/TypeScript**: CLI interface wrapper
- **LLM API**: OpenAI GPT / Anthropic Claude (supports .env configuration)

## Quick Start

### Environment Requirements

- Python 3.9+
- Node.js 16+ (optional, for CLI wrapper)

### Install Dependencies

```bash
# Python dependencies
pip install -r requirements.txt

# Node.js CLI wrapper dependencies (optional)
npm install
```

### Install CLI Tool (Optional)

After installing Node.js dependencies, you can globally link the `sdsm` command:

```bash
npm link
```

After installation, you can use the `sdsm` command instead of `python -m src.cli.main`:

```bash
# Full pipeline analysis
sdsm all --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json --output-graph

# Extract symptoms only
sdsm extract --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json --no-llm

# Signal detection
sdsm detect --judgments output/judgments.json --method prr
```

### Configure API Key

```bash
cp .env.example .env
# Edit .env and enter your API Key
```

### Usage Examples

#### Full Pipeline Analysis

```bash
python -m src.cli.main all --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json
```

#### Extract Symptoms and Causal Relationships Only

```bash
python -m src.cli.main extract --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json
```

#### Statistical Signal Detection Only

```bash
python -m src.cli.main detect --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json
```

#### Generate Report

```bash
python -m src.cli.main report --output-report signal_report.md
```

#### Export Knowledge Graph

```bash
python -m src.cli.main all --output-graph knowledge_graph.png
```

## Input Data Format

### HIS Medication Records (CSV)

| Patient ID | Drug Name | Medication Time | Dosage | Department |
|------------|-----------|------------------|--------|------------|
| P001 | Aspirin | 2024-01-15 08:00 | 100mg | Cardiology |

### Electronic Medical Records (JSON)

```json
{
  "patient_id": "P001",
  "admission_time": "2024-01-14",
  "discharge_time": "2024-01-20",
  "chief_complaint": "Chest tightness and chest pain for 3 days",
  "present_illness": "Patient started experiencing chest tightness 3 days ago, accompanied by chest pain...",
  "progress_notes": ["After admission, Aspirin 100mg QD was given...", "Patient reported nausea..."],
  "lab_results": [...]
}
```

## Sample Data Description

The `data/` directory contains simulated data for demonstrating the full pipeline:

| File | Description | Record Count |
|------|-------------|--------------|
| `sample_his_drugs.csv` | Simulated HIS medication records | 50 records, 10 patients, 5 drugs |
| `sample_emr_records.json` | Simulated electronic medical record text | Complete records for 10 patients |
| `sample_lis_results.csv` | Simulated LIS lab results | 40 lab records |

### Departments and Drugs Covered by Sample Data

- **Cardiology**: Aspirin, Clopidogrel, Isosorbide Mononitrate, Atorvastatin
- **Gastroenterology**: Omeprazole, Metoclopramide, Famotidine, Hydrotalcite
- **Respiratory Medicine**: Amoxicillin, Ambroxol, Ibuprofen
- **Endocrinology**: Metformin, Gliclazide
- **Urology**: Cefixime, Levofloxacin, Tamsulosin
- **Psychiatry**: Olanzapine
- **Oncology**: Cisplatin, 5-Fluorouracil, Tropisetron
- **Infectious Disease**: Penicillin, Dexamethasone
- **Dermatology**: Chlorphenamine, Calamine Lotion, Loratadine

### Running with Sample Data

```bash
# Full pipeline analysis
python -m src.cli.main all --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json

# Specify LIS data
python -m src.cli.main extract --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json --lis-data data/sample_lis_results.csv
```

## Output Description

### Signal Report (Markdown)

- Department signal rankings
- Top 10 strong signals list
- Detailed analysis for each signal (background, possible mechanism, verification suggestions)

### Knowledge Graph (PNG)

- Nodes: Drugs (circles), Symptoms (squares)
- Edges: Correlation strength (edge width/color)
- Color-coded by department

## Project Structure

```
symptom-drug-signal-miner/
├── README.md
├── .gitignore
├── requirements.txt
├── package.json          # Optional: Node.js CLI wrapper
├── buymeacoffee.png      # Donation image
├── data/
│   ├── sample_his_drugs.csv
│   ├── sample_emr_records.json
│   └── sample_lis_results.csv
└── src/
    ├── data/             # Data loading module
    │   ├── his_loader.py
    │   ├── emr_loader.py
    │   └── timeline_builder.py
    ├── nlp/              # NLP processing module
    │   ├── symptom_extractor.py
    │   ├── symptom_keywords.py
    │   └── causal_extractor.py
    ├── stats/            # Statistical signal detection
    │   └── signal_detector.py
    ├── graph/            # Knowledge graph
    │   ├── knowledge_graph.py
    │   └── visualizer.py
    ├── report/           # Report generation
    │   ├── department_summary.py
    │   └── signal_narrative.py
    └── cli/              # Command line entry
        └── main.py
```

## Algorithm Description

### PRR (Proportional Reporting Ratio)

$$PRR = \frac{a/c}{b/d}$$

- a: Co-occurrence count of target drug and symptom
- b: Count of target drug without symptom
- c: Co-occurrence count of other drugs and symptom
- d: Count of other drugs without symptom

Signal classification: PRR ≥ 4 and χ² ≥ 4 indicates strong signal

### BCPNN (Bayesian Confidence Propagation Neural Network)

$$IC = log_2 \frac{P(drug, symptom)}{P(drug)P(symptom)}$$

- IC > 0 and E > 2 indicates strong signal

## Notes

- This tool is for auxiliary reference only; final judgment must be verified by professional pharmacists
- Statistical signals ≠ confirmed causality; they only suggest areas requiring further attention
- LLM extraction results are affected by model capability; it is recommended to combine with rule engine results for comprehensive judgment
- Please ensure data is de-identified before analysis

## License

MIT License
