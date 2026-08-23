# Canonical Medical QA Data Contract

Schema version: `1.0.0`

The contract separates source-specific ingestion from downstream ML use. Every processed Parquet file has the same explicit Arrow schema, including empty split files.

## Fields

| Field | Arrow type | Nullable | Meaning |
|---|---|---:|---|
| `dataset` | string | no | Registered source: `pubmedqa`, `medqa`, or `healthsearchqa` |
| `split` | string | no | Canonical split: `train`, `validation`, or `test` |
| `id` | string | no | Stable identifier in `dataset:split:source-id` form |
| `question` | string | no | Whitespace-normalized medical question |
| `context` | string | yes | Biomedical context when supplied by the source |
| `choices` | list of strings | no | Ordered answer choices; empty for unlabelled questions |
| `label` | string | yes | Answer text or option label; null for unlabelled questions |
| `schema_version` | string | no | Contract version used to create the record |
| `supervision_type` | string | no | `supervised` or `unlabelled` |
| `metadata_json` | string | no | Source-specific fields encoded as JSON |

`metadata_json` is a string rather than an inferred nested Arrow struct. This keeps one stable Parquet schema even though PubMedQA and MedQA carry different metadata.

## Source mappings

### PubMedQA

- `data.Question` → `question`
- joined `data.Context` paragraphs → `context`
- ordered `data.Options` values → `choices`
- `data.Correct Answer` → `label`
- option labels, correct option, long answer, and source ID → metadata
- supervision type → `supervised`

### MedQA

- `question` → `question`
- ordered option values → `choices`
- `answer_idx` → `label`
- answer text, exam metadata, option labels, and source ID → metadata
- supervision type → `supervised`

### HealthSearchQA

- `question` → `question`
- `context` → null
- `choices` → empty list
- `label` → null
- source ID → metadata
- supervision type → `unlabelled`

## Validation and deduplication

A version is published only when:

- canonical IDs are unique;
- dataset and split values are registered;
- every record has a question;
- supervised records have at least two choices;
- a supervised label resolves to either a choice or its option label;
- unlabelled records do not contain a label.

Questions are compared after Unicode, case, and whitespace normalization. When the same question appears more than once, the platform retains labelled data before unlabelled data and protects test/validation records before train records. Removed duplicates are reported as warnings. This prevents the training set from taking precedence over held-out evaluation data.

Repeated answer text within a source question is also reported as a warning rather than silently rewritten. The option labels remain distinct, and changing source answer semantics would be more harmful than retaining the traceable source record.

Label distributions are included for inspection but are not converted into a synthetic quality score. Different medical QA sources legitimately have different answer distributions.

## Version contract

A dataset version records:

- dataset, schema, and pipeline versions;
- source and output paths;
- rows and bytes for each artifact;
- rows by source and split;
- label distributions;
- normalization failures, validation errors, and duplicate removals;
- creation time and layer lineage.

Published version directories are immutable by default. A blocking failure leaves only the quality report and does not expose partial processed data.
