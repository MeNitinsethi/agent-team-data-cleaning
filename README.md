# Agent Team Data Cleaning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/agent-team-data-cleaning/blob/main/notebook.ipynb)

Four small specialist agents clean messy records as a team: a **Profiler**
looks first, a **Cleaner** fixes, a **Validator** checks independently, and
a **Reporter** scores quality before vs after. Pure Python standard library
+ NumPy. No paid APIs, no network, no API key.

## The layman story

Imagine a hospital team receiving a new patient file. One person does not do
everything. First, someone reads the file and notes what is missing. Then a
specialist fixes what can be fixed. Then a different person double-checks
the work with fresh eyes. Finally, someone writes a short report: "the file
was 78% trustworthy when it arrived; now it is 99%, and here is the one
problem a human still needs to look at."

Data cleaning works the same way. Real CSV exports arrive with duplicate
rows, empty cells, numbers stored as text (`"55,000"`), shouty emails
(`ASHA@Example.com`), and the occasional impossible value (age 150). One
giant script that silently "fixes" all of that is hard to trust. A small
team with clear roles is easy to trust, because each step can be inspected:

| Agent | Job | Example from the demo |
|---|---|---|
| Profiler | Describe the mess before touching anything | 10 rows, 1 duplicate, 3 missing cells |
| Cleaner | Dedupe, coerce types, fill gaps, flag outliers | removed 1 duplicate; filled missing age with the median (36) |
| Validator | Independent rules check on the cleaned data | still flags `not-an-email` and age 150 |
| Reporter | One honest quality score, before vs after | **77.8 → 98.7 / 100** |

Two design choices worth noticing:

- **Outliers are flagged, never deleted.** An income of 950,000 next to
  incomes around 60,000 might be a typo - or a real executive. The cleaner
  adds `is_outlier = True` and lets a human decide.
- **Missing numbers are filled with the median, not the mean**, because one
  huge outlier would drag the mean and poison every filled value.

## Why this matters

Multi-agent teamwork - specialist roles passing work to each other with a
visible trace - is how modern AI systems are being built. This project
teaches that pattern on a problem everyone understands (messy data), with
deterministic rules you can read line by line. The same structure works
when each agent later becomes an LLM with tools.

## Where else this is usable

- Cleaning CRM, sales, HR or student records before analysis
- Preparing survey and form responses for a dashboard
- Pre-processing data before training any ML model
- Data-quality checks in an ETL / data pipeline
- Merging exports from two systems that format values differently
- Teaching data quality: completeness, validity, uniqueness

## How to explain this project (interview / portfolio)

> "I built a four-agent data-cleaning team. The profiler measures missing
> values, duplicates and numeric summaries first. The cleaner deduplicates,
> coerces text numbers like '55,000' into real numbers, fills missing
> values with the median or mode, and flags income outliers using the IQR
> rule instead of deleting them. A separate validator then checks business
> rules - valid email, age between 0 and 120 - so problems the cleaner
> cannot honestly fix are reported, not hidden. The reporter computes a
> weighted quality score from completeness, validity and uniqueness, which
> improved from 77.8 to 98.7 on the demo data. Every agent leaves a trace
> message, so the whole run is auditable."

Good follow-ups to mention: why median over mean, why flag instead of
delete, and why the validator is separate from the cleaner (the person who
fixes the work should not be the only person who checks it).

## Quickstart

```bash
pip install -r requirements.txt
python demo.py
python -m pytest tests -q     # or: python -m unittest discover tests
```

Or open `notebook.ipynb` - it contains the full standalone code, a live
demo on messy sample records, and saved outputs.

## Example output

```text
[profiler] 10 rows, 1 duplicate(s), 3 missing cell(s)
[cleaner] removed 1 duplicate row(s); coerced 8 'age' value(s) to numbers;
          filled 1 missing 'age' value(s) with 36; filled 1 missing 'city'
          value(s) with 'Delhi'; flagged 1 income outlier(s) above 82,500
          (kept, not deleted)
[validator] 2 issue(s) remaining
[reporter] quality 77.8 -> 98.7 / 100
```

## Project structure

```text
agent-team-data-cleaning/
├── notebook.ipynb              # full standalone code + live demo + outputs
├── demo.py                     # run the demo from the terminal
├── requirements.txt            # numpy only
├── src/
│   ├── __init__.py
│   └── agent_team_cleaning.py  # Profiler, Cleaner, Validator, Reporter, team
└── tests/
    └── test_agent_team_cleaning.py  # 10 tests
```

## Honest limits

- Records are in-memory dicts (what `csv.DictReader` produces); there is no
  database or file writing in this beginner version.
- Filling missing values is a modelling choice, not truth: a filled age is
  an estimate and is reported as an action, never hidden.
- The validator reports bad emails and impossible ages but does not invent
  corrections for them - that needs a human or a source system.
- Rules are tuned for the demo columns (name, email, age, city, income,
  score); new columns need new rules.

## Roadmap ideas

- Read and write real CSV files with the `csv` module.
- Per-column cleaning rules from a small config dict.
- Fuzzy duplicate detection (same person, slightly different spelling).
- Let an LLM agent propose new validation rules from the profile.

## License

MIT. Original code written for learning; use it freely.
