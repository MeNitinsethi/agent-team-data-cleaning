"""Agent Team Data Cleaning - beginner, original, stdlib + NumPy only.

Idea in one line: four small specialist "agents" pass messy records to each
other - Profiler (look), Cleaner (fix), Validator (check), Reporter (score) -
the same teamwork pattern real multi-agent systems use, with no paid API.

Records are plain dicts, exactly what csv.DictReader gives you: every value
starts life as a string, some are missing, some are wrong.
"""

from __future__ import annotations

import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

MISSING_MARKERS = {"", "na", "n/a", "null", "none", "-", "?"}
NUMERIC_COLUMNS = ("age", "income", "score")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def is_missing(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in MISSING_MARKERS)


def to_number(value) -> float | None:
    """Coerce ' 42 ', '1,200', '$950' to a float; return None if impossible."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if is_missing(value):
        return None
    cleaned = str(value).strip().replace(",", "").replace("$", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


# --------------------------------------------------------------------------
# Agent 1: Profiler - describe the mess before touching anything
# --------------------------------------------------------------------------

@dataclass
class Profile:
    row_count: int
    columns: list[str]
    missing_per_column: dict[str, int]
    duplicate_rows: int
    numeric_summary: dict[str, dict[str, float]] = field(default_factory=dict)


class ProfilerAgent:
    name = "profiler"

    def profile(self, records: list[dict]) -> Profile:
        columns = sorted({key for row in records for key in row})
        missing = {col: sum(is_missing(row.get(col)) for row in records) for col in columns}
        seen, duplicates = set(), 0
        for row in records:
            key = tuple(sorted((k, str(v).strip().lower()) for k, v in row.items()))
            duplicates += key in seen
            seen.add(key)
        summary: dict[str, dict[str, float]] = {}
        for col in NUMERIC_COLUMNS:
            values = [n for row in records if (n := to_number(row.get(col))) is not None]
            if values:
                arr = np.array(values, dtype=float)
                summary[col] = {"count": float(arr.size), "mean": float(arr.mean()),
                                "median": float(np.median(arr)), "min": float(arr.min()),
                                "max": float(arr.max())}
        return Profile(len(records), columns, missing, duplicates, summary)


# --------------------------------------------------------------------------
# Agent 2: Cleaner - dedupe, coerce types, fill gaps, flag outliers
# --------------------------------------------------------------------------

class CleanerAgent:
    name = "cleaner"

    def clean(self, records: list[dict]) -> tuple[list[dict], list[str]]:
        actions: list[str] = []
        rows = deepcopy(records)

        # 1) Dedupe exact rows (case/space-insensitive), keep first copy.
        seen, unique = set(), []
        for row in rows:
            key = tuple(sorted((k, str(v).strip().lower()) for k, v in row.items()))
            if key not in seen:
                seen.add(key)
                unique.append(row)
        if len(unique) < len(rows):
            actions.append(f"removed {len(rows) - len(unique)} duplicate row(s)")
        rows = unique

        # 2) Normalise text: trim spaces, title-case names, lower-case emails.
        for row in rows:
            for key, value in list(row.items()):
                if isinstance(value, str):
                    row[key] = value.strip()
            if isinstance(row.get("name"), str) and not is_missing(row["name"]):
                row["name"] = row["name"].title()
            if isinstance(row.get("email"), str) and not is_missing(row["email"]):
                row["email"] = row["email"].lower()
            if isinstance(row.get("city"), str) and not is_missing(row["city"]):
                row["city"] = row["city"].title()

        # 3) Type coercion for numeric columns ('42' -> 42, '1,200' -> 1200).
        for col in NUMERIC_COLUMNS:
            converted = 0
            for row in rows:
                if col in row and not is_missing(row[col]):
                    number = to_number(row[col])
                    if number is not None:
                        row[col] = int(number) if float(number).is_integer() else number
                        converted += 1
                    else:
                        row[col] = None  # unparseable becomes missing, filled next
            if converted:
                actions.append(f"coerced {converted} '{col}' value(s) to numbers")

        # 4) Fill missing: median for numbers (robust to outliers),
        #    most-common value for text, 'Unknown' if a column is all missing.
        for col in sorted({k for row in rows for k in row}):
            missing_rows = [r for r in rows if is_missing(r.get(col))]
            if not missing_rows:
                continue
            if col in NUMERIC_COLUMNS:
                present = [float(r[col]) for r in rows if not is_missing(r.get(col))]
                fill = float(np.median(present)) if present else 0.0
                fill = int(fill) if float(fill).is_integer() else fill
            else:
                present = [r[col] for r in rows if not is_missing(r.get(col))]
                fill = Counter(present).most_common(1)[0][0] if present else "Unknown"
            for row in missing_rows:
                row[col] = fill
            actions.append(f"filled {len(missing_rows)} missing '{col}' value(s) with {fill!r}")

        # 5) Outlier flag (IQR rule on income). Flag, never silently delete:
        #    a human decides whether a very high income is an error or real.
        incomes = np.array([float(r["income"]) for r in rows
                            if isinstance(r.get("income"), (int, float))], dtype=float)
        if incomes.size >= 4:
            q1, q3 = np.percentile(incomes, [25, 75])
            upper = q3 + 1.5 * (q3 - q1)
            flagged = 0
            for row in rows:
                row["is_outlier"] = bool(isinstance(row.get("income"), (int, float))
                                         and float(row["income"]) > upper)
                flagged += row["is_outlier"]
            if flagged:
                actions.append(f"flagged {flagged} income outlier(s) above {upper:,.0f} (kept, not deleted)")
        else:
            for row in rows:
                row["is_outlier"] = False
        return rows, actions


# --------------------------------------------------------------------------
# Agent 3: Validator - independent rules check on the cleaned data
# --------------------------------------------------------------------------

class ValidatorAgent:
    name = "validator"

    def validate(self, records: list[dict]) -> list[str]:
        issues: list[str] = []
        for i, row in enumerate(records):
            label = row.get("name") or f"row {i}"
            if "email" in row and not EMAIL_RE.match(str(row["email"])):
                issues.append(f"{label}: invalid email {row['email']!r}")
            age = to_number(row.get("age"))
            if age is not None and not (0 <= age <= 120):
                issues.append(f"{label}: age {age:g} outside 0-120")
            income = to_number(row.get("income"))
            if income is not None and income < 0:
                issues.append(f"{label}: negative income {income:g}")
            score = to_number(row.get("score"))
            if score is not None and not (0 <= score <= 100):
                issues.append(f"{label}: score {score:g} outside 0-100")
            for key, value in row.items():
                if is_missing(value):
                    issues.append(f"{label}: '{key}' is still missing")
        return issues


# --------------------------------------------------------------------------
# Agent 4: Reporter - one honest quality score, before vs after
# --------------------------------------------------------------------------

def quality_score(records: list[dict]) -> float:
    """0-100 score: completeness 40 + validity 40 + uniqueness 20."""
    if not records:
        return 0.0
    columns = [c for c in sorted({k for row in records for k in row}) if c != "is_outlier"]
    cells = [(row.get(col)) for row in records for col in columns]
    completeness = np.mean([not is_missing(c) for c in cells]) if cells else 0.0

    checks = []
    for row in records:
        if "email" in row and not is_missing(row["email"]):
            checks.append(bool(EMAIL_RE.match(str(row["email"]))))
        for col, low, high in (("age", 0, 120), ("score", 0, 100)):
            number = to_number(row.get(col))
            if number is not None:
                checks.append(low <= number <= high)
        income = to_number(row.get("income"))
        if income is not None:
            checks.append(income >= 0)
        for col in NUMERIC_COLUMNS:  # a number stored as text is not yet valid
            if col in row and not is_missing(row[col]):
                checks.append(isinstance(row[col], (int, float)))
    validity = float(np.mean(checks)) if checks else 1.0

    keys = [tuple(sorted((k, str(v).strip().lower()) for k, v in row.items()
                          if k != "is_outlier")) for row in records]
    uniqueness = len(set(keys)) / len(keys)
    return round(float(40 * completeness + 40 * validity + 20 * uniqueness), 1)


class ReporterAgent:
    name = "reporter"

    def report(self, before: list[dict], after: list[dict],
               profile: Profile, actions: list[str], issues: list[str]) -> dict:
        return {
            "rows_before": len(before),
            "rows_after": len(after),
            "duplicates_removed": profile.duplicate_rows,
            "missing_before": sum(profile.missing_per_column.values()),
            "quality_before": quality_score(before),
            "quality_after": quality_score(after),
            "cleaning_actions": actions,
            "remaining_issues": issues,
        }


# --------------------------------------------------------------------------
# The team: a tiny orchestrator passing work agent to agent, with a trace
# --------------------------------------------------------------------------

@dataclass
class TeamResult:
    cleaned: list[dict]
    profile: Profile
    report: dict
    trace: list[dict] = field(default_factory=list)


class CleaningTeam:
    def __init__(self) -> None:
        self.profiler = ProfilerAgent()
        self.cleaner = CleanerAgent()
        self.validator = ValidatorAgent()
        self.reporter = ReporterAgent()

    def run(self, records: list[dict]) -> TeamResult:
        trace: list[dict] = []

        profile = self.profiler.profile(records)
        trace.append({"agent": "profiler",
                      "message": f"{profile.row_count} rows, {profile.duplicate_rows} duplicate(s), "
                                 f"{sum(profile.missing_per_column.values())} missing cell(s)"})

        cleaned, actions = self.cleaner.clean(records)
        trace.append({"agent": "cleaner",
                      "message": "; ".join(actions) if actions else "nothing to fix"})

        issues = self.validator.validate(cleaned)
        trace.append({"agent": "validator",
                      "message": f"{len(issues)} issue(s) remaining" if issues else "all checks passed"})

        report = self.reporter.report(records, cleaned, profile, actions, issues)
        trace.append({"agent": "reporter",
                      "message": f"quality {report['quality_before']} -> {report['quality_after']} / 100"})
        return TeamResult(cleaned=cleaned, profile=profile, report=report, trace=trace)


def messy_sample() -> list[dict]:
    """Deterministic messy records, like a real CSV export."""
    return [
        {"name": "  asha sharma ", "email": "ASHA@Example.com", "age": "29", "city": "delhi", "income": "55,000", "score": "88"},
        {"name": "Ravi Kumar", "email": "ravi@example.com", "age": "34", "city": "Pune", "income": "72000", "score": "76"},
        {"name": "Ravi Kumar", "email": "ravi@example.com", "age": "34", "city": "Pune", "income": "72000", "score": "76"},
        {"name": "Meena Iyer", "email": "meena@example.com", "age": "", "city": "Chennai", "income": "61000", "score": "91"},
        {"name": "Omar Farouk", "email": "omar@example.com", "age": "41", "city": "", "income": "NA", "score": "64"},
        {"name": "Sara Khan", "email": "sara@example.com", "age": "26", "city": "Delhi", "income": "48000", "score": "82"},
        {"name": "John Mathew", "email": "john@example.com", "age": "38", "city": "Kochi", "income": "66000", "score": "70"},
        {"name": "Priya Nair", "email": "priya@example.com", "age": "31", "city": "Pune", "income": "59000", "score": "95"},
        {"name": "Big Earner", "email": "big@example.com", "age": "45", "city": "Mumbai", "income": "950000", "score": "99"},
        {"name": "Bad Email", "email": "not-an-email", "age": "150", "city": "Delhi", "income": "40000", "score": "55"},
    ]


def demo() -> TeamResult:
    records = messy_sample()
    result = CleaningTeam().run(records)
    print("Agent team trace:")
    for entry in result.trace:
        print(f"  [{entry['agent']}] {entry['message']}")
    print("\nCleaned records:")
    for row in result.cleaned:
        print(" ", row)
    print("\nReport:", result.report)
    return result
