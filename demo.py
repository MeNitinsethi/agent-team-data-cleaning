"""Run the Agent Team Data Cleaning demo:  python demo.py"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from agent_team_cleaning import CleaningTeam, messy_sample


def main() -> None:
    result = CleaningTeam().run(messy_sample())
    for entry in result.trace:
        print(f"[{entry['agent']}] {entry['message']}")
    print()
    for row in result.cleaned:
        print(row)
    print()
    print("Report:", result.report)


if __name__ == "__main__":
    main()
