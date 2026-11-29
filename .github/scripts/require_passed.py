"""Fail unless every named test ran and passed in a pytest JUnit report.

    python .github/scripts/require_passed.py <junit.xml> <test name> [<test name> ...]

pytest exits 0 when a test is skipped or xfailed, so a green run alone does not prove a test ran.
A test counts as passed only if it is in the report with no <skipped>, <failure> or <error> element.
"""

import sys
from xml.etree import ElementTree


def outcome(case: ElementTree.Element) -> str:
    for kind in ("skipped", "failure", "error"):
        if case.find(kind) is not None:
            return kind
    return "passed"


def main(report: str, names: list[str]) -> int:
    cases = {case.get("name"): case for case in ElementTree.parse(report).iter("testcase")}
    problems = []
    for name in names:
        if name not in cases:
            problems.append(f"{name}: not in the report")
        elif (result := outcome(cases[name])) != "passed":
            problems.append(f"{name}: {result}")
        else:
            print(f"{name}: passed")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems or not names else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
