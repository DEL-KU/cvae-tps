"""Match study cases and write a machine-readable reference comparison."""

import csv
from dataclasses import dataclass
import json
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class Metric:
    value: object
    unit: str = ""
    tolerance: float | None = None


def indexed(rows, key):
    indexed_rows = {}
    for row in rows:
        identifier = key(row)
        if identifier in indexed_rows:
            raise ValueError(f"Duplicate result for {identifier}")
        indexed_rows[identifier] = row
    return indexed_rows


def difference(computed, reference):
    if isinstance(reference, list) and isinstance(computed, list) and len(reference) == len(computed):
        return [difference(actual, expected) for actual, expected in zip(computed, reference)]
    if all(isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
           for value in (computed, reference)):
        return computed - reference
    raise ValueError("Incompatible numerical results")


def compare(label, output, reference, filename, measurements, *, reduced=False, failure=None, required=()):
    if output.resolve() == reference.resolve():
        raise ValueError("Use a separate computed result directory")
    rows = []

    def add(case, metric, status, expected=None, actual=None, delta=None, unit="", tolerance=None):
        rows.append(dict(example=label, case=case, metric=metric, reference=expected, computed=actual,
                         difference=delta, unit=unit, absolute_tolerance=tolerance, status=status))

    def load(directory, role):
        try:
            if not (directory / filename).is_file():
                raise FileNotFoundError(directory / filename)
            cases = measurements(directory)
            if not cases:
                raise ValueError("No comparable records")
            return cases
        except (OSError, KeyError, ValueError, TypeError, IndexError) as error:
            add("run", role, "incomplete", actual=str(error))
            return {}

    expected_cases = load(reference, "reference")
    actual_cases = load(output, "computed")
    for case in sorted(set(required) - (expected_cases.keys() & actual_cases.keys())):
        if case not in expected_cases and case not in actual_cases:
            add(case, "required case", "incomplete", expected="required in both directories")
    if reduced:
        add("run", "scope", "incomplete", expected="full", actual="reduced")
    if failure:
        add("run", "execution", "incomplete", expected="complete", actual=failure)
    for case in sorted(expected_cases.keys() | actual_cases.keys()):
        expected = expected_cases.get(case, {})
        actual = actual_cases.get(case, {})
        for name in sorted(expected.keys() | actual.keys()):
            ref, calc = expected.get(name), actual.get(name)
            spec = ref if ref is not None else calc
            old = ref.value if ref is not None else None
            new = calc.value if calc is not None else None
            delta = None
            if spec.unit == "s" and spec.tolerance is None:
                status = "information"
            elif ref is None or calc is None or spec.unit != calc.unit or spec.tolerance != calc.tolerance:
                status = "incomplete"
            elif spec.tolerance is None:
                status = "match" if type(old) is type(new) and old == new else "mismatch"
            else:
                try:
                    delta = difference(new, old)
                    values = delta if isinstance(delta, list) else [delta]
                    status = "match" if all(abs(value) <= spec.tolerance for value in values) else "mismatch"
                except (ValueError, TypeError):
                    status = "incomplete"
            add(case, name, status, old, new, delta, spec.unit, spec.tolerance)

    output.mkdir(parents=True, exist_ok=True)
    path = output / "comparison.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, bool, dict))
                             else value for key, value in row.items()})
    mismatches = sum(row["status"] == "mismatch" for row in rows)
    incomplete = sum(row["status"] == "incomplete" for row in rows)
    status = "incomplete" if incomplete else ("mismatch" if mismatches else "match")
    print(f"{label} | {status} | {mismatches} mismatches, {incomplete} incomplete rows")
    print(f"Comparison: {path}")
    return 2 if incomplete else int(bool(mismatches))
