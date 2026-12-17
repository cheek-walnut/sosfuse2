"""Check that pytest shards cover the installed package's collected items."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from ci_shard import MODULE_SKIPPED, TimingRecorder, assign, group_key, group_weights, load_weights


def self_test():
    records = [
        {"file": f"test_{name}.py", "name": "test_one", "nodeid": f"test_{name}.py::test_one"}
        for name in "abcd"
    ]
    weights = {"files": dict(zip((record["file"] for record in records), (8, 7, 6, 5))), "tests": {}}
    assignments, loads = assign(records, 2, "file", weights)
    assert loads == [13.0, 13.0], loads
    shuffled = records[:]
    rng = random.Random(42)
    for _ in range(30):
        rng.shuffle(shuffled)
        assert assign(shuffled, 2, "file", weights) == (assignments, loads)

    added = {"file": "test_new.py", "name": "test_new", "nodeid": "test_new.py::test_new"}
    extended = records + [added, records[0]]
    assert group_weights(extended, "file", weights)["test_new.py"] == 6.5
    new_assignments, _ = assign(extended, 3, "file", weights)
    assert sum(new_assignments[group_key(added, "file")] == i for i in range(3)) == 1
    selected = [[r["nodeid"] for r in extended if new_assignments[group_key(r, "file")] == i] for i in range(3)]
    assert sum((Counter(shard) for shard in selected), Counter()) == Counter(r["nodeid"] for r in extended)
    assert all(not (set(a) & set(b)) for i, a in enumerate(selected) for b in selected[i + 1:])

    test_weights = {"files": {}, "tests": {"test_a.py::test_one": 3, "test_b.py::test_one": 1}}
    assert group_weights(records, "test", test_weights)["test_c.py::test_one"] == 2
    assert assign(records, 2, "test", test_weights) == assign(list(reversed(records)), 2, "test", test_weights)
    zero_weights = {"files": {r["file"]: 0 for r in records}, "tests": {}}
    zero_assignments, _ = assign(records, 4, "file", zero_weights)
    assert set(zero_assignments.values()) == set(range(4))
    timing_self_test()
    # Caller PYTHONPATH must not leak into installed-package collection.
    seen_env = []
    real_run = subprocess.run
    old_pp = os.environ.get("PYTHONPATH")
    try:
        os.environ["PYTHONPATH"] = "/uninstalled/checkout/src"
        def fake_run(cmd, *, cwd, env, **kw):
            seen_env.append(env["PYTHONPATH"])
            Path(cmd[cmd.index("--ci-shard-report") + 1]).write_text('{"items":[],"group_weights":{}}', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        subprocess.run = fake_run
        with tempfile.TemporaryDirectory(prefix="ci-shard-env-") as scratch:
            collect(sys.executable, Path(scratch), Path(scratch) / "report.json", None)
    finally:
        subprocess.run = real_run
        if old_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_pp
    assert seen_env == [str(Path(__file__).resolve().parent)], seen_env
    print("self-test passed: LPT, new and unknown files, coverage, order, test grouping, zero weights, timings, env")


def timing_self_test():
    """The recorder's TSV is what make_weights.py reads: phases are summed, a subtest report and a passed collection
    report are left out, a module skipped as a whole is listed with zero time, and the weights load as shard weights."""
    from types import SimpleNamespace

    from make_weights import convert, files_only

    def report(nodeid, duration, **extra):
        return SimpleNamespace(nodeid=nodeid, duration=duration, **extra)

    with tempfile.TemporaryDirectory(prefix="ci-shard-timings-") as scratch:
        tsv = Path(scratch) / "timings.tsv"
        recorder = TimingRecorder(tsv)
        for when, duration in (("setup", 0.25), ("call", 1.0), ("teardown", 0.5)):
            recorder.pytest_runtest_logreport(report("tests/test_a.py::test_one", duration, when=when))
        recorder.pytest_runtest_logreport(report("tests/test_a.py::test_one", 0.75, when="call", context=object()))
        recorder.pytest_runtest_logreport(report("tests/test_a.py::TestCase::test_two[x\ty]", 0.625, when="call"))
        recorder.pytest_runtest_logreport(report("tests/test_b.py::test_one", 0.04, when="setup"))
        recorder.pytest_collectreport(report("tests/test_c.py", 0.0, skipped=True))
        recorder.pytest_collectreport(report("tests/test_c.py", 0.0, skipped=True))
        recorder.pytest_collectreport(report("tests/test_d.py", 0.0, skipped=False))
        recorder.pytest_collectreport(report("tests", 0.0, skipped=True))
        recorder.pytest_sessionfinish(None)
        assert tsv.read_text(encoding="utf-8").splitlines()[0] == "nodeid\twall_s\tcpu_s"
        weights = convert(tsv)
        assert weights["files"] == {"test_a.py": 2.375, "test_b.py": 0.04, "test_c.py": 0.0}, weights["files"]
        assert weights["tests"] == {
            "test_a.py::test_one": 1.75,
            "test_a.py::test_two[x\ty]": 0.625,
            "test_b.py::test_one": 0.04,
            f"test_c.py::{MODULE_SKIPPED}": 0.0,
        }, weights["tests"]
        short = files_only(weights)
        assert short == {"files": {"test_a.py": 2.4, "test_b.py": 0.0, "test_c.py": 0.0}, "tests": {}}, short
        stored = Path(scratch) / "weights.json"
        stored.write_text(json.dumps(short), encoding="utf-8")
        assert load_weights(stored) == short
        # Pathless class::method node IDs with --source-file.
        from make_weights import test_key

        assert test_key("ExampleTests::test_one", "test_example.py") == (
            "test_example.py",
            "test_example.py::test_one",
        )
        try:
            test_key("ExampleTests::test_one")
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for pathless class node without source_file")


def counts_arg(value):
    try:
        counts = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("counts must be comma-separated positive integers") from exc
    if not counts or any(count < 1 for count in counts) or len(set(counts)) != len(counts):
        raise argparse.ArgumentTypeError("counts must be distinct positive integers")
    return counts


def collect(python, root, report, weights, shard=None):
    env = os.environ.copy()
    env.pop("SOSFUSE2_SKY_SOS_ROOT", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    plugin_dir = str(Path(__file__).resolve().parent)
    env["PYTHONPATH"] = plugin_dir
    command = [
        python, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-p", "ci_shard",
        "--pyargs", "sosfuse2", "--ci-shard-report", str(report),
    ]
    if weights is not None:
        command += ["--ci-shard-weights", str(weights)]
    if shard is not None:
        command += ["--ci-shard", shard]
    result = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True, check=False)
    if not report.is_file():
        raise RuntimeError(f"collection failed (rc {result.returncode}):\n{(result.stdout + result.stderr)[-4000:]}")
    data = json.loads(report.read_text(encoding="utf-8"))
    if result.returncode != 0 and not (result.returncode == 5 and not data["items"] and shard is not None):
        raise RuntimeError(f"collection failed (rc {result.returncode}):\n{(result.stdout + result.stderr)[-4000:]}")
    return data


def check(python, counts, weights):
    failed = False
    with tempfile.TemporaryDirectory(prefix="ci-shard-check-") as scratch:
        root = Path(scratch)
        baseline = collect(python, root, root / "baseline.json", weights)
        expected = Counter(item["nodeid"] for item in baseline["items"])
        if not expected:
            raise RuntimeError("baseline collection is empty")
        groups = baseline["group_weights"]
        total_weight = sum(groups.values())
        max_file = max(groups.values(), default=0.0)
        print(f"baseline: {sum(expected.values())} tests, {len(groups)} files, weight={total_weight:.3f}")
        for count in counts:
            ideal = total_weight / count
            ratio = f"{max_file / ideal:.3f}" if ideal else "n/a"
            print(f"\nshards={count}: max_file={max_file:.3f}, ideal={ideal:.3f}, max/ideal={ratio}")
            print("shard  files  tests  weight")
            found = Counter()
            seen = set()
            overlap = set()
            empty = []
            for index in range(count):
                data = collect(python, root, root / f"shard-{count}-{index}.json", weights, f"{index}/{count}")
                summary = data["shard"]
                ids = Counter(item["nodeid"] for item in data["items"])
                overlap.update(seen.intersection(ids))
                seen.update(ids)
                found.update(ids)
                if not ids:
                    empty.append(index)
                if data["group_weights"] != groups:
                    raise RuntimeError(f"collection or weights changed in shard {index}/{count}")
                print(f'{index:5d}  {summary["files"]:5d}  {summary["tests"]:5d}  {summary["weight"]:7.3f}')
            missing = expected - found
            extra = found - expected
            ok = not (missing or extra or overlap or empty)
            failed |= not ok
            print(
                f"coverage={'OK' if ok else 'FAIL'} missing={sum(missing.values())} "
                f"extra={sum(extra.values())} overlap={len(overlap)} empty={empty}"
            )
            if missing or extra or overlap:
                print(f"missing IDs: {list(missing.items())[:10]}")
                print(f"extra IDs: {list(extra.items())[:10]}")
                print(f"overlapping IDs: {sorted(overlap)[:10]}")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--python", help="Python executable with the installed package and pytest")
    parser.add_argument("--counts", type=counts_arg)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.python or not args.counts:
        parser.error("--python and --counts are required unless --self-test is used")
    weights = args.weights.resolve() if args.weights is not None else None
    try:
        load_weights(weights)
        python = os.path.abspath(args.python) if os.path.dirname(args.python) else args.python
        return check(python, args.counts, weights)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"shard check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
