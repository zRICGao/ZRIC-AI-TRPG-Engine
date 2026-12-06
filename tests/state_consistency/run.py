"""Run the 160 cases and keep machine-readable results and source fingerprints."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_operations import SCENARIOS, VARIANTS, StateConsistencyTests
from evaluation_support import ROOT, fingerprints


class Result(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []

    def startTest(self, test):
        self.started = time.perf_counter()
        super().startTest(test)

    def record(self, test, status, error=None):
        self.records.append(dict(id=test.id(), status=status,
            seconds=round(time.perf_counter()-self.started, 3), error=error))

    def addSuccess(self, test):
        super().addSuccess(test); self.record(test, 'passed')

    def addFailure(self, test, err):
        super().addFailure(test, err); self.record(test, 'failed', self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err); self.record(test, 'error', self._exc_info_to_string(err, test))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results'/'latest.json')
    args = parser.parse_args()
    before = fingerprints()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(StateConsistencyTests)
    result = unittest.TextTestRunner(verbosity=2, resultclass=Result).run(suite)
    after = fingerprints()
    report = dict(timestamp=datetime.now(timezone.utc).isoformat(), source=str(ROOT),
        source_sha256=before, source_unchanged=before == after, mode='offline_real_handlers',
        expected_cases=len(SCENARIOS)*len(VARIANTS), tests_run=result.testsRun,
        passed=result.wasSuccessful(), scenarios=SCENARIOS, cases=result.records,
        errors=[str(test) for test, _ in result.errors])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    sys.exit(0 if result.wasSuccessful() and before == after and result.testsRun == 160 else 1)
