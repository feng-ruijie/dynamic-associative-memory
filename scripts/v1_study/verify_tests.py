"""Run the normal repository suite and retain test outcomes without model traffic."""
from pathlib import Path
from time import perf_counter
import json
import sys
import unittest

from .common import RUN, ROOT, now, sha, files


def main():
    start = perf_counter()
    target = RUN / "interface"
    target.mkdir(exist_ok=True, parents=True)
    suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"))
    with (target/"tests.log").open("w", encoding="utf-8") as stream:
        result = unittest.TextTestRunner(verbosity=2,stream=stream).run(suite)
    info = dict(done=now(), seconds=perf_counter()-start, total=result.testsRun,
             passed=result.testsRun-len(result.errors)-len(result.failures)-len(result.skipped)
                    -len(result.expectedFailures)-len(result.unexpectedSuccesses),
             failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
             expected_failure=len(result.expectedFailures),unexpected_success=len(result.unexpectedSuccesses),
             python=sys.version,source=files([Path(__file__), *list((ROOT/"tests").glob("test_v1*.py"))]),
             log=sha(target/"tests.log"))
    (target/"tests.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(result.testsRun,info["passed"],info["errors"],info["failures"],info["seconds"])
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__=="__main__":
    main()
