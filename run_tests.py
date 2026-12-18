"""Run unittest cases and standalone test functions from the package root.

Tests that read stored outputs (results/, archived/) or the downloaded field data are skipped
when those files are absent; run run_all.py (and the data download it describes) to produce them.
"""
import unittest, inspect, sys, pathlib, importlib

pathlib.Path('results').mkdir(exist_ok=True)
sys.path[:0] = ['.', 'tests']


class Result(unittest.TextTestResult):
    def addError(self, test, err):
        if issubclass(err[0], FileNotFoundError):
            self.addSkip(test, f"needs stored outputs or field data: {err[1]}")
        else:
            super().addError(test, err)


tests = unittest.TestSuite()
for file in sorted(pathlib.Path('tests').glob('test*.py')):
    try:
        mod = importlib.import_module(file.stem)
    except FileNotFoundError as e:
        print(f"skipped {file.name}: needs stored outputs or field data ({e})")
        continue
    tests.addTests(unittest.defaultTestLoader.loadTestsFromModule(mod))
    for n, m in inspect.getmembers(mod, inspect.isfunction):
        if n.startswith('test_'):
            tests.addTest(unittest.FunctionTestCase(m))
res = unittest.TextTestRunner(verbosity=2, resultclass=Result).run(tests)
sys.exit(not res.wasSuccessful())
