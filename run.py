"""Run either dataset while preserving the module names in saved models."""
from pathlib import Path
import os
import runpy
import sys
import unittest

ROOT = Path(__file__).resolve().parent


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ('large', 'small'):
        print('Usage: python run.py {large|small} {verify|test|module MODULE [ARGS...]|file FILE [ARGS...]}')
        return 2
    dataset, action, *args = sys.argv[1:]
    home = ROOT / f'{dataset}_dataset'
    search = [ROOT / 'large_dataset', ROOT / 'small_dataset/scripts',
              ROOT / 'small_dataset/scripts/three_models', ROOT / 'small_dataset/scripts/ablation']
    sys.path[:0] = [str(p) for p in search]
    os.chdir(home)
    if dataset == 'small':
        from known_map_v2.runtime import configure
        configure()
    if action == 'test':
        suites = [unittest.TestLoader().discover(str(home / 'tests'))]
        if dataset == 'small':
            suites.append(unittest.TestLoader().discover(str(home / 'tests/benchmark')))
        return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(suites)).wasSuccessful() else 1
    if action == 'verify':
        module = 'scripts.train_m1_m2' if dataset == 'large' else 'known_map_v2'
        sys.argv = [module, 'verify', *args]
        runpy.run_module(module, run_name='__main__')
    elif action == 'module' and args:
        module, *rest = args
        sys.argv = [module, *rest]
        runpy.run_module(module, run_name='__main__')
    elif action == 'file' and args:
        filename, *rest = args
        path = (home / filename).resolve()
        if not path.is_relative_to(home):
            raise ValueError('The script must be inside the selected dataset.')
        sys.argv = [str(path), *rest]
        sys.path.insert(0, str(path.parent))
        runpy.run_path(str(path), run_name='__main__')
    else:
        raise ValueError('Unknown action; use verify, test, module, or file.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
