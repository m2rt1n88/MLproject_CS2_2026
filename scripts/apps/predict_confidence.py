"""Batch prediction from clean_v2 prematch features, with explicit abstention."""
import argparse
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.core.confidence import decisions
from scripts.training.model_registry import LABELS, load_model, probabilities, model_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Prematch feature CSV; labels are not required')
    parser.add_argument('--model', choices=['all', 'all-variants', *LABELS], default='logistic_regression_enhanced')
    parser.add_argument('--confidence-threshold', type=float, default=.60)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    decisions([], args.confidence_threshold)  # Fail before loading weights for invalid thresholds.
    rows = pd.read_csv(args.input)
    outputs = []
    for name in model_names(args.model):
        result = decisions(probabilities(load_model(name), rows), args.confidence_threshold)
        if 'match_id' in rows:
            result.insert(0, 'match_id', rows.match_id.to_numpy())
        result['model'] = name
        outputs.append(result)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(outputs, ignore_index=True).to_csv(path, index=False)
    print(f'Written {path}')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
