"""Quantify the information contained in the two failed sparse histories."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from diagnose_shortlist import parse_model
from experiment010 import sensor
from experiment015 import fit_parameters
from experiment021 import scheduled_model


REPLAY = 'sparse-replay-20261218-183632-022425'


def main():
    root = Path(__file__).parent / 'results'
    with (root / REPLAY / 'paired.csv').open(newline='') as handle:
        failures = [r for r in csv.DictReader(handle) if r['runs'] == '12' and r['correct'] == 'False']
    bins = np.linspace(-6, 6, 121)
    rows = []
    for row in failures:
        truth, rival = parse_model(row['truth']), parse_model(row['recovered'])
        controls = np.array(json.loads(row['interventions']))
        timings = np.array(json.loads(row['timings'])) - 1
        observed = np.array(json.loads(row['observations']))
        model = scheduled_model(timings)
        true_values = np.clip(model(*truth, controls), -6, 6)
        # Allow the competing structure to match the ideal noiseless responses.
        # This is an evaluator-only diagnostic, not an inference procedure.
        fitted, residual = min((fit_parameters(*rival[:2], start, controls, true_values, simulate_model=model)
                                for start in (rival[2:], truth[2:])), key=lambda item: item[1])
        p = sensor(true_values, bins).reshape(-1, len(bins))
        q = sensor(model(*fitted, controls), bins).reshape(-1, len(bins))
        ratio = np.log(p) - np.log(q)
        expected = float(np.sum(p * ratio))
        reversed_expected = float(-np.sum(q * ratio))
        observed_bins = np.argmin(np.abs(observed.ravel()[:, None] - bins), axis=1)
        actual = float(ratio[np.arange(len(observed_bins)), observed_bins].sum())
        rows.append(dict(world=int(row['world']), readings=len(observed_bins),
                         truth=repr(truth), closest_rival=repr(fitted),
                         noiseless_rms_gap=float(np.sqrt(residual / len(observed_bins))),
                         expected_kl_true_to_rival=expected, expected_kl_rival_to_true=reversed_expected,
                         observed_log_likelihood_ratio=actual))
    folder = root / datetime.now().strftime('sparse-information-diagnostic-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    summary = dict(source=REPLAY, new_measurements=0, failures=rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
