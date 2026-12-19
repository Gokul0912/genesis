"""Select the second thermal probe from the first visible trace."""

import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from diagnose_thermal_fit import HIGH, LOW
from experiment023 import BUDGET, MECHANISMS, READINGS, SIGMA, model_library, random_world, simulate
from experiment024 import run
from experiment025 import counts
from experiment026 import select_probe_pair


SEED = 20270117


def select_second(fitted, weights, actions, first):
    """Favor differences between models that survive local parameter uncertainty."""
    centers = simulate(fitted, actions)
    variances = []
    for model in fitted:
        name, *parameters = model
        active = [True, True, 'two_node' in name, 'two_node' in name, 'radiation' in name]
        offsets = np.eye(5)[active] * (HIGH - LOW) * .001
        variants = [(name, *(parameters + direction * offset))
                    for direction in (1, -1) for offset in offsets]
        predicts = simulate(variants, np.concatenate([first[None], actions]))
        plus, minus = np.split(predicts, 2)
        jac = (plus - minus).transpose(1, 2, 0) / .002
        covariance = np.linalg.inv(jac[0].T @ jac[0] / SIGMA ** 2 + 12 * np.eye(len(offsets)))
        variances.append(jac[1:] @ covariance @ jac[1:].transpose(0, 2, 1))
    weights = .8 * weights + .2 / len(weights)
    utility = np.zeros(len(actions))
    for a, b in itertools.combinations(range(len(fitted)), 2):
        gap = (centers[a] - centers[b])[..., None]
        covariance = variances[a] + variances[b] + SIGMA ** 2 * np.eye(READINGS)
        separation = (gap.transpose(0, 2, 1) @ np.linalg.solve(covariance, gap)).ravel()
        utility += weights[a] * weights[b] * np.log1p(separation)
    return int(np.argmax(utility))


def main():
    rng = np.random.default_rng(SEED)
    menu = np.stack([rng.choice((0., 25., 60., 100.), size=(64, 8)),
                     rng.choice((0., 1.), size=(64, 8))], axis=-1)
    test = np.stack([rng.uniform(0, 100, size=(12, 8)), rng.uniform(0, 1, size=(12, 8))], axis=-1)
    original = np.zeros((2, 8, 2))
    original[:, :6, 0] = np.array([25., 100.])[:, None]
    probes, _ = select_probe_pair(original)
    treatment = menu.copy()
    treatment[-2:] = probes
    library = model_library()
    test_grid = simulate(library, test)
    treatment_grid = simulate(library, treatment)
    calibration = [random_world(rng, name) for name in MECHANISMS for _ in range(16)]
    heldout = [random_world(rng, name) for name in MECHANISMS for _ in range(24)]
    rows = []
    summary = dict(seed=SEED, worlds=len(heldout), readings_per_run=READINGS,
                   initial_probe=probes[0].tolist(), arms={})
    for name, selector, opening in (('fixed_pair', None, (62, 63)),
                                    ('adaptive_pair', select_second, (62,))):
        def collect(worlds, noise_seed):
            return run(worlds, np.random.default_rng(noise_seed), treatment, test, library,
                       treatment_grid, test_grid, policies=('continuous',), initial_actions=opening,
                       run_budget=2, second_selector=selector)

        scored = [row for row in collect(calibration, SEED + 1) if row['step'] == 2]
        eligible = []
        for cutoff in (.5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .98, .99):
            accepted = [row for row in scored if row['confidence'] >= cutoff]
            correct = sum(row['correct'] for row in accepted)
            if len(accepted) >= 32 and correct / len(accepted) >= .9:
                eligible.append((correct, cutoff, len(accepted)))
        correct, cutoff, confirmed = max(eligible, default=(0, 1.01, 0))
        final = [dict(row, confirmed=row['confidence'] >= cutoff)
                 for row in collect(heldout, SEED + 2) if row['step'] == 2]
        summary['arms'][name] = dict(**counts(final), cutoff=cutoff if eligible else None,
                                    calibration_correct=correct, calibration_confirmed=confirmed,
                                    forced_correct=sum(row['correct'] for row in final),
                                    distinct_second_tests=len({row['action'] for row in final}),
                                    total_runs=2 * len(final), total_readings=2 * READINGS * len(final))
        rows.extend(dict(arm=name, **row) for row in final)
        print(f'{name} complete', flush=True)
    baseline = run(heldout, np.random.default_rng(SEED + 2), menu, test, library,
                   simulate(library, menu), test_grid, threshold={'continuous': .9},
                   policies=('continuous',), minimum_runs=4, run_budget=BUDGET)
    final = [dict(row, confirmed=row['status'] == 'confirmed') for row in baseline
             if row['status'] != 'needs_experiment']
    assert len(final) == len(heldout)
    runs = sum(row['step'] for row in final)
    summary['arms']['baseline'] = dict(**counts(final), total_runs=runs, total_readings=READINGS * runs)
    rows.extend(dict(arm='baseline', **row) for row in final)
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment031-%Y%m%d-%H%M%S-%f')
    folder.mkdir()
    with (folder / 'decisions.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
