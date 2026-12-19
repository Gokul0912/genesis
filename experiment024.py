"""Prospective calibration and testing of continuously fitted thermal models."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from diagnose_thermal_fit import refine
from experiment023 import (
    BUDGET, CALIBRATION_WORLDS, MECHANISMS, READINGS, SIGMA, TEST_WORLDS,
    ThermalDiscovery, calibrate, gaussian_information, model_library,
    random_world, sequential_decisions, simulate,
)


SEED = 20270106
POLICIES = ('grid', 'continuous')


def run(worlds, rng, actions, test_actions, library, grid, test_grid, threshold=None,
        policies=POLICIES, minimum_runs=1, initial_actions=(), run_budget=BUDGET, second_selector=None):
    rows = []
    mechanism_indices = [np.flatnonzero([model[0] == name for model in library]) for name in MECHANISMS]
    for index, truth in enumerate(worlds):
        actual = simulate([truth], actions)[0]
        expected = simulate([truth], test_actions)[0]
        noise = rng.normal(0, SIGMA, size=(len(actions), BUDGET, READINGS))
        for policy in policies:
            engine = ThermalDiscovery(library, actions, grid, 'confirmation')
            counts = np.zeros(len(actions), dtype=int)
            history, observations = [], []
            fitted = None
            for step in range(1, run_budget + 1):
                # Share the first two broad experiments. Then discriminate
                # mechanisms using the currently fitted trajectory for each.
                action = (engine.suggest_experiment() if fitted is None or step <= 2 else
                          int(np.argmax(gaussian_information(weights, simulate(fitted, actions)))))
                if step <= len(initial_actions):
                    action = initial_actions[step - 1]
                elif step == 2 and second_selector is not None:
                    action = second_selector(fitted, weights, actions, actions[history[0]])
                reading = actual[action] + noise[action, counts[action]]
                counts[action] += 1
                history.append(action)
                observations.append(reading)
                engine.observe(action, reading)
                if policy == 'continuous':
                    readings = np.array(observations)
                    scores = np.mean((grid[:, history] - readings) ** 2, axis=(1, 2))
                    fits = []
                    for group, indices in enumerate(mechanism_indices):
                        best = indices[np.argsort(scores[indices])[:3]]
                        starts = [library[i][1:] for i in best]
                        if fitted is not None:
                            starts.append(fitted[group][1:])
                        fits.append(refine(MECHANISMS[group], starts, actions[history], readings))
                    fitted, losses = zip(*fits)
                    logs = -.5 * np.array(losses) * readings.size / SIGMA ** 2
                    weights = np.exp(logs - logs.max())
                    weights /= weights.sum()
                    forecast = np.einsum('h,hat->at', weights, simulate(fitted, test_actions))
                else:
                    weights = engine.posterior @ engine.membership
                    forecast = np.einsum('h,hat->at', engine.posterior, test_grid)
                best = int(np.argmax(weights))
                confidence = float(weights[best])
                confirmed = threshold is not None and step >= minimum_runs and confidence >= threshold[policy]
                status = 'confirmed' if confirmed else 'inconclusive' if step == run_budget else 'needs_experiment'
                rows.append(dict(world=index, policy=policy, step=step, truth=truth[0],
                                 predicted=MECHANISMS[best], confidence=confidence,
                                 correct=MECHANISMS[best] == truth[0], status=status,
                                 rmse_kelvin=float(np.sqrt(np.mean((forecast - expected) ** 2))),
                                 action=action, readings=json.dumps(reading.tolist())))
                if confirmed:
                    break
    return rows


def main():
    rng = np.random.default_rng(SEED)
    actions = np.stack([rng.choice((0., 25., 60., 100.), size=(64, 8)),
                        rng.choice((0., 1.), size=(64, 8))], axis=-1)
    test_actions = np.stack([rng.uniform(0, 100, size=(12, 8)),
                             rng.uniform(0, 1, size=(12, 8))], axis=-1)
    library = model_library()
    grid, test_grid = simulate(library, actions), simulate(library, test_actions)
    calibration = [random_world(rng, name) for name in MECHANISMS
                   for _ in range(CALIBRATION_WORLDS // len(MECHANISMS))]
    heldout = [random_world(rng, name) for name in MECHANISMS
               for _ in range(TEST_WORLDS // len(MECHANISMS))]
    setup = (actions, test_actions, library, grid, test_grid)
    calibration_rows = run(calibration, rng, *setup)
    thresholds = {policy: calibrate(calibration_rows, policy) for policy in POLICIES}
    test_rows = run(heldout, rng, *setup, threshold=thresholds)
    summary = dict(seed=SEED, calibration_worlds=len(calibration), heldout_worlds=len(heldout),
                   run_budget=BUDGET, reading_budget=BUDGET * READINGS, policies={})
    for policy in POLICIES:
        threshold = thresholds[policy]
        calibration_decisions = [row for row in sequential_decisions(
            calibration_rows, threshold, policy, len(calibration)) if row is not None]
        final = [row for row in test_rows if row['policy'] == policy and row['status'] != 'needs_experiment']
        confirmed = [row for row in final if row['status'] == 'confirmed']
        assert len(final) == len(heldout)
        summary['policies'][policy] = dict(
            threshold=threshold if threshold <= 1 else None,
            calibration_confirmed=len(calibration_decisions),
            calibration_correct=sum(row['correct'] for row in calibration_decisions),
            confirmed_correct=sum(row['correct'] for row in confirmed),
            confirmed_wrong=sum(not row['correct'] for row in confirmed),
            abstained=len(final) - len(confirmed),
            mean_runs=float(np.mean([row['step'] for row in final])),
            mean_terminal_forecast_rmse_kelvin=float(np.mean([row['rmse_kelvin'] for row in final])),
        )
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment024-%Y%m%d-%H%M%S-%f')
    folder.mkdir()
    for filename, rows in (('calibration.csv', calibration_rows), ('heldout.csv', test_rows)):
        with (folder / filename).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
