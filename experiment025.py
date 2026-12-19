"""Audit thermal errors and validate a minimum-evidence confirmation rule."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment023 import (
    BUDGET, CALIBRATION_WORLDS, MECHANISMS, READINGS, TEST_WORLDS,
    model_library, random_world, simulate,
)
from experiment024 import SEED as PREVIOUS_SEED, run


SEED = 20270107
SOURCE = 'experiment024-20261218-194942-523724'
RULES = {'original': 1, 'minimum_four_runs': 4}


def trajectories(seed):
    rng = np.random.default_rng(seed)
    actions = np.stack([rng.choice((0., 25., 60., 100.), size=(64, 8)),
                        rng.choice((0., 1.), size=(64, 8))], axis=-1)
    test_actions = np.stack([rng.uniform(0, 100, size=(12, 8)),
                             rng.uniform(0, 1, size=(12, 8))], axis=-1)
    library = model_library()
    calibration, heldout = ([random_world(rng, name) for name in MECHANISMS
                             for _ in range(size // len(MECHANISMS))]
                            for size in (CALIBRATION_WORLDS, TEST_WORLDS))
    setup = (actions, test_actions, library, simulate(library, actions), simulate(library, test_actions))
    calibrated = run(calibration, rng, *setup, policies=('continuous',))
    tested = run(heldout, rng, *setup, policies=('continuous',))
    return calibrated, tested


def decide(rows, minimum, threshold):
    decisions = []
    for world in sorted({row['world'] for row in rows}):
        history = [row for row in rows if row['world'] == world]
        decision = next((row for row in history if row['step'] >= minimum
                         and row['confidence'] >= threshold), None)
        decisions.append(dict(decision or history[-1], confirmed=decision is not None))
    return decisions


def counts(decisions):
    return dict(correct=sum(row['confirmed'] and row['correct'] for row in decisions),
                wrong=sum(row['confirmed'] and not row['correct'] for row in decisions),
                abstained=sum(not row['confirmed'] for row in decisions),
                mean_runs=float(np.mean([row['step'] for row in decisions])))


def main():
    root = Path(__file__).parent / 'results'
    with (root / SOURCE / 'heldout.csv').open(newline='') as file:
        failures = [row for row in csv.DictReader(file) if row['policy'] == 'continuous' and
                    (row['status'] == 'inconclusive' or
                     (row['status'] == 'confirmed' and row['correct'] == 'False'))]
    _, replay = trajectories(PREVIOUS_SEED)
    audit = []
    for row in failures:
        history = [r for r in replay if r['world'] == int(row['world'])]
        original = history[int(row['step']) - 1]
        if original['predicted'] != row['predicted'] or not np.isclose(original['confidence'], float(row['confidence'])):
            raise RuntimeError('Experiment 024 replay did not reproduce the saved decision')
        final = history[-1]
        audit.append(dict(world=row['world'], truth=row['truth'], original_status=row['status'],
                          original_step=row['step'], original_prediction=row['predicted'],
                          original_score=float(row['confidence']), final_prediction=final['predicted'],
                          final_score=final['confidence'], final_correct=final['correct']))
    print('Original failure replay verified', flush=True)
    calibration, heldout = trajectories(SEED)
    summary = dict(seed=SEED, run_budget=BUDGET, reading_budget=BUDGET * READINGS,
                   previous_failure_audit=audit, policies={})
    decisions = []
    for rule, minimum in RULES.items():
        threshold = 1.01
        for candidate in (.9, .95, .98, .99, .995, .999):
            result = counts(decide(calibration, minimum, candidate))
            confirmed = result['correct'] + result['wrong']
            if confirmed >= 24 and result['correct'] / confirmed >= .9:
                threshold = candidate
                break
        evaluated = decide(heldout, minimum, threshold)
        summary['policies'][rule] = dict(minimum_runs=minimum, threshold=threshold if threshold <= 1 else None,
                                       calibration=counts(decide(calibration, minimum, threshold)),
                                       heldout=counts(evaluated))
        decisions.extend(dict(rule=rule, **row) for row in evaluated)
    folder = root / datetime.now().strftime('experiment025-%Y%m%d-%H%M%S-%f')
    folder.mkdir()
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    with (folder / 'decisions.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
