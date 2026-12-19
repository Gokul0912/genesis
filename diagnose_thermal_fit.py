"""Replay thermal confirmation histories with bounded continuous parameter fits."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment023 import MECHANISMS, SEED, SIGMA, simulate, random_world, model_library


SOURCE = 'experiment023-20261218-184124-919298'
LOW = np.array([18., .25, .3, 35., 2e-9])
HIGH = np.array([32., .75, 1.1, 95., 4e-9])


def refine(mechanism, starts, controls, readings):
    active = np.array([True, True, 'two_node' in mechanism,
                       'two_node' in mechanism, 'radiation' in mechanism])
    parameters = np.clip((np.asarray(starts) - LOW) / (HIGH - LOW), 0, 1)
    neighbors = np.vstack([np.zeros(5), np.eye(5)[active], -np.eye(5)[active]])
    for step in (.25, .125, .0625, .03125, .015625, .0078125):
        for _ in range(4):
            trial = np.clip(parameters[:, None, :] + step * neighbors, 0, 1)
            values = (LOW + trial * (HIGH - LOW)).reshape(-1, 5)
            if not active[2]:
                values[:, 2:4] = (0., 65.)
            if not active[4]:
                values[:, 4] = 0.
            models = [(mechanism, *row) for row in values]
            loss = np.mean((simulate(models, controls) - readings) ** 2, axis=(1, 2))
            winners = loss.reshape(len(parameters), -1).argmin(axis=1)
            if not winners.any():
                break
            parameters = trial[np.arange(len(parameters)), winners]
    winner = int(np.argmin(loss))
    return models[winner], float(loss[winner])


def main():
    rng = np.random.default_rng(SEED)
    actions = np.stack([rng.choice((0., 25., 60., 100.), size=(64, 8)),
                        rng.choice((0., 1.), size=(64, 8))], axis=-1)
    test = np.stack([rng.uniform(0, 100, size=(12, 8)), rng.uniform(0, 1, size=(12, 8))], axis=-1)
    for mechanism in MECHANISMS:
        for _ in range(12):
            random_world(rng, mechanism)
    truths = [random_world(rng, mechanism) for mechanism in MECHANISMS for _ in range(12)]
    root = Path(__file__).parent / 'results'
    with (root / SOURCE / 'heldout.csv').open(newline='') as handle:
        saved = [row for row in csv.DictReader(handle) if row['policy'] == 'confirmation']
    library = model_library()
    rows = []
    for index, truth in enumerate(truths):
        history = [row for row in saved if int(row['world']) == index]
        controls = actions[[int(row['action']) for row in history]]
        readings = np.array([json.loads(row['readings']) for row in history])
        fits = []
        grid_losses = []
        for mechanism in MECHANISMS:
            candidates = [model for model in library if model[0] == mechanism]
            loss = np.mean((simulate(candidates, controls) - readings) ** 2, axis=(1, 2))
            starts = [candidates[i][1:] for i in np.argsort(loss)[:3]]
            grid_losses.append(float(loss.min()))
            fits.append(refine(mechanism, starts, controls, readings))
        model, loss = min(fits, key=lambda item: item[1])
        predicted = simulate([model], test)[0]
        expected = simulate([truth], test)[0]
        rows.append(dict(world=index, truth=truth[0], previous=history[-1]['predicted'],
                         refined=model[0], grid_residual=float(np.sqrt(min(grid_losses))),
                         refined_residual=float(np.sqrt(loss)),
                         oracle_residual=float(np.sqrt(np.mean((simulate([truth], controls)[0] - readings) ** 2))),
                         previous_forecast_rmse=float(history[-1]['rmse_kelvin']),
                         refined_forecast_rmse=float(np.sqrt(np.mean((predicted - expected) ** 2)))))
    summary = dict(worlds=len(rows), new_measurements=0,
                   previous_correct=sum(r['previous'] == r['truth'] for r in rows),
                   refined_correct=sum(r['refined'] == r['truth'] for r in rows),
                   grid_above_twice_noise=sum(r['grid_residual'] > 2 * SIGMA for r in rows),
                   refined_above_twice_noise=sum(r['refined_residual'] > 2 * SIGMA for r in rows))
    for key in ('grid_residual', 'refined_residual', 'oracle_residual',
                'previous_forecast_rmse', 'refined_forecast_rmse'):
        summary[key] = float(np.mean([r[key] for r in rows]))
    folder = root / datetime.now().strftime('thermal-fit-diagnostic-%Y%m%d-%H%M%S-%f')
    folder.mkdir()
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    with (folder / 'paired.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
