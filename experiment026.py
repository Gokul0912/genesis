"""Paired test of low/high thermal excitation on fresh simulated systems."""

import argparse
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment023 import BUDGET, MECHANISMS, READINGS, SIGMA, TEST_WORLDS, model_library, random_world, simulate
from experiment024 import run
from experiment025 import counts


SEED = 20270108


def select_probe_pair(original):
    """Optimize a lower-tail separation score against alternate parameter fits."""
    profiles = [*original]
    for level, duration, fan in itertools.product((60., 100.), (2, 4, 6, 8), ('off', 'on', 'cooldown', 'pulse')):
        action = np.zeros((8, 2))
        action[:duration, 0] = level
        action[:, 1] = {'off': np.zeros(8), 'on': np.ones(8),
                        'cooldown': np.arange(8) >= duration,
                        'pulse': np.arange(8) % 2 == 1}[fan]
        profiles.append(action)
    profiles = np.unique(profiles, axis=0)
    rng = np.random.default_rng(20270114)
    cases = [random_world(rng, name) for name in MECHANISMS for _ in range(24)]
    rivals = [random_world(rng, name) for name in MECHANISMS for _ in range(256)]
    expected, alternative = simulate(cases, profiles), simulate(rivals, profiles)
    wrong = np.not_equal.outer([model[0] for model in cases], [model[0] for model in rivals])
    distances = np.sum((expected[:, None] - alternative[None, :]) ** 2, axis=-1) / SIGMA ** 2
    distances[~wrong] = np.inf

    def score(first, second):
        nearest = (distances[:, :, first] + distances[:, :, second]).min(axis=1)
        return float(np.mean(np.sort(np.log1p(nearest))[:24]))

    first, second = max(itertools.combinations(range(len(profiles)), 2), key=lambda p: score(*p))
    old = [int(np.flatnonzero(np.all(profiles == action, axis=(1, 2)))[0]) for action in original]
    return profiles[[first, second]], dict(candidate_profiles=len(profiles),
                                           original_score=score(*old), selected_score=score(first, second))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--worlds', type=int, default=TEST_WORLDS)
    parser.add_argument('--contrast-budget', type=int, choices=range(2, BUDGET + 1), default=BUDGET)
    parser.add_argument('--calibrate-contrast', '--calibrate-four', dest='calibrate_four', action='store_true')
    parser.add_argument('--design-pair', action='store_true')
    args = parser.parse_args()
    if args.worlds < 4 or args.worlds % len(MECHANISMS):
        parser.error('--worlds must be a positive multiple of four')
    if args.calibrate_four and args.contrast_budget not in (2, 4):
        parser.error('contrast calibration requires a fixed two-run or four-run budget')
    rng = np.random.default_rng(args.seed)
    menu = np.stack([rng.choice((0., 25., 60., 100.), size=(64, 8)),
                     rng.choice((0., 1.), size=(64, 8))], axis=-1)
    test_actions = np.stack([rng.uniform(0, 100, size=(12, 8)),
                             rng.uniform(0, 1, size=(12, 8))], axis=-1)
    worlds = [random_world(rng, name) for name in MECHANISMS
              for _ in range(args.worlds // len(MECHANISMS))]
    library = model_library()
    test_grid = simulate(library, test_actions)
    # Same heater-off timing and fixed fan setting. Compare temperature
    # responses at 25 W and 100 W to expose departures from proportionality.
    probes = np.zeros((2, 8, 2))
    probes[:, :6, 0] = np.array([25., 100.])[:, None]
    design = None
    if args.design_pair:
        probes, design = select_probe_pair(probes)
        print(f'Frozen probe design: {design}', flush=True)
    treatment = menu.copy()
    treatment[-2:] = probes
    calibration_summary = None
    treatment_grid = simulate(library, treatment)
    fitted_cutoff = .9
    if args.calibrate_four:
        calibration_rng = np.random.default_rng(args.seed + 2)
        calibration_worlds = [random_world(calibration_rng, name) for name in MECHANISMS
                              for _ in range(16)]
        calibration = run(calibration_worlds, calibration_rng, treatment, test_actions,
                          library, treatment_grid, test_grid, policies=('continuous',),
                          initial_actions=(62, 63), run_budget=args.contrast_budget)
        final_calibration = [row for row in calibration if row['step'] == args.contrast_budget]
        eligible = []
        for cutoff in (.5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .98, .99):
            accepted = [row for row in final_calibration if row['confidence'] >= cutoff]
            correct = sum(row['correct'] for row in accepted)
            if len(accepted) >= 32 and correct / len(accepted) >= .9:
                eligible.append((correct, cutoff, len(accepted)))
        fitted_cutoff = max(eligible)[1] if eligible else 1.01
        calibration_summary = dict(worlds=len(final_calibration), cutoff=fitted_cutoff if eligible else None,
                                   confirmed=max(eligible)[2] if eligible else 0,
                                   correct=max(eligible)[0] if eligible else 0)
        print(f'Contrast calibration complete: {calibration_summary}', flush=True)

    rows = []
    decisions = {}
    for name, actions, opening, budget in (
        ('baseline', menu, (), BUDGET),
        ('temperature_contrast', treatment, (62, 63), args.contrast_budget),
    ):
        history = run(worlds, np.random.default_rng(args.seed + 1), actions, test_actions,
                      library, treatment_grid if opening else simulate(library, actions), test_grid,
                      threshold={'continuous': .9}, policies=('continuous',),
                      minimum_runs=min(4, budget), initial_actions=opening, run_budget=budget)
        final = [dict(row, confirmed=row['status'] == 'confirmed') for row in history
                 if row['status'] != 'needs_experiment']
        assert len(final) == len(worlds)
        decisions[name] = {row['world']: row for row in final}
        rows.extend(dict(arm=name, **row) for row in history)
        if args.calibrate_four and opening:
            # Both rules at a budget of two or four consume identical evidence. Re-score only
            # the final decision, so calibration cannot change acquisition.
            adjusted = {}
            for row in final:
                confirmed = row['confidence'] >= fitted_cutoff
                adjusted[row['world']] = dict(row, confirmed=confirmed,
                                             status='confirmed' if confirmed else 'inconclusive')
            decisions['calibrated_contrast'] = adjusted
            rows.extend(dict(arm='calibrated_contrast', **{key: value for key, value in row.items() if key != 'confirmed'})
                        for row in adjusted.values())
        print(f'{name} complete', flush=True)

    def radiation_confusion(row):
        return row['confirmed'] and (('radiation' in row['truth']) != ('radiation' in row['predicted']))

    summary = dict(seed=args.seed, worlds=len(worlds), baseline_minimum_runs=4,
                   contrast_minimum_runs=min(4, args.contrast_budget), threshold=.9,
                   probe_heater_watts=probes[:, :, 0].tolist(), probe_fan=probes[:, :, 1].tolist(),
                   design=design, calibration=calibration_summary, arms={})
    for name, records in decisions.items():
        final = list(records.values())
        budget = BUDGET if name == 'baseline' else args.contrast_budget
        summary['arms'][name] = dict(**counts(final), run_budget=budget, reading_budget=budget * READINGS,
                                    correct_if_always_choose_leader=sum(row['correct'] for row in final),
                                    total_readings=sum(row['step'] for row in final) * READINGS,
                                    mean_readings=float(np.mean([row['step'] for row in final])) * READINGS,
                                    radiation_confusions=sum(map(radiation_confusion, final)))
    baseline = decisions['baseline']
    contrast = decisions['calibrated_contrast' if args.calibrate_four else 'temperature_contrast']
    summary['paired'] = dict(
        improved=sum(contrast[i]['confirmed'] and contrast[i]['correct']
                     and not (baseline[i]['confirmed'] and baseline[i]['correct']) for i in baseline),
        regressed=sum(baseline[i]['confirmed'] and baseline[i]['correct']
                      and not (contrast[i]['confirmed'] and contrast[i]['correct']) for i in baseline),
    )
    root = Path(__file__).parent / 'results'
    prefix = 'experiment030' if args.design_pair else 'experiment029' if args.contrast_budget == 2 else 'experiment028' if args.calibrate_four else 'experiment027' if args.contrast_budget < BUDGET else 'experiment026'
    folder = root / datetime.now().strftime(prefix + '-%Y%m%d-%H%M%S-%f')
    folder.mkdir()
    with (folder / 'paired.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
