"""Oracle binary discrimination limits for unresolved GENESIS law pairs.

No noisy experiments are collected. Exhaustively evaluate a finite admissible
input lattice, then probe additional continuous inputs. Report a finite-lattice
information lower bound separately from attainable fixed-pair repeated readings.
"""

import csv
import itertools
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from diagnose_shortlist import parse_model, GRID, evaluate_grid
from diagnose_discrimination import fit_from_grid
from experiment010 import sensor, SIGMA
from experiment014 import simulate
from experiment015 import LOW, HIGH


SEED = 20270103
SOURCES = ('experiment019-20261218-180431-537183', 'experiment020-20261218-180959-823476')
MAX_REPEATS = 512
REQUIRED_KL = .8 * math.log(9)  # binary decisions correct >=90% under both laws


def fixed_repeat_count(p, q):
    """Find a repeat count reaching <=10% error under each fixed model.

    Classify using the sum of quantized readings. Compute its distributions by
    FFT convolution. This is an achievable binary test, not a general lower bound.
    """
    indices = np.arange(len(p))
    if p @ indices > q @ indices:
        p, q = q, p

    def errors(n):
        length = n * (len(p) - 1) + 1
        fft_size = 1 << (length - 1).bit_length()
        p_sum = np.maximum(np.fft.irfft(np.fft.rfft(p, fft_size) ** n, fft_size)[:length], 0)
        q_sum = np.maximum(np.fft.irfft(np.fft.rfft(q, fft_size) ** n, fft_size)[:length], 0)
        p_cdf = np.cumsum(p_sum / p_sum.sum())
        q_cdf = np.cumsum(q_sum / q_sum.sum())
        return float(np.min(np.maximum(1 - p_cdf, q_cdf)))

    # The binary likelihood is monotone in the sum for the discrete Gaussian
    # sensor, up to negligible numerical flooring at the distribution tails.
    if errors(MAX_REPEATS) > .1:
        return None, errors(MAX_REPEATS)
    low, high = 1, MAX_REPEATS
    while low < high:
        mid = (low + high) // 2
        if errors(mid) <= .1:
            high = mid
        else:
            low = mid + 1
    return low, errors(low)


def discrimination_metrics(true, alternative, actions, bins):
    p = sensor(simulate(*true, actions), bins)
    q = sensor(simulate(*alternative, actions), bins)
    log_ratio = np.log(p) - np.log(q)
    forward = np.sum(p * log_ratio, axis=1)
    reverse = -np.sum(q * log_ratio, axis=1)
    maximum_forward = float(np.max(forward))
    maximum_reverse = float(np.max(reverse))
    # This is a necessary condition for any adaptive policy that uses only the
    # given finite action set and must identify BOTH fixed laws with >=90% accuracy.
    necessary = math.ceil(REQUIRED_KL / min(maximum_forward, maximum_reverse)) if min(maximum_forward, maximum_reverse) > 0 else None
    # Pick an action minimizing Bhattacharyya overlap before checking its exact
    # repeated-reading accuracy; it need not be the optimal adaptive design.
    overlap = np.sum(np.sqrt(p * q), axis=1)
    best = int(np.argmin(overlap))
    repeats, error = fixed_repeat_count(p[best], q[best])
    return dict(max_kl_forward=maximum_forward, max_kl_reverse=maximum_reverse,
                necessary_measurements=necessary, achievable_fixed_repeats=repeats,
                symmetric_error=error, best_action=actions[best].tolist())


def least_separated(truth, wrong_structure, actions):
    """Find a hard alternate parameterization by minimizing worst endpoint gap."""
    target = np.clip(simulate(*truth, actions), -6, 6)
    predictions = evaluate_grid(*wrong_structure, actions[None, :, :])[0]
    scores = np.max(np.abs(np.clip(predictions, -6, 6) - target), axis=1)
    parameters = GRID[int(np.argmin(scores))].copy()
    for radius in (.025, .0125, .00625, .003125):
        trial = [parameters.copy()]
        for da, dc in itertools.product((-radius, 0., radius), repeat=2):
            trial.append(np.clip(parameters + (da, dc), LOW, HIGH))
        score = [np.max(np.abs(np.clip(simulate(*wrong_structure, *p, actions), -6, 6) - target)) for p in trial]
        parameters = np.array(trial[int(np.argmin(score))])
    return (*wrong_structure, *parameters)


def main():
    root = Path(__file__).parent / 'results'
    records = {}
    for source in SOURCES:
        with (root / source / 'paired.csv').open(newline='') as handle:
            for row in csv.DictReader(handle):
                if row['step'] != '24' or row['correct'] != 'False':
                    continue
                truth, wrong = parse_model(row['truth']), parse_model(row['recovered'])
                key = (source, row['world'], wrong[:2])
                # Retain one actual history per distinct unresolved rival.
                records.setdefault(key, row)
    rng = np.random.default_rng(SEED)
    lattice = np.array(list(itertools.product((-1.5, -.75, 0., .75, 1.5), repeat=6)))
    continuous = rng.uniform(-1.5, 1.5, size=(8192, 6))
    combined = np.vstack([lattice, continuous])
    bins = np.linspace(-6, 6, 121)
    rows = []
    for (source, world, _), row in records.items():
        truth = parse_model(row['truth'])
        wrong = parse_model(row['recovered'])
        history = np.array(json.loads(row['interventions']))
        observed = np.array(json.loads(row['observations']))
        fitted_wrong, fit_residual = fit_from_grid(wrong[:2], history, observed)
        hard_wrong = least_separated(truth, wrong[:2], combined)
        observed_bins = np.argmin(np.abs(observed[:, None] - bins), axis=1)
        fit_log = float(np.log(sensor(simulate(*fitted_wrong, history), bins)[np.arange(len(observed)), observed_bins]).sum())
        for variant, alternative in (('history_fit', fitted_wrong), ('least_separated', hard_wrong)):
            residual = float(np.sum((np.clip(simulate(*alternative, history), -6, 6) - observed) ** 2))
            discrete = discrimination_metrics(truth, alternative, lattice, bins)
            extended = discrimination_metrics(truth, alternative, combined, bins)
            alternative_log = float(np.log(sensor(simulate(*alternative, history), bins)[np.arange(len(observed)), observed_bins]).sum())
            rows.append(dict(source=source, world=int(world), variant=variant, truth=repr(truth), rival=repr(alternative),
                             history_residual=residual, history_fit_residual=fit_residual,
                             history_penalty_sigma2=(residual - fit_residual) / SIGMA ** 2,
                             history_log_likelihood_penalty=fit_log - alternative_log,
                             lattice_max_kl_forward=discrete['max_kl_forward'], lattice_max_kl_reverse=discrete['max_kl_reverse'],
                             lattice_necessary_measurements=discrete['necessary_measurements'],
                             lattice_fixed_repeats=discrete['achievable_fixed_repeats'],
                             sampled_fixed_repeats=extended['achievable_fixed_repeats'],
                             sampled_best_action=json.dumps(extended['best_action']),
                             sampled_max_kl_forward=extended['max_kl_forward'], sampled_max_kl_reverse=extended['max_kl_reverse']))
    summary = dict(distinct_failure_pairs=len(records), new_measurements=0, lattice_actions=len(lattice),
                   extra_continuous_actions=len(continuous), required_binary_kl_nats=REQUIRED_KL,
                   fixed_repeat_limit=MAX_REPEATS, variants={})
    for variant in ('history_fit', 'least_separated'):
        selected = [row for row in rows if row['variant'] == variant]
        bounds = [r['lattice_necessary_measurements'] for r in selected if r['lattice_necessary_measurements'] is not None]
        repeats = [r['sampled_fixed_repeats'] for r in selected if r['sampled_fixed_repeats'] is not None]
        summary['variants'][variant] = dict(lattice_lower_bound_min=min(bounds), lattice_lower_bound_max=max(bounds),
            sampled_repeat_min=min(repeats), sampled_repeat_max=max(repeats),
            pairs_with_lattice_lower_bound_above_12=sum(r['lattice_necessary_measurements'] is None or r['lattice_necessary_measurements'] > 12 for r in selected),
            pairs_with_lattice_lower_bound_above_24=sum(r['lattice_necessary_measurements'] is None or r['lattice_necessary_measurements'] > 24 for r in selected),
            pairs_with_sampled_fixed_repeats_above_12=sum(r['sampled_fixed_repeats'] is None or r['sampled_fixed_repeats'] > 12 for r in selected),
            pairs_with_sampled_fixed_repeats_above_24=sum(r['sampled_fixed_repeats'] is None or r['sampled_fixed_repeats'] > 24 for r in selected),
            pairs_within_10_to_1_history_likelihood=sum(r['history_log_likelihood_penalty'] <= math.log(10) for r in selected),
            plausible_pairs_with_lattice_lower_bound_above_24=sum(r['history_log_likelihood_penalty'] <= math.log(10) and
                (r['lattice_necessary_measurements'] is None or r['lattice_necessary_measurements'] > 24) for r in selected))
    folder = root / datetime.now().strftime('identifiability-diagnostic-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    with (folder / 'per_pair.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
