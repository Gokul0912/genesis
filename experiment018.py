"""Active discovery with dense parameter screening and structure-level design."""

import argparse
import ast
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from diagnose_shortlist import GRID, COARSE, evaluate_grid, parse_model
from diagnose_discrimination import design_batch, design_multi_batch, optimize as optimize_profile
from experiment006 import entropy
from experiment008 import normalize
from experiment010 import expression_value, grammar, sensor, SIGMA
from experiment013 import optimize_action
from experiment014 import simulate, observation
from experiment015 import fit_parameters, LOW, HIGH


SEED = 20261230
POLICIES = ('parameter_information', 'structure_information')
FIT_LIMIT = 24


class GridScreen:
    """Keep all candidate theories eligible and score them on every observation."""

    def __init__(self, structures, menu):
        self.structures = structures
        values = self.predict(menu)
        self.menu_cache = {tuple(action): values[:, :, i] for i, action in enumerate(menu)}
        self.cache = dict(self.menu_cache)

    def predict(self, controls):
        return np.array([evaluate_grid(*structure, controls[None, :, :])[0] for structure in self.structures])

    def reset(self):
        self.cache = dict(self.menu_cache)

    def get(self, action):
        key = tuple(action)
        if key not in self.cache:
            self.cache[key] = self.predict(action[None, :])[:, :, 0]
        return self.cache[key]

    def fit(self, history, observations):
        controls = np.array(history)
        observations = np.array(observations)
        predictions = np.stack([self.get(action) for action in controls], axis=-1)
        residuals = np.sum((np.clip(predictions, -6, 6) - observations) ** 2, axis=-1)
        starts = residuals.argmin(axis=1)
        scores = residuals.min(axis=1)
        order = np.argsort(scores, kind='stable')[:FIT_LIMIT]
        return [(int(index), *fit_parameters(*self.structures[index], GRID[starts[index]], controls, observations))
                for index in order]


def parameter_particles(fitted, controls, observed, bins, menu):
    """Retain parameter uncertainty near each continuously fitted theory."""
    particles = []
    groups = []
    controls = np.array(controls)
    for group, (_, model, _) in enumerate(fitted):
        expression, strength, a, c = model
        parameters = np.array([a, c])

        def prediction(p):
            return np.clip(simulate(expression, strength, *p, controls), -6, 6)

        jacobian = np.column_stack([(prediction(parameters + offset) - prediction(parameters - offset)) / .0002
                                    for offset in np.eye(2) * .0001])
        # Weak prior precision keeps the local uncertainty finite for poorly
        # identifiable parameters. Both acquisition policies use these particles.
        covariance = np.linalg.inv(jacobian.T @ jacobian / SIGMA ** 2 + np.diag(1 / ((HIGH - LOW) / 2) ** 2))
        eigenvalues, axes = np.linalg.eigh(covariance)
        offsets = [np.zeros(2)]
        for axis, variance in zip(axes.T, eigenvalues):
            displacement = axis * np.sqrt(variance)
            offsets.extend((displacement, -displacement))
        for offset in offsets:
            params = np.clip(parameters + offset, LOW, HIGH)
            particles.append((expression, strength, *params))
            groups.append(group)
    groups = np.array(groups)
    predictions = np.array([simulate(*model, controls) for model in particles])
    likelihood = sensor(predictions, bins)
    log_weight = np.sum(np.log(likelihood[:, np.arange(len(observed)), observed]), axis=1)
    weights = normalize(np.exp(log_weight - log_weight.max()))
    membership = np.eye(len(fitted))[groups]
    menu_likelihood = sensor(np.array([simulate(*model, menu) for model in particles]), bins)
    return particles, weights, membership, menu_likelihood


def acquisition_scores(policy, weights, membership, likelihood):
    predictive = np.einsum('h,hao->ao', weights, likelihood)
    if policy == 'parameter_information':
        conditional = np.einsum('h,ha->a', weights, entropy(likelihood))
    else:
        # Each fitted structure contributes exactly five adjacent particles.
        joint = (weights[:, None, None] * likelihood).reshape(membership.shape[1], 5, *likelihood.shape[1:]).sum(axis=1)
        masses = weights @ membership
        conditional = np.einsum('g,ga->a', masses, entropy(joint / np.maximum(masses[:, None, None], 1e-300)))
    return entropy(predictive) - conditional


def optimize_particles(policy, particles, weights, membership, menu, menu_likelihood, bins):
    best_index = int(np.argmax(acquisition_scores(policy, weights, membership, menu_likelihood)))
    current = menu[best_index].copy()
    for delta in (.375, .1875):
        neighbors = [current.copy()]
        for coordinate in range(len(current)):
            for direction in (-1, 1):
                action = current.copy()
                action[coordinate] = np.clip(action[coordinate] + direction * delta, -1.5, 1.5)
                neighbors.append(action)
        neighbors = np.array(neighbors)
        likelihood = sensor(np.array([simulate(*model, neighbors) for model in particles]), bins)
        current = neighbors[int(np.argmax(acquisition_scores(policy, weights, membership, likelihood)))].copy()
    return current


def plausible_pair(fitted, history, observed, bins):
    """Pick a pair using observed evidence only; retain every other candidate."""
    logs = np.array([np.log(sensor(simulate(*model, np.array(history)), bins)[np.arange(len(observed)), observed]).sum()
                     for _, model, _ in fitted])
    weights = normalize(np.exp(logs - logs.max()))
    top = np.argsort(-weights)[:2]
    if weights[top].sum() < .8 or logs[top[0]] - logs[top[1]] > np.log(10):
        return None
    pair = tuple(fitted[i][1] for i in top)
    identity = tuple(sorted(fitted[i][0] for i in top))
    return identity, pair


def plausible_group(fitted, history, observed, bins):
    """Keep all relatively plausible structures and at least 95% fit mass."""
    logs = np.array([np.log(sensor(simulate(*model, np.array(history)), bins)[np.arange(len(observed)), observed]).sum()
                     for _, model, _ in fitted])
    weights = normalize(np.exp(logs - logs.max()))
    order = np.argsort(-weights)
    within_ratio = logs >= logs.max() - np.log(10)
    mass_count = min(len(order), int(np.searchsorted(np.cumsum(weights[order]), .95)) + 1)
    selected = [int(i) for i in order if within_ratio[i] or i in order[:mass_count]]
    if len(selected) < 2:
        return None
    identity = tuple(sorted(fitted[i][0] for i in selected))
    return identity, [fitted[i][1] for i in selected], normalize(weights[selected])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=int, default=12)
    parser.add_argument('--budget', type=int, default=18, choices=(12, 18, 24))
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--profile', action='store_true', help='Compare prospective complementary batches against optimized parameter information.')
    parser.add_argument('--multi', action='store_true', help='Compare multi-theory batches with pairwise and parameter information.')
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    policies = ('parameter_information', 'profile_batch', 'multi_profile') if args.multi else ('parameter_information', 'profile_batch') if args.profile else POLICIES
    menu = rng.choice((-1.5, -.75, 0., .75, 1.5), size=(64, 6))
    # Both prospective policies can select from the same enlarged pool and
    # use local input optimization. Initial sparse-grid design remains fixed.
    design_menu = np.vstack([menu, rng.uniform(-1.5, 1.5, size=(192, 6))]) if args.profile or args.multi else menu
    endpoint_test = rng.uniform(-1.3, 1.3, size=(32, 7))
    state_test = rng.uniform(-1.7, 1.7, size=(32, 3))
    state_values = dict(zip(('x', 'h', 'u'), state_test.T))
    bins = np.linspace(-6, 6, 121)
    # Deduplicate syntactic aliases on independent model-design probes only.
    probes = dict(zip(('x', 'h', 'u'), np.random.default_rng(4905).uniform(-1.7, 1.7, size=(32, 3)).T))
    seen = set()
    structures = []
    for expression, strength in itertools.product(grammar(5), (-.35, .35)):
        signature = np.round(strength * expression_value(expression, probes), 9).tobytes()
        if signature not in seen:
            seen.add(signature)
            structures.append((expression, strength))
    previous = set()
    root = Path(__file__).parent / 'results'
    previous_runs = ['experiment015-20261218-171803-287071', 'experiment016-20261218-172047-272439', 'experiment017-20261218-172444-512611']
    if args.profile or args.multi:
        previous_runs.append('experiment018-20261218-173607-199502')
    if args.multi:
        previous_runs.append('experiment019-20261218-180431-537183')
    for name in previous_runs:
        with (root / name / 'paired.csv').open(newline='') as handle:
            previous.update(parse_model(row['truth'])[0] for row in csv.DictReader(handle))
    shallow = set(grammar(4))
    eligible = [expression for expression in grammar(5) if expression not in shallow and expression not in previous
                and any(op in repr(expression) for op in ('sin', 'tanh'))
                and any(op in repr(expression) for op in ("'+'", "'*'"))
                and sum(f"'{name}'" in repr(expression) for name in ('x', 'h', 'u')) >= 2]
    truths = [(eligible[i], float(rng.choice((-.35, .35))), float(rng.uniform(.34, .66)), float(rng.uniform(.33, .57)))
              for i in rng.choice(len(eligible), args.worlds, replace=False)]
    screen = GridScreen(structures, menu)
    # For the first three measurements, initialize with the same sparse-grid
    # information gain for both policies; subsequent screening uses all 63 points.
    coarse_models = [(*structure, *GRID[i]) for structure in structures for i in COARSE]
    coarse_predictions = np.stack([screen.get(action)[:, COARSE].reshape(-1) for action in menu], axis=1)
    coarse_likelihood = sensor(coarse_predictions, bins)
    coarse_entropy = entropy(coarse_likelihood)
    rows = []
    for world, truth in enumerate(truths):
        screen.reset()
        expected = simulate(*truth, endpoint_test)
        expected_term = truth[1] * expression_value(truth[0], state_values)
        for policy in policies:
            posterior = np.full(len(coarse_models), 1 / len(coarse_models))
            history, observed = [], []
            counts = {}
            fitted = None
            particle_data = None
            pending = []
            batch_identity = None
            batch_measurements = 0
            for step in range(1, args.budget + 1):
                if len(history) >= 3 and len(history) % 3 == 0 and particle_data is None:
                    fitted = screen.fit(history, bins[np.array(observed)])
                    particle_data = parameter_particles(fitted, history, observed, bins, design_menu)
                if particle_data is None:
                    action = optimize_action('optimized_information', posterior, coarse_models, menu, coarse_likelihood,
                                             coarse_entropy, bins, simulate_model=simulate)
                else:
                    particles, weights, membership, menu_likelihood = particle_data
                    if policy == 'profile_batch' and len(history) >= 6:
                        pair_data = plausible_pair(fitted, history, observed, bins)
                        if pair_data is None or pair_data[0] != batch_identity:
                            pending.clear()
                        if pair_data is not None and not pending:
                            batch_identity, (a, b) = pair_data
                            controls = np.array(history)
                            nominal = optimize_profile(a, b, controls, design_menu, False)
                            robust = optimize_profile(a, b, controls, design_menu, True)
                            candidates = np.vstack([design_menu, nominal, robust])
                            pending = list(design_batch(a, b, controls, candidates, 6))
                    if policy == 'multi_profile' and len(history) >= 6:
                        group_data = plausible_group(fitted, history, observed, bins)
                        if group_data is None or group_data[0] != batch_identity:
                            pending.clear()
                        if group_data is not None and not pending:
                            batch_identity, group_models, group_weights = group_data
                            controls = np.array(history)
                            nominal = optimize_profile(*group_models[:2], controls, design_menu, False)
                            robust = optimize_profile(*group_models[:2], controls, design_menu, True)
                            candidates = np.vstack([design_menu, nominal, robust])
                            pending = list(design_multi_batch(group_models, group_weights, controls, candidates, 6))
                    if policy in ('profile_batch', 'multi_profile') and pending:
                        action = pending.pop(0)
                        batch_measurements += 1
                    else:
                        info_policy = 'parameter_information' if policy in ('profile_batch', 'multi_profile') else policy
                        action = optimize_particles(info_policy, particles, weights, membership, design_menu, menu_likelihood, bins)
                key = tuple(action)
                outcome = observation(truth, action, 3000 + world, counts.get(key, 0), bins)
                counts[key] = counts.get(key, 0) + 1
                history.append(action)
                observed.append(outcome)
                if particle_data is None:
                    posterior = normalize(posterior * sensor(screen.get(action)[:, COARSE].reshape(-1), bins)[:, outcome])
                else:
                    particles, weights, membership, menu_likelihood = particle_data
                    likelihood = sensor(np.array([simulate(*model, action[None, :])[0] for model in particles]), bins)
                    weights = normalize(weights * likelihood[:, outcome])
                    particle_data = particles, weights, membership, menu_likelihood
                if step % 3 == 0:
                    # Re-evaluate all structures at each scheduled refit, so a
                    # currently weak hypothesis can re-enter later.
                    fitted = screen.fit(history, bins[np.array(observed)])
                    particle_data = parameter_particles(fitted, history, observed, bins, design_menu)
                if step not in (6, 12, 18, 24):
                    continue
                models = [model for _, model, _ in fitted]
                likelihood = [sensor(simulate(*model, np.array(history)), bins) for model in models]
                logs = np.array([np.log(p[np.arange(len(observed)), observed]).sum() for p in likelihood])
                best = int(np.argmax(logs))
                recovered = models[best]
                matches = [np.max(np.abs(model[1] * expression_value(model[0], state_values) - expected_term)) < 1e-8 for model in models]
                plausible = logs >= logs.max() - np.log(10)
                rmse = float(np.sqrt(np.mean((simulate(*recovered, endpoint_test) - expected) ** 2)))
                rows.append(dict(world=world, policy=policy, step=step, truth=repr(truth), recovered=repr(recovered),
                                 correct=bool(matches[best]), retained=bool(any(matches)),
                                 plausible_retained=bool(np.any(plausible & matches)), plausible_count=int(plausible.sum()),
                                 batch_measurements=batch_measurements,
                                 endpoint_rmse=rmse, interventions=json.dumps([a.tolist() for a in history]),
                                 observations=json.dumps([float(bins[o]) for o in observed])))
        print(f'World {world + 1}/{args.worlds} complete', flush=True)
    summary = dict(seed=args.seed, worlds=args.worlds, budget=args.budget, structures=len(structures), parameter_grid=len(GRID),
                   design_menu=len(design_menu),
                   by_measurements={})
    for step in (6, 12, 18, 24):
        if step > args.budget:
            continue
        summary['by_measurements'][step] = {}
        for policy in policies:
            selected = [r for r in rows if r['policy'] == policy and r['step'] == step]
            summary['by_measurements'][step][policy] = dict(correct=sum(r['correct'] for r in selected),
                retained=sum(r['retained'] for r in selected), plausible_retained=sum(r['plausible_retained'] for r in selected),
                mean_plausible=float(np.mean([r['plausible_count'] for r in selected])),
                mean_batch_measurements=float(np.mean([r['batch_measurements'] for r in selected])),
                endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])))
    prefix = 'experiment020' if args.multi else 'experiment019' if args.profile else 'experiment018'
    folder = root / datetime.now().strftime(prefix + '-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    with (folder / 'paired.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
