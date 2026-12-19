"""Compare endpoint-only with visible time-series discovery at explicit costs."""

import argparse
import csv
import hashlib
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from diagnose_shortlist import GRID, COARSE, parse_model
from experiment006 import entropy
from experiment008 import normalize
from experiment010 import expression_value, grammar, sensor, SIGMA
from experiment013 import optimize_action
from experiment014 import simulate
from experiment015 import fit_parameters, LOW, HIGH
from experiment018 import optimize_particles


SEED = 20270103
FIT_LIMIT = 24


def simulate_trace(expression, strength, a, c, controls):
    """Read only the visible coordinate x after each input step."""
    x = np.zeros(len(controls))
    h = np.zeros_like(x)
    trace = []
    for u in controls.T:
        extra = expression_value(expression, dict(x=x, h=h, u=u))
        x, h = a * x + .7 * h + strength * extra, c * h + u
        trace.append(x)
    return np.stack(trace, axis=-1)


def trace_grid(expression, strength, controls):
    a = GRID[:, 0, None]
    c = GRID[:, 1, None]
    x = np.zeros((len(GRID), len(controls)))
    h = np.zeros_like(x)
    trace = []
    for u in controls.T:
        extra = expression_value(expression, dict(x=x, h=h, u=u))
        x, h = a * x + .7 * h + strength * extra, c * h + u
        trace.append(x)
    return np.stack(trace, axis=-1)


def endpoint_model(*args):
    return simulate(*args)[:, None]


def scheduled_model(timings):
    timings = np.asarray(timings)

    def model(*args):
        return np.take_along_axis(simulate_trace(*args), timings, axis=-1)

    return model


def observe(truth, action, world, repeat, bins):
    key = repr((SEED, world, tuple(float(x) for x in action), repeat)).encode()
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'little')
    rng = np.random.default_rng(seed)
    likelihood = sensor(simulate_trace(*truth, action[None, :])[0], bins)
    # Independent noise at every visible-state reading. The final draw is
    # identical for both interfaces on the same action and repetition.
    return np.array([rng.choice(len(bins), p=p) for p in likelihood])


class TraceScreen:
    def __init__(self, structures, menu):
        self.structures = structures
        values = self.predict(menu)
        self.menu_cache = {tuple(action): values[:, :, i, :] for i, action in enumerate(menu)}
        self.cache = dict(self.menu_cache)

    def predict(self, controls):
        return np.array([trace_grid(*structure, controls) for structure in self.structures])

    def reset(self):
        self.cache = dict(self.menu_cache)

    def get(self, action):
        key = tuple(action)
        if key not in self.cache:
            self.cache[key] = self.predict(action[None, :])[:, :, 0, :]
        return self.cache[key]

    def fit(self, history, observed_values, mode, timings=None):
        predictions = np.stack([self.get(action) for action in history], axis=2)
        model = simulate_trace if mode == 'trace' else endpoint_model
        if mode == 'endpoint':
            predictions = predictions[..., -1:]
        elif timings is not None:
            predictions = np.take_along_axis(predictions, np.asarray(timings)[None, None, :, :], axis=-1)
            model = scheduled_model(timings)
        residuals = np.sum((np.clip(predictions, -6, 6) - observed_values) ** 2, axis=(-1, -2))
        starts = residuals.argmin(axis=1)
        order = np.argsort(residuals.min(axis=1), kind='stable')[:FIT_LIMIT]
        return [(int(i), *fit_parameters(*self.structures[i], GRID[starts[i]], np.array(history), observed_values,
                                        simulate_model=model)) for i in order]


def log_weights(models, history, observed, bins, model):
    predictions = np.array([model(*m, np.array(history)) for m in models])
    likelihood = sensor(predictions, bins).reshape(len(models), -1, len(bins))
    observed = np.array(observed).ravel()
    return np.sum(np.log(likelihood[:, np.arange(len(observed)), observed]), axis=1)


def particles_from_fit(fitted, history, observed, bins, model):
    particles = []
    for _, fit, _ in fitted:
        expression, strength, a, c = fit
        parameters = np.array([a, c])

        def prediction(p):
            return np.clip(model(expression, strength, *p, np.array(history)), -6, 6).ravel()

        jacobian = np.column_stack([(prediction(parameters + offset) - prediction(parameters - offset)) / .0002
                                    for offset in np.eye(2) * .0001])
        covariance = np.linalg.inv(jacobian.T @ jacobian / SIGMA ** 2 + np.diag(1 / ((HIGH - LOW) / 2) ** 2))
        eigenvalues, axes = np.linalg.eigh(covariance)
        offsets = [np.zeros(2)]
        for axis, value in zip(axes.T, eigenvalues):
            displacement = axis * np.sqrt(value)
            offsets.extend((displacement, -displacement))
        particles.extend((expression, strength, *np.clip(parameters + offset, LOW, HIGH)) for offset in offsets)
    logs = log_weights(particles, history, observed, bins, model)
    return particles, normalize(np.exp(logs - logs.max()))


def trace_score(weights, predictions):
    """Gaussian joint-information proxy; accounts for correlated time readings."""
    predictions = np.clip(predictions, -6, 6)
    mean = np.einsum('h,hat->at', weights, predictions)
    centered = predictions - mean
    covariance = np.einsum('h,hat,has->ats', weights, centered, centered)
    _, logdet = np.linalg.slogdet(np.eye(predictions.shape[-1]) + covariance / SIGMA ** 2)
    return .5 * logdet


def trace_optimize(models, weights, menu, menu_predictions):
    indices = np.flatnonzero(weights > 1e-8)
    weights_all = normalize(weights[indices])
    start = int(np.argmax(trace_score(weights_all, menu_predictions[indices])))
    current = menu[start].copy()
    shortlist = indices[np.argsort(-weights[indices])[:64]]
    short_weights = normalize(weights[shortlist])
    for delta in (.375, .1875):
        neighbors = [current.copy()]
        for coordinate in range(len(current)):
            for direction in (-1, 1):
                action = current.copy()
                action[coordinate] = np.clip(action[coordinate] + direction * delta, -1.5, 1.5)
                neighbors.append(action)
        neighbors = np.array(neighbors)
        predictions = np.array([simulate_trace(*models[i], neighbors) for i in shortlist])
        current = neighbors[int(np.argmax(trace_score(short_weights, predictions)))].copy()
    finalists = np.array([menu[start], current])
    predictions = np.array([simulate_trace(*models[i], finalists) for i in indices])
    return finalists[int(np.argmax(trace_score(weights_all, predictions)))].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=int, default=12)
    parser.add_argument('--endpoint-runs', type=int, default=24)
    parser.add_argument('--trace-runs', type=int, default=12)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    menu = rng.choice((-1.5, -.75, 0., .75, 1.5), size=(64, 6))
    endpoint_test = rng.uniform(-1.3, 1.3, size=(32, 7))
    state_test = rng.uniform(-1.7, 1.7, size=(32, 3))
    state_values = dict(zip(('x', 'h', 'u'), state_test.T))
    bins = np.linspace(-6, 6, 121)
    probes = dict(zip(('x', 'h', 'u'), np.random.default_rng(4905).uniform(-1.7, 1.7, size=(32, 3)).T))
    seen = set()
    structures = []
    for expression, strength in itertools.product(grammar(5), (-.35, .35)):
        signature = np.round(strength * expression_value(expression, probes), 9).tobytes()
        if signature not in seen:
            seen.add(signature)
            structures.append((expression, strength))
    root = Path(__file__).parent / 'results'
    previous = set()
    prior_runs = ('experiment015-20261218-171803-287071', 'experiment016-20261218-172047-272439',
                  'experiment017-20261218-172444-512611', 'experiment018-20261218-173607-199502',
                  'experiment019-20261218-180431-537183', 'experiment020-20261218-180959-823476')
    for name in prior_runs:
        with (root / name / 'paired.csv').open(newline='') as handle:
            previous.update(parse_model(row['truth'])[0] for row in csv.DictReader(handle))
    shallow = set(grammar(4))
    eligible = [expression for expression in grammar(5) if expression not in shallow and expression not in previous
                and any(op in repr(expression) for op in ('sin', 'tanh'))
                and any(op in repr(expression) for op in ("'+'", "'*'"))
                and sum(f"'{name}'" in repr(expression) for name in ('x', 'h', 'u')) >= 2]
    truths = [(eligible[i], float(rng.choice((-.35, .35))), float(rng.uniform(.34, .66)), float(rng.uniform(.33, .57)))
              for i in rng.choice(len(eligible), args.worlds, replace=False)]
    screen = TraceScreen(structures, menu)
    coarse_models = [(*structure, *GRID[i]) for structure in structures for i in COARSE]
    coarse_trace = np.stack([screen.get(action)[:, COARSE, :].reshape(-1, 6) for action in menu], axis=1)
    coarse_endpoint_likelihood = sensor(coarse_trace[..., -1], bins)
    coarse_endpoint_entropy = entropy(coarse_endpoint_likelihood)
    rows = []
    for world, truth in enumerate(truths):
        screen.reset()
        expected = simulate(*truth, endpoint_test)
        expected_term = truth[1] * expression_value(truth[0], state_values)
        for mode, budget, model in (('endpoint', args.endpoint_runs, endpoint_model), ('trace', args.trace_runs, simulate_trace)):
            history, observed, counts = [], [], {}
            posterior = np.full(len(coarse_models), 1 / len(coarse_models))
            fitted = None
            particles = None
            for run in range(1, budget + 1):
                if particles is None:
                    if mode == 'endpoint':
                        action = optimize_action('optimized_information', posterior, coarse_models, menu, coarse_endpoint_likelihood,
                                                 coarse_endpoint_entropy, bins, simulate_model=simulate)
                    else:
                        action = trace_optimize(coarse_models, posterior, menu, coarse_trace)
                else:
                    particle_models, weights, menu_predictions = particles
                    if mode == 'endpoint':
                        menu_likelihood = sensor(menu_predictions[..., -1], bins)
                        action = optimize_particles('parameter_information', particle_models, weights, None, menu, menu_likelihood, bins)
                    else:
                        action = trace_optimize(particle_models, weights, menu, menu_predictions)
                key = tuple(action)
                reading = observe(truth, action, world, counts.get(key, 0), bins)
                counts[key] = counts.get(key, 0) + 1
                reading = reading if mode == 'trace' else reading[-1:]
                history.append(action)
                observed.append(reading)
                if particles is None:
                    predictions = screen.get(action)[:, COARSE, :].reshape(-1, 6)
                    if mode == 'endpoint':
                        predictions = predictions[:, -1:]
                    probability = sensor(predictions, bins)
                    log_posterior = np.log(np.maximum(posterior, 1e-300)) + np.log(probability[:, np.arange(len(reading)), reading]).sum(axis=1)
                    posterior = normalize(np.exp(log_posterior - log_posterior.max()))
                else:
                    particle_models, weights, menu_predictions = particles
                    probability = sensor(np.array([model(*p, action[None, :])[0] for p in particle_models]), bins)
                    log_posterior = np.log(np.maximum(weights, 1e-300)) + np.log(probability[:, np.arange(len(reading)), reading]).sum(axis=1)
                    weights = normalize(np.exp(log_posterior - log_posterior.max()))
                    particles = particle_models, weights, menu_predictions
                # Refresh after three endpoint readings or each six-reading run.
                if mode == 'trace' or run % 3 == 0:
                    fitted = screen.fit(history, bins[np.array(observed)], mode)
                    if run < budget:
                        particle_models, weights = particles_from_fit(fitted, history, observed, bins, model)
                        menu_predictions = np.array([model(*p, menu) for p in particle_models])
                        particles = particle_models, weights, menu_predictions
                if fitted is None or (mode == 'endpoint' and run % 3 != 0):
                    continue
                fitted_models = [fit for _, fit, _ in fitted]
                logs = log_weights(fitted_models, history, observed, bins, model)
                best = int(np.argmax(logs))
                recovery = fitted_models[best]
                matches = [np.max(np.abs(fit[1] * expression_value(fit[0], state_values) - expected_term)) < 1e-8 for fit in fitted_models]
                rows.append(dict(world=world, mode=mode, runs=run, sensor_readings=run * (6 if mode == 'trace' else 1),
                                 truth=repr(truth), recovered=repr(recovery), correct=bool(matches[best]), retained=bool(any(matches)),
                                 endpoint_rmse=float(np.sqrt(np.mean((simulate(*recovery, endpoint_test) - expected) ** 2)))))
        print(f'World {world + 1}/{args.worlds} complete', flush=True)
    summary = dict(seed=SEED, worlds=args.worlds, readings_per_trace=6, structures=len(structures),
                   by_runs={}, by_sensor_readings={})
    for metric, key in (('runs', 'by_runs'), ('sensor_readings', 'by_sensor_readings')):
        for value in sorted(set(r[metric] for r in rows)):
            summary[key][value] = {}
            for mode in ('endpoint', 'trace'):
                selected = [r for r in rows if r['mode'] == mode and r[metric] == value]
                if selected:
                    summary[key][value][mode] = dict(correct=sum(r['correct'] for r in selected),
                        retained=sum(r['retained'] for r in selected), endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])))
    folder = root / datetime.now().strftime('experiment021-%Y%m%d-%H%M%S-%f')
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
