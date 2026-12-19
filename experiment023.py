"""A physics-inspired thermal laboratory with uncertainty-aware confirmation.

The observer sees surface temperature only. The simulator is a lumped heat
balance, not a validated model of a particular device or building.
"""

import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np


SEED = 20270105
AMBIENT = 293.15  # kelvin
SIGMA = .4       # kelvin, independent sensor noise
MECHANISMS = ('single_linear', 'single_radiation', 'two_node_linear', 'two_node_radiation')
CALIBRATION_WORLDS = 48
TEST_WORLDS = 48
BUDGET = 8
READINGS = 4


def model_library():
    models = []
    for mechanism in MECHANISMS:
        coupling = (.3, .7, 1.1) if 'two_node' in mechanism else (0.,)
        mass = (35., 65., 95.) if 'two_node' in mechanism else (65.,)
        radiation = (2e-9, 4e-9) if 'radiation' in mechanism else (0.,)
        for cs, air, contact, cm, rad in itertools.product((18., 25., 32.), (.25, .5, .75), coupling, mass, radiation):
            models.append((mechanism, cs, air, contact, cm, rad))
    return models


def simulate(models, actions):
    """Integrate surface / internal-mass energy balances with known heater/fan inputs.

    Each action comprises eight five-second blocks. Surface readings occur at
    10, 20, 30, and 40 seconds. Internal temperature is never observed.
    """
    parameters = np.array([model[1:] for model in models], dtype=float)
    cs, air, contact, cm, radiation = parameters.T[:, :, None]
    surface = np.full((len(models), len(actions)), AMBIENT)
    mass = surface.copy()
    result = []
    for block in range(8):
        heater = actions[:, block, 0]
        fan = actions[:, block, 1]
        for _ in range(10):
            delta = surface - AMBIENT
            convection = air * (1 + .8 * fan) * delta
            radiated = radiation * (surface ** 4 - AMBIENT ** 4)
            transferred = contact * (surface - mass)
            surface, mass = surface + .5 * (heater - convection - radiated - transferred) / cs, mass + .5 * transferred / cm
        if block % 2 == 1:
            result.append(surface - AMBIENT)
    return np.stack(result, axis=-1)


def random_world(rng, mechanism):
    # Continuous, off-grid physical parameters in the supplied physical ranges.
    return (mechanism, float(rng.uniform(19, 31)), float(rng.uniform(.28, .72)),
            float(rng.uniform(.35, 1.05)) if 'two_node' in mechanism else 0.,
            float(rng.uniform(40, 90)) if 'two_node' in mechanism else 65.,
            float(rng.uniform(2.1e-9, 3.9e-9)) if 'radiation' in mechanism else 0.)


def gaussian_information(weights, predictions):
    mean = np.einsum('h,hat->at', weights, predictions)
    centered = predictions - mean
    covariance = np.einsum('h,hat,has->ats', weights, centered, centered)
    _, logdet = np.linalg.slogdet(np.eye(predictions.shape[-1]) + covariance / SIGMA ** 2)
    return .5 * logdet


class ThermalDiscovery:
    """Reusable inference/confirmation interface over a thermal hypothesis library."""

    def __init__(self, models, actions, predictions, policy, threshold=None):
        self.models = models
        self.actions = actions
        self.predictions = predictions
        self.policy = policy
        self.threshold = threshold
        self.membership = np.array([[m[0] == mechanism for mechanism in MECHANISMS] for m in models])
        self.prior = np.sum(self.membership / self.membership.sum(axis=0), axis=1) / len(MECHANISMS)
        self.posterior = self.prior.copy()
        self.history = []

    def suggest_experiment(self):
        score = gaussian_information(self.posterior, self.predictions)
        if self.policy == 'confirmation' and len(self.history) >= 2:
            masses = self.posterior @ self.membership
            for k, mass in enumerate(masses):
                if mass <= 1e-10:
                    continue
                mask = self.membership[:, k]
                score -= mass * gaussian_information(self.posterior[mask] / mass, self.predictions[mask])
        return int(np.argmax(score))

    def observe(self, action, readings):
        if not 0 <= action < len(self.actions) or len(readings) != READINGS:
            raise ValueError('An action ID and four surface temperature rises are required.')
        readings = np.asarray(readings, dtype=float)
        if not np.all(np.isfinite(readings)):
            raise ValueError('Readings must be finite.')
        residual = self.predictions[:, action, :] - readings
        log_weights = np.log(np.maximum(self.posterior, 1e-300)) - .5 * np.sum((residual / SIGMA) ** 2, axis=1)
        weights = np.exp(log_weights - log_weights.max())
        self.posterior = weights / weights.sum()
        self.history.append(dict(action=int(action), readings=readings.tolist()))

    def report(self, budget):
        masses = self.posterior @ self.membership
        order = np.argsort(-masses)
        best = int(order[0])
        confident = self.threshold is not None and masses[best] >= self.threshold
        action = self.suggest_experiment() if not confident and len(self.history) < budget else None
        alternatives = []
        for index in order:
            if masses[index] <= 1e-10:
                continue
            candidate = dict(mechanism=MECHANISMS[index], posterior=float(masses[index]))
            if action is not None:
                mask = self.membership[:, index]
                weights = self.posterior[mask] / masses[index]
                predicted = weights @ self.predictions[mask, action]
                candidate['expected_temperature_rise_kelvin'] = predicted.tolist()
            alternatives.append(candidate)
        return dict(status='confirmed' if confident else 'needs_experiment' if action is not None else 'inconclusive',
                    leading_mechanism=MECHANISMS[best], confidence=float(masses[best]),
                    confidence_threshold=self.threshold, runs=len(self.history), sensor_readings=len(self.history) * READINGS,
                    hypotheses=alternatives, proposed_action=action,
                    proposed_heater_watts_and_fan=self.actions[action].tolist() if action is not None else None)


def run_worlds(worlds, policies, rng, models, actions, predictions, test_actions, test_predictions):
    rows = []
    reports = {}
    for index, truth in enumerate(worlds):
        actual = simulate([truth], actions)[0]
        expected = simulate([truth], test_actions)[0]
        # Independent pre-drawn readings; identical action/repetition pairs
        # share noise across acquisition policies.
        noise = rng.normal(0, SIGMA, size=(len(actions), BUDGET, READINGS))
        for policy in policies:
            engine = ThermalDiscovery(models, actions, predictions, policy)
            counts = np.zeros(len(actions), dtype=int)
            reports[index, policy] = []
            for step in range(1, BUDGET + 1):
                action = engine.suggest_experiment()
                readings = actual[action] + noise[action, counts[action]]
                counts[action] += 1
                engine.observe(action, readings)
                report = engine.report(BUDGET)
                predictive = np.einsum('h,hat->at', engine.posterior, test_predictions)
                rmse = float(np.sqrt(np.mean((predictive - expected) ** 2)))
                rows.append(dict(world=index, policy=policy, step=step, truth=truth[0], predicted=report['leading_mechanism'],
                                 confidence=report['confidence'], correct=report['leading_mechanism'] == truth[0], rmse_kelvin=rmse,
                                 action=action, readings=json.dumps(readings.tolist())))
                reports[index, policy].append(report)
    return rows, reports


def sequential_decisions(rows, threshold, policy, worlds):
    selected = []
    for world in range(worlds):
        history = [r for r in rows if r['world'] == world and r['policy'] == policy]
        resolved = next((r for r in history if r['confidence'] >= threshold), None)
        selected.append(resolved)
    return selected


def calibrate(rows, policy):
    # Freeze thresholds before seeing test data; this empirical procedure does
    # not guarantee future accuracy or bound distribution shift.
    for threshold in (.9, .95, .98, .99, .995, .999):
        decisions = [r for r in sequential_decisions(rows, threshold, policy, CALIBRATION_WORLDS) if r is not None]
        if len(decisions) >= 24 and sum(r['correct'] for r in decisions) / len(decisions) >= .9:
            return threshold
    return 1.01


def main():
    rng = np.random.default_rng(SEED)
    models = model_library()
    actions = np.stack([rng.choice((0., 25., 60., 100.), size=(64, 8)),
                        rng.choice((0., 1.), size=(64, 8))], axis=-1)
    test_actions = np.stack([rng.uniform(0, 100, size=(12, 8)), rng.uniform(0, 1, size=(12, 8))], axis=-1)
    predictions = simulate(models, actions)
    test_predictions = simulate(models, test_actions)
    calibration = [random_world(rng, mechanism) for mechanism in MECHANISMS for _ in range(CALIBRATION_WORLDS // 4)]
    tests = [random_world(rng, mechanism) for mechanism in MECHANISMS for _ in range(TEST_WORLDS // 4)]
    policies = ('parameter_information', 'confirmation')
    calibration_rows, _ = run_worlds(calibration, policies, rng, models, actions, predictions, test_actions, test_predictions)
    thresholds = {policy: calibrate(calibration_rows, policy) for policy in policies}
    test_rows, test_reports = run_worlds(tests, policies, rng, models, actions, predictions, test_actions, test_predictions)
    summary = dict(seed=SEED, calibration_worlds=CALIBRATION_WORLDS, heldout_worlds=TEST_WORLDS,
                   hypotheses=len(models), possible_actions=len(actions), readings_per_run=READINGS,
                   budget=BUDGET, sensor_sigma_kelvin=SIGMA, policies={})
    for policy in policies:
        threshold = thresholds[policy]
        calibrated = [r for r in sequential_decisions(calibration_rows, threshold, policy, CALIBRATION_WORLDS) if r is not None]
        decisions = sequential_decisions(test_rows, threshold, policy, TEST_WORLDS)
        confirmed = [r for r in decisions if r is not None]
        final = [r for r in test_rows if r['policy'] == policy and r['step'] == BUDGET]
        summary['policies'][policy] = dict(threshold=threshold, calibration_confirmed=len(calibrated),
            calibration_correct=sum(r['correct'] for r in calibrated), forced_correct=sum(r['correct'] for r in final),
            confirmed=len(confirmed), confirmed_correct=sum(r['correct'] for r in confirmed),
            inconclusive=TEST_WORLDS - len(confirmed),
            mean_runs=float(np.mean([r['step'] if r is not None else BUDGET for r in decisions])),
            final_rmse_kelvin=float(np.mean([r['rmse_kelvin'] for r in final])),
            by_runs={step: sum(r['correct'] for r in test_rows if r['policy'] == policy and r['step'] == step) for step in range(1, BUDGET + 1)})
    # Save reusable example reports, including an uncertain intermediate world.
    threshold = thresholds['confirmation']
    examples = []
    for world in range(TEST_WORLDS):
        history = [r for r in test_rows if r['policy'] == 'confirmation' and r['world'] == world]
        for step, row in enumerate(history, start=1):
            candidate = dict(test_reports[world, 'confirmation'][step - 1])
            if 2 <= step < BUDGET and candidate['confidence'] < threshold and len(examples) < 3:
                candidate['confidence_threshold'] = threshold
                candidate['status'] = 'needs_experiment'
                examples.append(candidate)
                break
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment023-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    for filename, rows in (('calibration.csv', calibration_rows), ('heldout.csv', test_rows)):
        with (folder / filename).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    (folder / 'example_reports.json').write_text(json.dumps(examples, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
