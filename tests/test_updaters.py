import math

from src.classifiers import MajorityClassifier
from src.generator import generate_dataset
from src.scenarios import load_base_scenarios
from src.updaters import BayesianOutcomeUpdater


def _records():
    return generate_dataset(load_base_scenarios("data/base_scenarios.json"), 1, 175)


def test_bayesian_updater_normalizes_and_uses_outcome():
    records = _records()
    updater = BayesianOutcomeUpdater().fit(records)
    prior = MajorityClassifier().fit(records).predict_one(records[0].incident)
    action = records[0].oracle.most_informative_action
    code = records[0].oracle.action_outcomes[action].outcome_code
    posterior = updater.update(prior, action, code)
    assert math.isclose(sum(posterior.probabilities.values()), 1.0)
    assert all(value >= 0 for value in posterior.probabilities.values())
    assert posterior.probabilities != prior.probabilities


def test_bayesian_updater_rejects_unknown_outcome():
    records = _records()
    updater = BayesianOutcomeUpdater().fit(records)
    prior = MajorityClassifier().fit(records).predict_one(records[0].incident)
    action = records[0].oracle.most_informative_action
    try:
        updater.update(prior, action, "not-a-real-code")
    except ValueError as error:
        assert "Unknown outcome code" in str(error)
    else:
        raise AssertionError("unknown outcome code should fail")
