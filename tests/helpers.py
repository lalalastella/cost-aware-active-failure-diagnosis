from pathlib import Path

from src.generator import generate_dataset
from src.scenarios import load_base_scenarios


SCENARIO_PATH = Path(__file__).parents[1] / "data" / "base_scenarios.json"


def scenarios():
    return load_base_scenarios(SCENARIO_PATH)


def records(variants: int = 2):
    return generate_dataset(scenarios(), variants_per_scenario=variants, seed=175)

