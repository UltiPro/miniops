from pathlib import Path

import pytest

from miniops.config.model import Flavor, TrainSection, load_model_config
from miniops.core.entities import Task
from miniops.core.errors import ConfigError

VALID = """\
[model]
name = "churn"
flavor = "sklearn"
task = "binary_classification"
entrypoint = "model.py:Churn"
"""


def write_config(directory: Path, text: str) -> None:
    (directory / "model.toml").write_text(text, encoding="utf-8")


def test_a_model_config_is_read_from_the_model_directory(tmp_path: Path) -> None:
    write_config(tmp_path, VALID)

    model = load_model_config(tmp_path).model

    assert model.name == "churn"
    assert model.flavor is Flavor.SKLEARN
    assert model.task is Task.BINARY_CLASSIFICATION
    assert model.entrypoint == "model.py:Churn"


@pytest.mark.parametrize(
    ("line", "changed", "problem"),
    [
        ('name = "churn"', 'name = "Churn"', "model.name: .*Invalid model name"),
        ('name = "churn"', 'name = "nul"', "model.name: .*Windows keeps this name"),
        ('flavor = "sklearn"', 'flavor = "keras"', "model.flavor: "),
        ('task = "binary_classification"', 'task = "clustering"', "model.task: "),
        ('entrypoint = "model.py:Churn"', 'entrypoint = "model.py"', "model.entrypoint: "),
        ('entrypoint = "model.py:Churn"', 'entrypoint = "../model.py:Churn"', "model.entrypoint: "),
        ('entrypoint = "model.py:Churn"', "", "model.entrypoint: "),
        ('flavor = "sklearn"', 'flavor = "sklearn"\nframework = "sklearn"', "model.framework: "),
    ],
)
def test_a_model_config_that_is_not_valid_names_the_problem(
    tmp_path: Path, line: str, changed: str, problem: str
) -> None:
    write_config(tmp_path, VALID.replace(line, changed))

    with pytest.raises(ConfigError, match=problem):
        load_model_config(tmp_path)


def test_the_train_table_and_the_params_are_read(tmp_path: Path) -> None:
    write_config(
        tmp_path,
        VALID + '\n[train]\ndata = "data/train.parquet"\ntarget = "churned"\nseed = 7\n'
        '\n[params]\nn_estimators = 300\nclass_weight = { "0" = 1.0, "1" = 2.5 }\n',
    )

    config = load_model_config(tmp_path)

    assert config.train == TrainSection(data="data/train.parquet", target="churned", seed=7)
    assert config.params == {"n_estimators": 300, "class_weight": {"0": 1.0, "1": 2.5}}


def test_the_train_table_and_the_params_can_be_left_out(tmp_path: Path) -> None:
    write_config(tmp_path, VALID + '\n[train]\ntarget = "churned"\n')

    config = load_model_config(tmp_path)

    assert config.train == TrainSection(data=None, target="churned", seed=42)
    assert config.params == {}
    write_config(tmp_path, VALID)
    assert load_model_config(tmp_path).train is None


@pytest.mark.parametrize(
    ("tables", "problem"),
    [
        ('[train]\ntarget = "churned"\nseed = -1', "train.seed: "),
        ('[train]\ntarget = "churned"\nseed = 4294967296', "train.seed: "),
        ('[train]\ndata = "train.parquet"', "train.target: "),
        ('[train]\ntarget = ""', "train.target: "),
        ('[train]\ntarget = "churned"\ndata = ""', "train.data: "),
        ('[train]\ntarget = "churned"\nsplit = 0.2', "train.split: "),
        ("[params]\nfrom = 2026-11-22T10:00:00", "params.from"),
    ],
)
def test_a_train_table_or_params_that_are_not_valid_name_the_problem(
    tmp_path: Path, tables: str, problem: str
) -> None:
    write_config(tmp_path, f"{VALID}\n{tables}\n")

    with pytest.raises(ConfigError, match=problem):
        load_model_config(tmp_path)
