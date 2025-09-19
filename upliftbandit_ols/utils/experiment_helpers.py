import pandas as pd
import ast
import mlflow
import numpy as np
from upliftbandit_ols.models.cmab import MABAgent, MABTrainer
from upliftbandit_ols.utils.config import (
    PRESETS,
)


def prepare_arms(df: pd.DataFrame, frac: float = 1.0, seed: int = 42) -> pd.DataFrame:
    df = df.sample(frac=frac, random_state=seed).reset_index(drop=True)
    df = df.replace({np.nan: None})
    df = df[df["nba_segment_name"].notna() & df["nba_segment_id"].notna()]
    df = df[df["channel"].notna()]
    df["nba_segment_name"] = df["nba_segment_name"].astype(str)
    df = df[df["marketing_segment_id"].notna()]
    return df.sample(frac=frac, random_state=seed).reset_index(drop=True)


def prepare_dataset(df: pd.DataFrame, frac: float = 1.0, seed: int = 42) -> pd.DataFrame:
    df = df.sample(frac=frac, random_state=seed).reset_index(drop=True)
    df["SegmentMembership"] = df["SegmentMembership"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else x
    )
    df["DateSegmentMembership"] = df["DateSegmentMembership"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else x
    )
    return df


def add_arms_to_trainer(trainer, arms_df: pd.DataFrame):
    for _, row in arms_df.iterrows():
        trainer.add_arm(
            arm_features=row.drop(["nba_segment_id", "marketing_segment_id"]),
            action_name=row["nba_segment_name"],
            segment_name=row["marketing_segment_id"],
        )


def run_experiment(
    trainer, agent, train_set, valid_set, training_params: dict, model_params: dict, run_name: str
):
    with mlflow.start_run(run_name=run_name):
        trainer.mlflow.log_params(training_params)
        trainer.mlflow.log_params(model_params)
        trainer.train(agent=agent, train_set=train_set, valid_set=valid_set)
        # trainer.test(agent=agent, valid_set=valid_set)


# === Main Experiment Loop ===
def main(training_params, hyperparams_candidate, trainer, train_set, valid_set):
    seed = training_params["seed"]
    print(f"Running SEED {seed}")

    trainer.batch_size = training_params["batch_size"]

    candidate_cmab = MABAgent(**hyperparams_candidate)

    run_experiment(
        trainer,
        candidate_cmab,
        train_set,
        valid_set,
        training_params,
        hyperparams_candidate,
        run_name="candidate_run",
    )


def apply_presets(base_hyperparams: dict, preset: dict) -> dict:
    updated = base_hyperparams.copy()
    updated.update(preset.get("bandit", {}))
    return updated


def run_grid_search(
    preset_name: str,
    base_hyperparams: dict,
    bandit_grid: dict,
    trainer_grid: dict,
    training_params: dict,
    trainer: MABTrainer,
    train_set,
    valid_set,
):
    preset = PRESETS[preset_name]
    hyperparams_base = apply_presets(base_hyperparams, preset)

    from itertools import product

    # BANDIT GRID
    bandit_keys = list(bandit_grid.keys())
    bandit_values = list(bandit_grid.values())

    # TRAINER GRID
    trainer_keys = list(trainer_grid.keys())
    trainer_values = list(trainer_grid.values())

    for bandit_combo in product(*bandit_values):
        current_hyperparams = hyperparams_base.copy()
        current_hyperparams.update(dict(zip(bandit_keys, bandit_combo)))
        current_hyperparams["mlflow"] = preset_name

        for trainer_combo in product(*trainer_values):
            current_training_params = training_params.copy()
            current_training_params.update(dict(zip(trainer_keys, trainer_combo)))
            current_training_params["mlflow_name"] = preset_name

            print(
                f"Running {preset_name} with bandit={current_hyperparams} and trainer={current_training_params}"
            )
            main(current_training_params, current_hyperparams, trainer, train_set, valid_set)
