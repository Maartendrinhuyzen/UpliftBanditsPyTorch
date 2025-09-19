# optimize.py
"""
Modular Optuna search for MABTrainer/MABAgent.
- No Dataiku imports. Works locally and inside DSS.
- Exposes helpers to run from DataFrames or from CSV paths.
- Single-objective: **minimize validation loss** with pruning.
- Uses TPE sampler + MedianPruner by default.

Typical usage:
    from optimize import SearchConfig, run_study_from_paths
    cfg = SearchConfig(preset_name="ZICEVIB", seed=1, n_trials=50,
                       db_url="sqlite:////tmp/mab_ZICEVIB_search.db")
    study = run_study_from_paths(cfg, arms_csv="arms.csv", data_csv="data.csv")

Or in a Dataiku recipe after loading DataFrames:
    study = run_study_from_dfs(cfg, arms_df=arms_df, data_df=data_df)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Callable, Any, Iterable

import optuna
from optuna.trial import TrialState
import pandas as pd

# Project imports
from upliftbandit_ols.models.cmab import MABAgent, MABTrainer
from upliftbandit_ols.utils.experiment_helpers import prepare_arms, prepare_dataset
from upliftbandit_ols.utils.config import PRESETS


# Columns to drop from context before building datasets
DROP_COLS = [
    "Reward",
    "AnaPropensity_Val",
    "AnaAssignedNba_Str",
    "SegmentMembership",
    "AnaDecision_Draw",
    "AnaDecision_Dttm",
    "Order_Date",
    "AnaModelVersion_Cd",
    "AnaControlGroup_Ind",
    "AnaDecisionId_Cd",
    "decision_date",
    "DateSegmentMembership",
]


@dataclass
class SearchConfig:
    # Required
    preset_name: str

    # General
    seed: int = 1
    n_trials: int = 50
    db_url: Optional[str] = None  # e.g., "sqlite:////tmp/mab_<preset>_search.db"

    # Dataset sampling / split for one-time preprocessing
    arms_frac: float = 1.0
    data_frac: float = 1.0
    train_split: float = 0.875

    # Search spaces
    batch_sizes: Iterable[int] = field(default_factory=lambda: [32, 64, 128])
    pretrain_epochs_range: tuple[int, int] = (2, 10)
    hidden_dims: Iterable[int] = field(default_factory=lambda: [64, 128, 256, 1024, 2048])
    z_dims: Iterable[int] = field(default_factory=lambda: [16, 32, 64])
    head_dims: Iterable[int] = field(default_factory=lambda: [16, 32, 64])

    # Log-uniform ranges (lo, hi)
    lr_log_range: tuple[float, float] = (1e-4, 1e-2)
    beta_log_range: tuple[float, float] = (1e-3, 1.0)
    w_kl_log_range: tuple[float, float] = (1e-4, 1e-2)
    w_ortho_log_range: tuple[float, float] = (0.03, 1.0)
    w_zi_log_range: tuple[float, float] = (0.03, 10.0)
    w_t_log_range: tuple[float, float] = (0.03, 10.0)
    w_reg_log_range: tuple[float, float] = (0.03, 10.0)

    # Factories to override defaults if desired
    sampler_factory: Optional[Callable[[], optuna.samplers.BaseSampler]] = None
    pruner_factory: Optional[Callable[[], optuna.pruners.BasePruner]] = None

    # Study name & direction (single objective)
    study_name: Optional[str] = None  # default: "mab_<preset>_search_loss_min"
    direction: str = "minimize"  # we minimize validation loss


# ---------- Utilities ----------


def _add_arms_to_trainer(trainer: MABTrainer, arms_df: pd.DataFrame) -> None:
    for _, row in arms_df.iterrows():
        trainer.add_arm(
            arm_features=row.drop(["nba_segment_id", "marketing_segment_id"]),
            action_name=row["nba_segment_name"],
            segment_name=row["marketing_segment_id"],
        )


def _build_datasets_once(
    preset_name: str,
    arms_df: pd.DataFrame,
    data_df: pd.DataFrame,
    seed: int,
    train_split: float,
):
    """Build train/valid once using a lightweight trainer for preprocessing only."""
    preset_trainer = PRESETS[preset_name].get("trainer", {})
    builder_trainer = MABTrainer(
        seed=seed,
        batch_size=64,  # irrelevant for dataset building
        pretrain_epochs=1,  # irrelevant here
        mlflow_name=f"builder_{preset_name}",
        train_split=train_split,
        **preset_trainer,
    )
    _add_arms_to_trainer(builder_trainer, arms_df)

    res = builder_trainer.preprocess(
        context=data_df.drop(columns=DROP_COLS),
        reward=data_df["Reward"],
        action_name=data_df["AnaAssignedNba_Str"],
        propensity=data_df["AnaPropensity_Val"],
        segment_name=data_df["DateSegmentMembership"],
        T=data_df["AnaControlGroup_Ind"],
    )
    if isinstance(res, tuple) and len(res) == 2:
        train_set, valid_set = res
    elif isinstance(res, tuple) and len(res) == 3:
        train_set, _, valid_set = res
    else:
        raise RuntimeError("Unexpected preprocess return format.")
    return train_set, valid_set


def _infer_input_dim_from_dataset(train_set) -> int:
    """Compute input_dim = context_dim + action_dim from a single sample."""
    sample = next(iter(train_set))
    context = sample[0]
    actions = sample[1]
    ctx_dim = context.shape[-1] if getattr(context, "dim", lambda: 1)() > 1 else context.shape[0]
    act_dim = actions.shape[-1] if getattr(actions, "dim", lambda: 1)() >= 1 else 0
    return int(ctx_dim + act_dim)


# ---------- Objective factory & runners ----------


def make_objective(
    cfg: SearchConfig,
    arms_df: pd.DataFrame,
    train_set,
    valid_set,
    inferred_input_dim: int,
) -> Callable[[optuna.Trial], float]:
    """Create an Optuna objective that closes over prebuilt datasets and config.
    Returns a **scalar validation loss** to MINIMIZE.
    """
    preset = PRESETS[cfg.preset_name]
    preset_bandit = preset.get("bandit", {})
    preset_trainer = preset.get("trainer", {})

    def objective(trial: optuna.Trial) -> float:
        # Trainer search space
        trainer_params = {
            "seed": cfg.seed,
            "batch_size": trial.suggest_categorical("batch_size", list(cfg.batch_sizes)),
            "pretrain_epochs": trial.suggest_int(
                "pretrain_epochs", cfg.pretrain_epochs_range[0], cfg.pretrain_epochs_range[1]
            ),
            "mlflow_name": f"optuna_{cfg.preset_name}",
            **preset_trainer,
        }

        trainer = MABTrainer(**trainer_params)
        _add_arms_to_trainer(trainer, arms_df)

        # Agent search space
        agent_params = {
            "input_dim": inferred_input_dim,
            "hidden_dim": trial.suggest_categorical("hidden_dim", list(cfg.hidden_dims)),
            "lr": trial.suggest_float("lr", cfg.lr_log_range[0], cfg.lr_log_range[1], log=True),
            "epsilon": 0.0,
            "num_layers": trial.suggest_int("num_layers", 1, 5),
            "l1": 0.0,
            "l2": 0.0,
            **preset_bandit,
        }

        model_name = preset_bandit.get("model", "")
        if model_name in ("CEVIBNet", "ZICEVIBNet"):
            agent_params.update(
                {
                    "z_dim": trial.suggest_categorical("z_dim", list(cfg.z_dims)),
                    "beta": trial.suggest_float("beta", *cfg.beta_log_range, log=True),
                    "head_dim": trial.suggest_categorical("head_dim", list(cfg.head_dims)),
                    "w_kl": trial.suggest_float("w_kl", *cfg.w_kl_log_range, log=True),
                    "w_ortho": trial.suggest_float("w_ortho", *cfg.w_ortho_log_range, log=True),
                    "w_t": trial.suggest_float("w_t", *cfg.w_t_log_range, log=True),
                    "w_reg": trial.suggest_float("w_reg", *cfg.w_reg_log_range, log=True),
                }
            )
            if model_name == "ZICEVIBNet":
                agent_params.update(
                    {
                        "w_zi": trial.suggest_float("w_zi", *cfg.w_zi_log_range, log=True),
                    }
                )

        agent = MABAgent(**agent_params)

        # Train with pruning support inside trainer (report/should_prune)
        # We are minimizing validation loss.
        res = trainer.train_optuna(
            trial=trial,
            agent=agent,
            train_set=train_set,
            valid_set=valid_set,
            max_epochs=trainer_params["pretrain_epochs"],
        )

        # Accept either (reward, val_loss) or a single loss scalar
        if isinstance(res, tuple) and len(res) == 2:
            _, val_loss_at_best = res
            loss = float(val_loss_at_best)
        else:
            # If trainer returned a scalar, assume it's already the loss
            try:
                loss = float(res)
            except Exception:
                # Fallback: try to read a loss attribute from trainer
                loss = float(
                    getattr(
                        trainer, "best_val_loss", getattr(trainer, "last_val_loss", float("inf"))
                    )
                )

        return loss

    return objective


def _make_study(cfg: SearchConfig) -> optuna.Study:
    # Defaults: TPE + MedianPruner for single-objective loss minimization
    sampler = (
        cfg.sampler_factory() if cfg.sampler_factory else optuna.samplers.TPESampler(seed=cfg.seed)
    )
    pruner = (
        cfg.pruner_factory()
        if cfg.pruner_factory
        else optuna.pruners.MedianPruner(n_warmup_steps=1)
    )

    study_name = cfg.study_name or f"mab_{cfg.preset_name}_search_loss_min"
    study = optuna.create_study(
        study_name=study_name,
        direction=cfg.direction,  # "minimize"
        storage=cfg.db_url,
        load_if_exists=True if cfg.db_url else False,
        sampler=sampler,
        pruner=pruner,
    )
    return study


def run_study_from_dfs(
    cfg: SearchConfig,
    *,
    arms_df: pd.DataFrame,
    data_df: pd.DataFrame,
) -> optuna.Study:
    """Run study using in-memory DataFrames (works locally and in DSS)."""
    # Sample/prepare once
    arms_df_prep = prepare_arms(arms_df, frac=cfg.arms_frac, seed=cfg.seed)
    data_df_prep = prepare_dataset(data_df, frac=cfg.data_frac, seed=cfg.seed)

    train_set, valid_set = _build_datasets_once(
        cfg.preset_name, arms_df_prep, data_df_prep, cfg.seed, cfg.train_split
    )
    inferred_input_dim = _infer_input_dim_from_dataset(train_set)

    # Build study & objective
    study = _make_study(cfg)
    objective = make_objective(cfg, arms_df_prep, train_set, valid_set, inferred_input_dim)

    # Optimize
    study.optimize(objective, n_trials=cfg.n_trials, timeout=None)
    _print_summary(study)
    return study


def run_study_from_paths(
    cfg: SearchConfig,
    *,
    arms_csv: str,
    data_csv: str,
) -> optuna.Study:
    """Run study by loading CSV files (simple local runner)."""
    arms_df = pd.read_csv(arms_csv)
    data_df = pd.read_csv(data_csv)
    return run_study_from_dfs(cfg, arms_df=arms_df, data_df=data_df)


def _print_summary(study: optuna.Study) -> None:
    pruned = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
    complete = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

    print("\n=== Study statistics (single-objective: minimize loss) ===")
    print("  Finished trials:", len(study.trials))
    print("  Pruned trials:  ", len(pruned))
    print("  Complete trials:", len(complete))

    print("\n=== Best Trial (lowest loss) ===")
    print("  Value (loss):", study.best_value)
    print("  Params:")
    for k, v in study.best_trial.params.items():
        print(f"    {k}: {v}")
