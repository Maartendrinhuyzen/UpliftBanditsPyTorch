import torch
import torch.optim as optim
import pandas as pd
from typing import Tuple
from collections import defaultdict

# AMANDA Packages
# from amandamab.utils.logger import Logger

# Own packages
from upliftbandit_ols.utils.model import RewardModelWrapper, RewardOutput
from upliftbandit_ols.utils.policies import EpsilonGreedy, Random
from upliftbandit_ols.utils.preprocess import Preprocessor
from upliftbandit_ols.utils.losses import MABLoss
from upliftbandit_ols.utils.metrics import Metrics


class Arm:
    def __init__(
        self, features: pd.Series, preprocessor: Preprocessor, action_name: str, segment_name="base"
    ):
        self.segment_name = segment_name
        self.name = action_name
        self.features = preprocessor.process_series(features)

    def __repr__(self):
        return (
            f"Arm(segment_name='{self.segment_name}', name='{self.name}' features={self.features})"
        )

    def __eq__(self, other):
        return isinstance(other, Arm) and self.name == other.name

    def __hash__(self):
        return hash(self.name)


class Arms:
    def __init__(self, preprocessor):
        self.preprocessor = preprocessor
        self.arms = []
        self.arm_lookup = {}
        self.arms_by_segment = defaultdict(set)

    def _add_arm(self, arm_features: pd.Series, action_name: str, segment_name: str = "base"):
        arm = Arm(arm_features, self.preprocessor, action_name, segment_name)
        self.arms.append(arm)
        self.arm_lookup[arm.name] = arm.features
        self.arms_by_segment[arm.segment_name].add(arm)

    def __repr__(self):
        return f"Arms(num_arms={len(self.arms)})"


class MABAgent:
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        lr: float,
        epsilon: float,
        mlflow: str = "base",
        **kwargs,
    ):
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.loss_fn = MABLoss(
            kwargs.get("loss", "mse"), kwargs.get("l1"), kwargs.get("l2"), **kwargs
        )
        self.policy = EpsilonGreedy(epsilon)
        model = kwargs.pop("model", None)  # remove from kwargs
        num_layers = kwargs.pop("num_layers", None)
        self.reward_model = RewardModelWrapper(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            model=model,
            num_layers=num_layers,
            **kwargs,
        )
        if model != "CausalPFNRewardModel":
            self.optimizer = optim.Adam(self.reward_model.parameters(), lr=self.lr)
            # Adaptive scheduler: reduce LR when validation loss plateaus
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",  # or 'max' depending on your metric
                factor=0.5,  # LR reduction factor
                patience=1,  # Number of epochs with no improvement
            )
        self.preprocessor = None  # will be updated in trainer
        self.random_policy = Random()
        self.mlflow_name = mlflow
        self.pseudo = kwargs.get("pseudo", False)
        self.causal = kwargs.get("causal", False)
        self.metrics = Metrics()
        self.log = Metrics()

    def predict(self, context: torch.Tensor, actions: torch.Tensor) -> RewardOutput:
        input_tensor = torch.cat((context, actions), dim=-1)
        pred = self.reward_model.forward(input_tensor)
        return pred

    def inference(self, context: pd.DataFrame, actions: pd.DataFrame):
        actions_preprocessed = self.preprocess.process_df(actions)
        context_preprocessed = self.preprocess.process_df(context)

        actions_tensor = torch.tensor(actions_preprocessed.values, dtype=torch.float32)
        context_tensor = torch.tensor(context_preprocessed.values, dtype=torch.float32)

        return self.make_choice(context_tensor, actions_tensor)

    def update(self, pred: torch.Tensor, corrected_reward: torch.Tensor, t: torch.Tensor) -> float:
        loss = self.loss_fn(pred, corrected_reward, model=self.reward_model, t=t)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def make_choice(self, context: torch.Tensor, actions: torch.Tensor) -> Tuple[int, RewardOutput]:
        N = actions.shape[0]
        repeated_context = context.expand(N, -1)
        pred = self.predict(repeated_context, actions)
        return self.policy(pred.reward), pred  # returns index and scores
