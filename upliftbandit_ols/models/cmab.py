import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import math
import pandas as pd
from typing import Iterator, Tuple, List
import random
import numpy as np

# Own packages
from upliftbandit_ols.utils.off_policy import OffPolicyEstimator
from upliftbandit_ols.utils.agent import MABAgent, Arms
from upliftbandit_ols.utils.metrics import Metrics, MlflowLogger
from upliftbandit_ols.utils.preprocess import Preprocessor
from upliftbandit_ols.utils.logger import Logger
from upliftbandit_ols.utils.model import RewardOutput, CausalPFNRewardModel, ZICausalPFNRewardModel
from upliftbandit_ols.utils.dataset import BaseMABDataset, DatasetBuilder

import time
import optuna


class BaseTrainer:
    def __init__(self, n_samples, seed, batch_size, train_split, embedding_model, run_baseline):
        self.seed = seed
        self.set_seed(seed)
        self.cost = []
        # self.mab.metrics = Metrics()
        # configurations
        self.n_samples = n_samples
        self.batch_size = batch_size
        self.train_split = train_split
        self.embedding_model = embedding_model
        self.run_baseline = run_baseline
        self.preprocessor = Preprocessor(embedding_model)
        self.arms = Arms(self.preprocessor)
        self.patience_counter = 0

    def add_arm(
        self,
        arm_features: pd.Series,
        action_name: str,
        segment_name: str = "base",
    ):
        self.arms._add_arm(arm_features, action_name, segment_name)

    def set_seed(self, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _set_mode(self, mode):
        if mode == "train":
            self.mab.reward_model.train()
            self.op_estimator.train()
        elif mode == "eval":
            self.mab.reward_model.eval()
            self.op_estimator.eval()

    def _log_metrics(self, epoch: int, train_step: int):
        self.logger.info(
            # f"Epoch {epoch+1}, Step {train_step}: trainloss = {self.mab.metrics.get('loss'):.4f}, Avg Reward = {self.mab.metrics.get('dhlv_reward', 'average'):.2f}, Avg Random Policy Reward = {self.mab.metrics.get('random_dhlv_reward', 'average'):.2f}, Avg Random Reward = {self.mab.metrics.get('random_reward_summed', 'average'):.2f}"
            f"Epoch {epoch+1}, Step {train_step}: trainloss = {self.mab.metrics.get('loss'):.4f}, raw loss = {self.mab.metrics.get('raw_loss'):.4f}"
        )
        # mlflow.log_metric(f"train_loss", loss, step=train_step)
        self.mlflow.log_metrics(self.mab.metrics, step=train_step, prefix=f"train_")

    def save(self, save_dir: str, model_name: str):
        """Saves the model with a timestamped filename."""
        self.mab.reward_model.save(save_dir, model_name)

    def preprocess(
        self,
        context: pd.DataFrame,
        reward: pd.Series,
        action_name: pd.Series,
        propensity: pd.Series,
        segment_name: pd.Series,
        T: pd.Series,
    ):
        builder = DatasetBuilder()
        return builder(
            context,
            self.preprocessor,
            reward,
            action_name,
            propensity,
            segment_name,
            T,
            self.arms,
            train_ratio=self.train_split,
            **self.kwargs,
        )

    def early_stopping_check(self, val_loss, best_val_loss, patience=2):
        stop_training = False

        if val_loss < best_val_loss:
            best_val_loss = val_loss
        else:
            self.patience_counter += 1
            if self.patience_counter >= patience:
                stop_training = True
                if self.logger:
                    self.logger.info(
                        f"Early stopping triggered. Patience exceeded with val_loss {val_loss:.6f}."
                    )

        return stop_training, best_val_loss

    def aggregate_reward_outputs(self, outputs: List[RewardOutput]) -> RewardOutput:
        """
        Aggregates a list of RewardOutput objects into a single RewardOutput
        where each field is concatenated into a single batch dimension.
        """

        def concat_or_none(attr):
            tensors = [getattr(o, attr) for o in outputs if getattr(o, attr) is not None]
            return torch.cat(tensors, dim=0) if tensors else None

        return RewardOutput(
            reward=torch.cat([o.reward for o in outputs], dim=0),
            prob=concat_or_none("prob"),
            mu=concat_or_none("mu"),
            y1=concat_or_none("y1"),
            y0=concat_or_none("y0"),
            eps=concat_or_none("eps"),
            t_pred=concat_or_none("t_pred"),
            kl=concat_or_none("kl"),
        )


class MABTrainer(BaseTrainer):
    def __init__(
        self,
        logger: Logger = Logger(),
        log_progress: int = 7500,
        off_policy_method: str = "ips",
        n_samples: int = None,
        seed: int = None,
        batch_size: int = None,
        train_split: float = None,
        embedding_model: str = "",
        run_baseline: bool = False,
        pretrain_epochs: int = 3,
        **kwargs,
    ):
        super().__init__(n_samples, seed, batch_size, train_split, embedding_model, run_baseline)
        self.logger = logger
        self.log_progress = log_progress
        self.op_estimator = OffPolicyEstimator(off_policy_method)
        self.pretrain_epochs = pretrain_epochs
        self.kwargs = kwargs
        self.mlflow = MlflowLogger(self.seed, kwargs.get("mlflow_name", None))
        self.temperature = kwargs.get("temperature", None)

    def train(
        self,
        agent: MABAgent,
        train_set: BaseMABDataset,
        valid_set: BaseMABDataset,
    ):
        """Pretrains the reward model using supervised learning."""
        self.logger.info("Starting reward model pretraining ...")
        agent.preprocessor = self.preprocessor
        self.mab = agent
        train_loader = DataLoader(
            train_set,
            batch_size=self.batch_size,
            num_workers=0,
            prefetch_factor=None,
        )

        train_step = 0

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # pretrain CausalPFN if self.temperature is None
        if isinstance(self.mab.reward_model.model, (CausalPFNRewardModel, ZICausalPFNRewardModel)):
            if isinstance(self.mab.reward_model.model, ZICausalPFNRewardModel):
                ctx_list, act_list, y_list, _, t_list = zip(*train_set.non_zero_samples)
            else:
                ctx_list, act_list, y_list, _, t_list = zip(*train_set.samples)
            X = torch.cat([torch.stack(ctx_list), torch.stack(act_list)], dim=1)
            Y = torch.cat(y_list).view(-1)
            T = torch.cat(t_list).view(-1)

            # if self.temperature is not None, calibrate temperature
            self.temperature = self.mab.reward_model.model.fit(
                X, Y, T, temperature=self.temperature
            )
            self.mlflow.log_params({"temperature": self.temperature})
            self.logger.info(f"temperature: {self.temperature}")

        for epoch in range(self.pretrain_epochs):
            self.mab.metrics.reset()
            self.mab.log.reset()

            for batch in train_loader:
                if isinstance(self.mab.reward_model.model, CausalPFNRewardModel):
                    break
                context = batch[0].to(self.device)
                actions = batch[1].to(self.device)
                reward = batch[2].to(self.device)
                logged_prob = batch[3].to(self.device)
                t = batch[4].to(self.device)
                if self.mab.causal:
                    reward = batch[5].to(self.device)

                # set mode to train
                self._set_mode("train")

                # predict for one batch and correct the rewards using off-policy estimation
                pred = self.mab.predict(context, actions)

                corrected_reward = self.op_estimator(
                    reward=reward,
                    q_logged=pred,
                    logged_prob=logged_prob,
                )
                # update the bandit
                loss = self.mab.update(pred, corrected_reward, t=t)
                self.mab.metrics.update(loss=float(loss))

                # Also log the raw loss (without OP correction)
                raw_loss = self.mab.loss_fn(pred, reward, model=self.mab.reward_model, t=t)
                self.mab.metrics.update(raw_loss=float(raw_loss))

                # log metrics in mlflow
                if train_step % self.log_progress == 0:
                    self._log_metrics(epoch, train_step)

                train_step += 1

            # evaluate validation set after every epoch
            self._validate(valid_set, epoch + 1)
            self.logger.info(f"Epoch {epoch+1}")
            val_loss = self.mab.metrics.get("valid_loss")
            if not isinstance(self.mab.reward_model.model, CausalPFNRewardModel):
                self.mab.scheduler.step(val_loss)
                print("lr: ", self.mab.optimizer.param_groups[0]["lr"])
                self.mab.metrics.update(lr=self.mab.optimizer.param_groups[0]["lr"])

        # Save the pretrained model
        self.logger.info("Pretraining complete! Reward model is now ready for policy training.")

    def train_optuna(
        self,
        trial,
        agent,
        train_set,
        valid_set,
        max_epochs: int | None = None,
    ):
        """
        Single-objective Optuna training: **minimize validation loss**.
        - Reports val_loss each epoch via trial.report(...)
        - Prunes trials via trial.should_prune() based on val_loss
        - Returns the **best (lowest) validation loss** seen during training
        """
        import optuna
        import torch
        from torch.utils.data import DataLoader

        self.logger.info("Starting reward model pretraining (Optuna, minimize val_loss) ...")
        agent.preprocessor = self.preprocessor
        self.mab = agent

        # DataLoader: stay single-process by default; disable prefetch when workers=0
        num_workers = getattr(self, "num_workers", 0)
        loader_kwargs = dict(batch_size=self.batch_size, num_workers=num_workers)
        if num_workers == 0:
            loader_kwargs["prefetch_factor"] = None

        train_loader = DataLoader(train_set, **loader_kwargs)
        train_step = 0

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        epochs = int(max_epochs if max_epochs is not None else self.pretrain_epochs)
        best_val_loss = float("inf")

        # pretrain CausalPFN if self.temperature is None
        if isinstance(self.mab.reward_model.model, (CausalPFNRewardModel, ZICausalPFNRewardModel)):
            if isinstance(self.mab.reward_model.model, ZICausalPFNRewardModel):
                ctx_list, act_list, y_list, _, t_list = zip(*train_set.non_zero_samples)
            else:
                ctx_list, act_list, y_list, _, t_list = zip(*train_set.samples)
            X = torch.cat([torch.stack(ctx_list), torch.stack(act_list)], dim=1)
            Y = torch.cat(y_list).view(-1)
            T = torch.cat(t_list).view(-1)

            # if self.temperature is not None, calibrate temperature
            self.temperature = self.mab.reward_model.model.fit(
                X, Y, T, temperature=self.temperature
            )
            self.mlflow.log_params({"temperature": self.temperature})
            self.logger.info(f"temperature: {self.temperature}")

        for epoch in range(epochs):
            # ---- training loop ----
            self.mab.metrics.reset()
            self.mab.log.reset()

            for batch in train_loader:
                context = batch[0].to(self.device)
                actions = batch[1].to(self.device)
                reward = batch[2].to(self.device)
                logged_prob = batch[3].to(self.device)
                t = batch[4].to(self.device)
                if getattr(self.mab, "causal", False):
                    reward = batch[5].to(self.device)

                self._set_mode("train")
                pred = self.mab.predict(context, actions)

                corrected_reward = self.op_estimator(
                    reward=reward, q_logged=pred, logged_prob=logged_prob
                )
                loss = self.mab.update(pred, corrected_reward, t=t)
                self.mab.metrics.update(loss=loss)

                # Optional: track raw supervised loss
                raw_loss = self.mab.loss_fn(pred, reward, model=self.mab.reward_model, t=t)
                self.mab.metrics.update(raw_loss=raw_loss)

                if train_step % self.log_progress == 0:
                    self._log_metrics(epoch, train_step)
                train_step += 1

            # ---- validation ----
            self._validate(valid_set, epoch + 1)
            val_loss = self.mab.metrics.get("valid_loss")
            val_loss_num = float(val_loss.item()) if hasattr(val_loss, "item") else float(val_loss)

            # Step LR scheduler on validation loss (if available)
            if hasattr(self.mab, "scheduler"):
                self.mab.scheduler.step(val_loss_num)
                if hasattr(self.mab, "optimizer"):
                    self.mab.metrics.update(lr=self.mab.optimizer.param_groups[0]["lr"])

            # ---- Optuna: report & prune on *validation loss* ----
            trial.report(val_loss_num, step=epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

            # Track best (lowest) validation loss
            if val_loss_num < best_val_loss:
                best_val_loss = val_loss_num

            self.logger.info(
                f"[Optuna] Epoch {epoch+1}/{epochs} | val_loss={val_loss_num:.6f} best_val_loss={best_val_loss:.6f}"
            )

        self.logger.info("Optuna pretraining complete (minimize val_loss).")
        return best_val_loss

    def _validate_batch(self, valid_dataset: Iterator[BaseMABDataset], test_prefix=""):
        # take next validation sample and validate
        counter = 0
        for context, actions, reward, logged_prob, served_index, t in valid_dataset:
            """Evaluates the reward model on a single sample."""
            self._set_mode("eval")
            with torch.no_grad():
                self.mab.metrics.update(random_reward_summed=reward.item() * 7500)
                # Let the bandit use its policy to make a choice for a sample
                chosen_index, scores = self.mab.make_choice(context, actions)
                self.mab.log.update(valid_scores=scores[served_index])
                self.mab.log.update(valid_reward=reward.item())
                self.mab.log.update(T=t.item())
                # if it is on-policy, calculate the cost
                if chosen_index == served_index:
                    self.mab.metrics.update(dhlv_reward=reward.item() * 7500)

                counter += 1
                if counter % 10_000 == 0:
                    self.get_validation_loss()
                    self.mlflow.log_metrics(
                        self.mab.metrics, step=counter, prefix=f"{test_prefix}live_"
                    )

    def get_validation_loss(self) -> None:
        reward_outputs = self.aggregate_reward_outputs(self.mab.log.get("valid_scores", "all"))
        valid_loss = self.mab.loss_fn(
            reward_outputs,
            torch.Tensor(self.mab.log.get("valid_reward", "all")),
            model=self.mab.reward_model,
            t=torch.Tensor(self.mab.log.get("T", "all")),
        )
        self.mab.metrics.update(valid_loss=valid_loss)
        self.mab.log.reset()

    def _validate_full_cate(
        self, valid_set: BaseMABDataset, epoch: int, max_flat_batch: int = 8192
    ):
        """
        Fast validation for PFN-based models:
        - Flattens all (context, valid_arms) into one big matrix
        - Runs PFN CATE estimation in a few big batches
        - (If ZI) runs the classification head in torch batches and multiplies by CATE
        - Reconstructs per-sample predictions
        - Makes a policy choice (argmax) and logs match metrics
        - Computes validation loss via existing get_validation_loss() on the SERVED arm
        """
        import numpy as np
        import torch

        self._set_mode("eval")
        self.mab.metrics.reset()
        self.mab.log.reset()

        # Collect per-sample data
        reward_list = []
        served_idx_ls = []
        t_list = []
        flat_blocks = []  # each item is torch [K_i, d_ctx+d_act]
        K_list = []  # number of arms per sample

        for context, actions, reward, logged_prob, served_index, t in iter(valid_set):
            # Skip weird/empty samples defensively
            if actions is None or actions.shape[0] == 0:
                continue

            reward_list.append(reward.item() if hasattr(reward, "item") else float(reward))
            sidx = served_index if isinstance(served_index, int) else int(served_index)
            served_idx_ls.append(sidx)
            t_list.append(t.item() if hasattr(t, "item") else float(t))

            # build flat block for CATE inputs: [K_i, d_ctx+d_act]
            repeated_context = context.unsqueeze(0).repeat(actions.shape[0], 1)
            flat_blocks.append(torch.cat([repeated_context, actions], dim=1))
            K_list.append(actions.shape[0])

        if not flat_blocks:
            # nothing to validate
            self.mab.metrics.update(valid_loss=torch.tensor(0.0, device=self.device))
            self.mlflow.log_metrics(self.mab.metrics, step=epoch, prefix="valid_")
            return

        # Concatenate all inputs -> numpy for PFN
        flat_inputs = torch.cat(flat_blocks, dim=0).cpu().numpy()  # [sum K_i, d_total]

        # --- 1) PFN: estimate CATE over the whole flattened matrix (chunked) ---
        pfn = getattr(self.mab.reward_model, "model", None)
        if pfn is None:
            raise RuntimeError("Reward model missing .model for PFN validation path.")

        # Prefer a model-level estimate_cate API; else fall back to estimator
        def _estimate_cate_numpy(x_np):
            if hasattr(pfn, "estimate_cate"):
                # You can pass batch_size to control inner PFN chunking (e.g., 4096)
                return pfn.estimate_cate(x_np)
            if hasattr(pfn, "estimator") and hasattr(pfn.estimator, "estimate_cate"):
                return pfn.estimator.estimate_cate(x_np)
            raise RuntimeError("No estimate_cate found on PFN model or its estimator")

        cate_all = []
        start = 0
        while start < flat_inputs.shape[0]:
            end = min(start + max_flat_batch, flat_inputs.shape[0])
            cate_all.append(_estimate_cate_numpy(flat_inputs[start:end]))  # [B] or [B,1]
            start = end
        cate_all = np.concatenate(cate_all, axis=0).reshape(-1, 1)  # [sum K_i, 1]
        cate_all_t = torch.from_numpy(cate_all).to(self.device)  # torch [sum K_i,1]

        # --- 2) If ZI model: run head in torch (big batches), multiply by CATE; capture prob too ---
        is_zi = isinstance(pfn, ZICausalPFNRewardModel)
        if is_zi:
            flat_inputs_t = torch.from_numpy(flat_inputs).to(self.device)  # [sum K_i, d_total]

            probs_all = []
            with torch.no_grad():
                pfn.eval()
                for s in range(0, flat_inputs_t.shape[0], max_flat_batch):
                    xb = flat_inputs_t[s : s + max_flat_batch]
                    shared = pfn.shared(xb)
                    pb = pfn.classification_head(shared)  # [B,1]
                    probs_all.append(pb)
            probs_all_t = torch.cat(probs_all, dim=0)  # [sum K_i,1]

            flat_reward_pred = probs_all_t * cate_all_t  # [sum K_i,1]
        else:
            probs_all_t = None
            flat_reward_pred = cate_all_t  # [sum K_i,1]

        # Free big temp to save memory
        del flat_inputs

        # --- 3) Reconstruct per-sample, make a policy choice, log metrics + served loss tensors ---
        offset = 0
        for i, K in enumerate(K_list):
            if K == 0:
                continue

            pred_slice = flat_reward_pred[offset : offset + K]  # [K,1]
            if is_zi:
                prob_slice = probs_all_t[offset : offset + K]  # [K,1]
            offset += K

            served_idx = served_idx_ls[i]
            # policy choice: argmax over predicted reward per arm
            chosen_idx = int(torch.argmax(pred_slice).item())

            # (Optional) you can log chosen predicted reward/prob if you want:
            # chosen_pred = pred_slice[chosen_idx : chosen_idx + 1]             # [1,1]
            # chosen_prob = prob_slice[chosen_idx : chosen_idx + 1] if is_zi else None

            # policy match bookkeeping
            self.mab.metrics.update(policy_match=1.0 if chosen_idx == served_idx else 0.0)

            # If policy would pick the served arm, count its observed reward like the old path
            if chosen_idx == served_idx:
                self.mab.metrics.update(dhlv_reward=reward_list[i] * 7500)

            # --- SERVED arm logging for loss (keep as-is so get_validation_loss works) ---
            served_pred = pred_slice[served_idx : served_idx + 1]  # [1,1]
            served_prob = prob_slice[served_idx : served_idx + 1] if is_zi else None
            ro = RewardOutput(reward=served_pred, prob=served_prob)

            self.mab.log.update(valid_scores=ro)
            self.mab.log.update(valid_reward=reward_list[i])
            self.mab.log.update(T=t_list[i])

            # keep your existing side metric
            self.mab.metrics.update(random_reward_summed=reward_list[i] * 7500)

        # --- 4) Compute the aggregated validation loss as usual and log ---
        self.get_validation_loss()
        self.mlflow.log_metrics(self.mab.metrics, step=epoch, prefix="valid_")
        self.logger.info(
            f"Step {epoch}: Valid Loss = {self.mab.metrics.get('valid_loss', 'average'):.4f}, "
            f"Avg Reward = {self.mab.metrics.get('dhlv_reward', 'average'):.2f}, "
            f"Policy match = {self.mab.metrics.get('policy_match', 'average'):.3f}, "
            f"Avg Random Reward = {self.mab.metrics.get('random_reward_summed', 'average'):.2f}"
        )

    # Replace your existing _validate with a dispatcher:
    def _validate(self, valid_set: BaseMABDataset, epoch: int):
        # If PFN-based model, use the fast full-batch CATE path; else keep original behavior.
        is_pfn = isinstance(
            getattr(self.mab.reward_model, "model", None),
            (CausalPFNRewardModel, ZICausalPFNRewardModel),
        )
        if is_pfn:
            return self._validate_full_cate(valid_set, epoch)
        else:
            # --- original per-sample path ---
            valid_dataset = iter(valid_set)
            valid_step = epoch
            self.mab.metrics.reset()
            self.mab.log.reset()
            self._validate_batch(valid_dataset)
            # self.get_validation_loss()
            self.mlflow.log_metrics(self.mab.metrics, step=epoch, prefix="valid_")
            self.logger.info(
                f"Step {valid_step}: Valid Loss = {self.mab.metrics.get('valid_loss', 'average'):.4f}, "
                f"Avg Reward = {self.mab.metrics.get('dhlv_reward', 'average'):.2f}, "
                f"Avg Random Reward = {self.mab.metrics.get('random_reward_summed', 'average'):.2f}"
            )

    def test(self, agent: MABAgent, valid_set: BaseMABDataset):
        self.mab = agent
        valid_dataset = iter(valid_set)
        self.mab.metrics.reset()
        self.mab.log.reset()
        test_step = 0
        self._validate_batch(valid_dataset, test_prefix="test_")
        # self.get_validation_loss()

        self.mlflow.log_metrics(self.mab.metrics, step=test_step, prefix="test_")
        self.logger.info(
            f"Step {test_step}: Avg Reward = {self.mab.metrics.get('dhlv_reward', 'average'):.2f}, Avg Random Policy Reward = {self.mab.metrics.get('random_dhlv_reward', 'average'):.2f}, Avg Random Reward = {self.mab.metrics.get('random_reward_summed', 'average'):.2f}"
        )
        test_step = 0
        self._validate_batch(valid_dataset, test_prefix="test_")
        # self.get_validation_loss()

        self.mlflow.log_metrics(self.mab.metrics, step=test_step, prefix="test_")
        self.logger.info(
            f"Step {test_step}: Avg Reward = {self.mab.metrics.get('dhlv_reward', 'average'):.2f}, Avg Random Policy Reward = {self.mab.metrics.get('random_dhlv_reward', 'average'):.2f}, Avg Random Reward = {self.mab.metrics.get('random_reward_summed', 'average'):.2f}"
        )
