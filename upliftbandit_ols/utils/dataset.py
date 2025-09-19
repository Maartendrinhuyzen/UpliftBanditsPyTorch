from abc import ABC, abstractmethod
import torch
from typing import Dict, Any, Optional, List, Tuple
from torch.utils.data import Dataset
import pydantic
import random
from tqdm import tqdm
import pandas as pd
from upliftbandit_ols.utils.agent import Arms
from collections import defaultdict
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F

from upliftbandit_ols.utils.preprocess import Preprocessor
from huggingface_hub import hf_hub_download
import os
from abc import ABC, abstractmethod
from torch.utils.data import Dataset
from huggingface_hub import hf_hub_download
import torch
import os
import numpy as np
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from typing import Optional
from tqdm import tqdm


class BaseMABDataset(Dataset, ABC):
    def __init__(self, preprocessor: Preprocessor, *args, **kwargs):
        super().__init__()
        self.preprocessor = preprocessor
        self.samples = []
        self._build(*args, **kwargs)

    @abstractmethod
    def _build(self, *args, **kwargs):
        pass

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int]:
        return self.samples[idx]

    def _get_arm(self, arms, action_name):
        return arms.arm_lookup[action_name]


class ServedSampleDataset(BaseMABDataset):
    def _build(
        self,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        action_name: pd.Series,
        propensity: pd.Series,
        T: pd.Series,
        **kwargs,
    ):
        context = self.preprocessor.process_df(context)

        for i, row_tensor in tqdm(
            enumerate(context), total=len(context), desc="Building train set"
        ):
            try:
                if T.iloc[i] == 0:
                    continue
                valid_arm = self._get_arm(arms, action_name.iloc[i])
                self.samples.append(
                    [
                        row_tensor,
                        valid_arm,
                        torch.tensor([reward.iloc[i]], dtype=torch.float32),
                        torch.tensor([propensity.iloc[i]], dtype=torch.float32),
                        torch.tensor([T.iloc[i]], dtype=torch.float32),
                    ]
                )
            except:
                pass


class SampleDataset(BaseMABDataset):
    def _build(
        self,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        action_name: pd.Series,
        propensity: pd.Series,
        T: pd.Series,
        **kwargs,
    ):
        context = self.preprocessor.process_df(context)
        self.non_zero_samples = []  # store samples with non-zero reward

        for i, row_tensor in tqdm(
            enumerate(context), total=len(context), desc="Building train set"
        ):
            try:
                valid_arm = self._get_arm(arms, action_name.iloc[i])
                sample = [
                    row_tensor,
                    valid_arm,
                    torch.tensor([reward.iloc[i]], dtype=torch.float32),
                    torch.tensor([propensity.iloc[i]], dtype=torch.float32),
                    torch.tensor([T.iloc[i]], dtype=torch.float32),
                ]
                self.samples.append(sample)

                # Save separately if reward is non-zero
                if reward.iloc[i] != 0:
                    self.non_zero_samples.append(sample)
            except:
                pass


class NonZeroRewardDataset(BaseMABDataset):
    def _build(
        self,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        action_name: pd.Series,
        propensity: pd.Series,
        T: pd.Series,
        **kwargs,
    ):
        context = self.preprocessor.process_df(context)
        self.samples = []  # only keep non-zero reward samples

        for i, row_tensor in tqdm(
            enumerate(context), total=len(context), desc="Building non-zero reward train set"
        ):
            try:
                valid_arm = self._get_arm(arms, action_name.iloc[i])
                r = reward.iloc[i]

                # only save if reward is non-zero
                if r != 0:
                    sample = [
                        row_tensor,
                        valid_arm,
                        torch.tensor([r], dtype=torch.float32),
                        torch.tensor([propensity.iloc[i]], dtype=torch.float32),
                        torch.tensor([T.iloc[i]], dtype=torch.float32),
                    ]
                    self.samples.append(sample)

            except Exception as e:
                # skip problematic rows
                continue


class CevibTrain(BaseMABDataset):
    def _build(
        self,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        action_name: pd.Series,
        propensity: pd.Series,
        T: pd.Series,
        **kwargs,
    ):
        context = self.preprocessor.process_df(context)

        for i, row_tensor in tqdm(
            enumerate(context), total=len(context), desc="Building train set"
        ):
            try:
                valid_arm = self._get_arm(arms, action_name.iloc[i])
                self.samples.append(
                    [
                        row_tensor,
                        valid_arm,
                        torch.tensor([reward.iloc[i]], dtype=torch.float32),
                        torch.tensor([propensity.iloc[i]], dtype=torch.float32),
                        torch.tensor([T.iloc[i]], dtype=torch.float32),
                    ]
                )
            except:
                pass


class PFNTrainset(BaseMABDataset):
    def _build(
        self,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        action_name: pd.Series,
        propensity: pd.Series,
        T: pd.Series,
        **kwargs,
    ):
        # === 1. Preprocess context
        context_tensor = self.preprocessor.process_df(context)

        X_list = []
        T_list = []
        Y_list = []

        for i in range(len(context_tensor)):
            try:

                arm_vector = arms.arm_lookup[action_name.iloc[i]]
                x_row = torch.cat([context_tensor[i], arm_vector])
                X_list.append(x_row)
                T_list.append(T.iloc[i])
                Y_list.append(reward.iloc[i])
            except Exception as e:
                pass
        X_np = torch.stack(X_list).cpu().numpy()
        T_np = np.array(T_list, dtype=np.float32).reshape(-1)
        Y_np = np.array(Y_list, dtype=np.float32).reshape(-1)
        self.X = X_np
        self.T = T_np
        self.Y = Y_np


class CausalPFNTrainBase(BaseMABDataset, ABC):
    def __init__(
        self,
        preprocessor: Preprocessor,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        action_name: pd.Series,
        propensity: pd.Series,
        T: pd.Series,
        pfn_split: float,
        model_dir: str = "tmp",
        **kwargs,
    ):
        self.model_dir = model_dir

        # Preprocess all samples
        context_tensor = preprocessor.process_df(context)
        X_list, T_list, Y_list = [], [], []
        valid_indices = []

        for i in range(len(context_tensor)):
            try:
                arm_vec = self._get_arm(arms, action_name.iloc[i])
                x_row = torch.cat([context_tensor[i], arm_vec])
                X_list.append(x_row)
                T_list.append(T.iloc[i])
                Y_list.append(reward.iloc[i])
                valid_indices.append(i)
            except Exception:
                pass

        self.context_tensor = context_tensor
        self.valid_indices = valid_indices
        self.X_all = torch.stack(X_list).cpu().numpy()
        self.T_all = np.array(T_list, dtype=np.float32).reshape(-1)
        self.Y_all = np.array(Y_list, dtype=np.float32).reshape(-1)

        # Subset used for fitting CATE model
        n_fit = int(len(self.X_all) * pfn_split)
        if n_fit == 0:
            raise ValueError("pfn_split too small — no data to fine-tune CATE model.")

        self.cate_model = self._custom_cache_download()
        self.cate_model.fit(
            self.X_all[:n_fit],
            self.T_all[:n_fit],
            self.Y_all[:n_fit],
        )

        # Now call super to build self.samples
        super().__init__(
            preprocessor,
            arms=arms,
            reward=reward,
            T=T,
            propensity=propensity,
            action_name=action_name,
            context=context,
            **kwargs,
        )

    def _custom_cache_download(self):
        from causalpfn import CATEEstimator

        os.makedirs(self.model_dir, exist_ok=True)
        hf_hub_download(
            repo_id="vdblm/causalpfn",
            filename="causalpfn_v0.pt",
            cache_dir=self.model_dir,
        )
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        return CATEEstimator(
            device=device,
            verbose=True,
            cache_dir=os.path.abspath(self.model_dir),
            calibrate=True,
        )

    def get_trained_model(self):
        return self.cate_model

    def get_context_tensor(self):
        return self.context_tensor

    def get_valid_indices(self):
        return self.valid_indices

    def get_X_all(self):
        return self.X_all


class CausalPFNTrainDataset(CausalPFNTrainBase):
    def _build(
        self,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        action_name: pd.Series,
        propensity: pd.Series,
        T: pd.Series,
        **kwargs,
    ):
        context_tensor = self.get_context_tensor()
        valid_indices = self.get_valid_indices()
        cate_hat = self.get_trained_model().estimate_cate(self.get_X_all())

        self.samples = []
        for j, i in enumerate(valid_indices):
            try:
                if T.iloc[i] == 0:
                    continue
                self.samples.append(
                    [
                        context_tensor[i],
                        arms.arm_lookup[action_name.iloc[i]],
                        torch.tensor([reward.iloc[i]], dtype=torch.float32),
                        torch.tensor([propensity.iloc[i]], dtype=torch.float32),
                        torch.tensor([T.iloc[i]], dtype=torch.float32),
                        torch.tensor([cate_hat[j]], dtype=torch.float32),
                    ]
                )
            except Exception:
                pass


class CausalPFNValidDataset(BaseMABDataset):
    def _build(
        self,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        propensity: pd.Series,
        action_name: pd.Series,
        segment_name: pd.Series,
        T: pd.Series,
        batch_size: int = 128,
        **kwargs,
    ):
        self.batch_size = batch_size
        self.cate_model = kwargs.get("cate_model")
        context_tensor = self.preprocessor.process_df(context)
        self.samples = []

        all_inputs = []  # flattened [total_valid_arms, context + arm]
        index_map = []  # maps back to sample index and arm count
        row_info = []  # keep all other per-sample info

        for i, row_tensor in tqdm(
            enumerate(context_tensor),
            total=len(context_tensor),
            desc="Collecting validation samples",
        ):
            if T.iloc[i] == 0:
                continue
            segments = segment_name.iloc[i]
            action = action_name.iloc[i]

            valid_arm_objs = []

            for segment in segments:
                valid_arm_objs += list(arms.arms_by_segment.get(segment, []))
            valid_arm_objs = list(set(valid_arm_objs))
            if not valid_arm_objs:
                continue

            served_index = next(
                (j for j, arm in enumerate(valid_arm_objs) if arm.name == action), None
            )
            if served_index is None:
                continue

            arm_tensors = torch.stack([arm.features for arm in valid_arm_objs])
            repeated_context = row_tensor.unsqueeze(0).repeat(len(valid_arm_objs), 1)
            input_tensor = torch.cat([repeated_context, arm_tensors], dim=1)

            all_inputs.append(input_tensor)
            index_map.append(len(valid_arm_objs))
            row_info.append(
                (
                    row_tensor,
                    arm_tensors,
                    reward.iloc[i],
                    propensity.iloc[i],
                    served_index,
                    T.iloc[i],
                )
            )

        # === Concatenate all inputs into one big tensor
        all_inputs = torch.cat(all_inputs, dim=0).cpu().numpy()

        # === Run batched prediction
        with torch.no_grad():
            all_cate_preds = self.cate_model.estimate_cate(all_inputs)

        # === Unflatten predictions and reconstruct samples
        self.samples = []
        start = 0
        for j, (row_tensor, arm_tensors, reward_val, prop_val, served_index, t_val) in enumerate(
            row_info
        ):
            k = index_map[j]
            cate_slice = all_cate_preds[start : start + k]
            start += k

            self.samples.append(
                [
                    row_tensor,
                    arm_tensors,
                    torch.tensor([reward_val], dtype=torch.float32),
                    torch.tensor([prop_val], dtype=torch.float32),
                    served_index,
                    torch.tensor([t_val], dtype=torch.float32),
                    torch.tensor(cate_slice, dtype=torch.float32),
                ]
            )


class PretrainedCausalPFNDataset(BaseMABDataset):
    def _load_model_from_folder(self, folder_name: str, target_dir: str = "tmp") -> str:
        import dataiku
        import os

        folder = dataiku.Folder(folder_name, ignore_flow=True)
        file_list = folder.list_paths_in_partition()

        model_file = next((f for f in file_list if f.endswith(".pt")), None)
        if model_file is None:
            raise FileNotFoundError(f"No .pt model found in Dataiku folder '{folder_name}'")

        os.makedirs(target_dir, exist_ok=True)
        local_path = os.path.join(target_dir, os.path.basename(model_file))

        with folder.get_download_stream(model_file) as f_in:
            with open(local_path, "wb") as f_out:
                f_out.write(f_in.read())

        return local_path

    def _build(
        self,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        action_name: pd.Series,
        propensity: pd.Series,
        T: pd.Series,
        model_folder: str = "large-models",
        **kwargs,
    ):
        from causalpfn import CATEEstimator

        # === 1. Preprocess context
        context_tensor = self.preprocessor.process_df(context)

        X_list = []
        for i in range(len(context_tensor)):
            try:
                arm_vector = arms.arm_lookup[action_name.iloc[i]]
                x_row = torch.cat([context_tensor[i], arm_vector])
                X_list.append(x_row)
            except:
                pass

        # Convert X for inference
        X_np = torch.stack(X_list).cpu().numpy()

        # === 2. Load PFN model for inference
        local_model_path = self._load_model_from_folder(model_folder)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        cate_model = CATEEstimator(
            device=device, verbose=True, cache_dir=os.path.dirname(local_model_path)
        )
        cate_model.model_path = local_model_path
        cate_model.load_model()

        # === 3. CATE Inference
        cate_hat = cate_model.estimate_cate(X_np)

        # === 4. Build samples (use CATE as pseudo-reward)
        self.samples = []

        for i, row_tensor in tqdm(
            enumerate(context_tensor), total=len(context_tensor), desc="Building PFN Loaded Dataset"
        ):
            try:
                valid_arm = arms.arm_lookup[action_name.iloc[i]]
                self.samples.append(
                    [
                        row_tensor,
                        valid_arm,
                        torch.tensor([reward[i]], dtype=torch.float32),
                        torch.tensor([propensity[i]], dtype=torch.float32),
                        torch.tensor([T.iloc[i]], dtype=torch.float32),
                        torch.tensor([cate_hat[i]], dtype=torch.float32),
                    ]
                )
            except:
                pass


class ValidationSetDataset(BaseMABDataset):
    def _build(
        self,
        arms: Arms,
        context: pd.DataFrame,
        reward: pd.Series,
        propensity: pd.Series,
        action_name: pd.Series,
        segment_name: pd.Series,
        T: pd.Series,
    ):
        context = self.preprocessor.process_df(context)

        for i, row_tensor in tqdm(
            enumerate(context), total=len(context), desc="Building validation set"
        ):
            if T.iloc[i] == 0:
                continue
            segments = segment_name.iloc[i]
            action = action_name.iloc[i]

            valid_arms = []

            for segment in segments:
                valid_arms += list(arms.arms_by_segment.get(segment, []))

            valid_arms = set(valid_arms)

            if not valid_arms:
                # print("no valid arms")
                # print(action)
                # print(segments)
                # print("____")
                continue  # skip samples with no valid arms

            # Find the index of the served arm
            served_index = next((j for j, arm in enumerate(valid_arms) if arm.name == action), None)

            if served_index is None:
                continue  # skip if the action is not in the valid arms for that segment

            # Stack the feature tensors of the arms
            arm_tensors = torch.stack([arm.features for arm in valid_arms])

            self.samples.append(
                [
                    row_tensor,
                    arm_tensors,
                    torch.tensor([reward.iloc[i]], dtype=torch.float32),
                    torch.tensor([propensity.iloc[i]], dtype=torch.float32),
                    served_index,
                    torch.tensor([T.iloc[i]], dtype=torch.float32),
                ]
            )


class DatasetBuilder:
    def __call__(
        self,
        context,
        preprocessor,
        reward,
        action_name,
        propensity,
        segment_name,
        T,
        arms,
        train_ratio,
        **kwargs,
    ):
        self.train_ratio = train_ratio
        train_len = int(len(context) * self.train_ratio)
        trainset_builder = kwargs.get("trainset_builder", "")
        pfn_split = kwargs.get("pfn_split", 0.08)

        if trainset_builder == "PseudoDataset":
            train_dataset_class = ServedSampleDataset
            psuedo_train_set = PseudoDataset(
                preprocessor,
                arms=arms,
                context=context[:train_len],
                reward=reward[:train_len],
                action_name=action_name[:train_len],
                propensity=propensity[:train_len],
                segment_name=segment_name[:train_len],
                T=T[:train_len],
            )
            valid_set = ValidationSetDataset(
                preprocessor,
                arms=arms,
                context=context[train_len:],
                reward=reward[train_len:],
                propensity=propensity[train_len:],
                action_name=action_name[train_len:],
                segment_name=segment_name[train_len:],
                T=T[train_len:],
            )
        elif trainset_builder == "CevibDataset":
            train_dataset_class = CevibTrain
            train_set = ServedSampleDataset(
                preprocessor,
                arms=arms,
                context=context[:train_len],
                reward=reward[:train_len],
                action_name=action_name[:train_len],
                propensity=propensity[:train_len],
                segment_name=segment_name[:train_len],
                T=T[:train_len],
            )
            cevib_train_set = train_dataset_class(
                preprocessor,
                arms=arms,
                context=context[:train_len],
                reward=reward[:train_len],
                action_name=action_name[:train_len],
                propensity=propensity[:train_len],
                segment_name=segment_name[:train_len],
                T=T[:train_len],
            )
            cevib_train_set.samples = cevib_train_set.samples[: len(train_set)]

            valid_set = ValidationSetDataset(
                preprocessor,
                arms=arms,
                context=context[train_len:],
                reward=reward[train_len:],
                propensity=propensity[train_len:],
                action_name=action_name[train_len:],
                segment_name=segment_name[train_len:],
                T=T[train_len:],
            )
        elif trainset_builder == "CausalPFNDataset":
            train_dataset_class = ServedSampleDataset
            # Fit + build training dataset (also trains the model internally)
            pfn_train_set = CausalPFNTrainDataset(
                preprocessor=preprocessor,
                arms=arms,
                context=context[:train_len],
                reward=reward[:train_len],
                action_name=action_name[:train_len],
                propensity=propensity[:train_len],
                T=T[:train_len],
                pfn_split=pfn_split,
            )

            # Reuse the trained model for validation
            pfn_valid_set = CausalPFNValidDataset(
                preprocessor=preprocessor,
                arms=arms,
                context=context[train_len:],
                reward=reward[train_len:],
                action_name=action_name[train_len:],
                propensity=propensity[train_len:],
                segment_name=segment_name[train_len:],
                T=T[train_len:],
                cate_model=pfn_train_set.get_trained_model(),
            )

        elif trainset_builder == "PretrainedCausalPFNDataset":
            train_dataset_class = ServedSampleDataset
            pfn_train_set = PretrainedCausalPFNDataset(
                preprocessor,
                arms=arms,
                context=context[:train_len],
                reward=reward[:train_len],
                action_name=action_name[:train_len],
                propensity=propensity[:train_len],
                segment_name=segment_name[:train_len],
                T=T[:train_len],
            )
            valid_set = ValidationSetDataset(
                preprocessor,
                arms=arms,
                context=context[train_len:],
                reward=reward[train_len:],
                propensity=propensity[train_len:],
                action_name=action_name[train_len:],
                segment_name=segment_name[train_len:],
                T=T[train_len:],
            )
        elif trainset_builder == "PFNTrainset":
            return PFNTrainset(
                preprocessor,
                arms=arms,
                context=context[:train_len],
                reward=reward[:train_len],
                action_name=action_name[:train_len],
                propensity=propensity[:train_len],
                segment_name=segment_name[:train_len],
                T=T[:train_len],
            )
        elif trainset_builder == "PFNSplit":
            train_split = int(pfn_split * train_len)
            train_dataset_class = ServedSampleDataset
            train_set = train_dataset_class(
                preprocessor,
                arms=arms,
                context=context[:train_split],
                reward=reward[:train_split],
                action_name=action_name[:train_split],
                propensity=propensity[:train_split],
                segment_name=segment_name[:train_split],
                T=T[:train_split],
            )
            # Fit + build training dataset (also trains the model internally)
            pfn_train_set = CausalPFNTrainDataset(
                preprocessor=preprocessor,
                arms=arms,
                context=context[:train_len],
                reward=reward[:train_len],
                action_name=action_name[:train_len],
                propensity=propensity[:train_len],
                T=T[:train_len],
                pfn_split=pfn_split,
            )

            # Reuse the trained model for validation
            pfn_valid_set = CausalPFNValidDataset(
                preprocessor=preprocessor,
                arms=arms,
                context=context[train_len:],
                reward=reward[train_len:],
                action_name=action_name[train_len:],
                propensity=propensity[train_len:],
                segment_name=segment_name[train_len:],
                T=T[train_len:],
                cate_model=pfn_train_set.get_trained_model(),
            )
        elif trainset_builder == "SampleDataset":
            train_dataset_class = SampleDataset
            train_set = train_dataset_class(
                preprocessor,
                arms=arms,
                context=context[:train_len],
                reward=reward[:train_len],
                action_name=action_name[:train_len],
                propensity=propensity[:train_len],
                segment_name=segment_name[:train_len],
                T=T[:train_len],
            )

            valid_set = ValidationSetDataset(
                preprocessor,
                arms=arms,
                context=context[train_len:],
                reward=reward[train_len:],
                propensity=propensity[train_len:],
                action_name=action_name[train_len:],
                segment_name=segment_name[train_len:],
                T=T[train_len:],
            )
        else:
            train_dataset_class = ServedSampleDataset
            train_set = train_dataset_class(
                preprocessor,
                arms=arms,
                context=context[:train_len],
                reward=reward[:train_len],
                action_name=action_name[:train_len],
                propensity=propensity[:train_len],
                segment_name=segment_name[:train_len],
                T=T[:train_len],
            )

            valid_set = ValidationSetDataset(
                preprocessor,
                arms=arms,
                context=context[train_len:],
                reward=reward[train_len:],
                propensity=propensity[train_len:],
                action_name=action_name[train_len:],
                segment_name=segment_name[train_len:],
                T=T[train_len:],
            )

        if trainset_builder == "PseudoDataset":
            return psuedo_train_set, valid_set
        elif trainset_builder == "CausalPFNDataset":
            return pfn_train_set, pfn_valid_set
        elif trainset_builder == "PFNSplit":
            return pfn_train_set, pfn_valid_set
        elif trainset_builder == "CevibDataset":
            return cevib_train_set, valid_set
        else:
            return train_set, valid_set

    def build_train_and_test(
        self,
        *,
        preprocessor: Preprocessor,
        arms: Arms,
        # ---- TRAIN: use the full train file, no split ----
        train_context: pd.DataFrame,
        train_reward: pd.Series,
        train_action_name: pd.Series,
        train_propensity: pd.Series,
        train_segment_name: pd.Series,
        train_T: pd.Series,
        # ---- TEST: separate file ----
        test_context: pd.DataFrame,
        test_reward: pd.Series,
        test_action_name: pd.Series,
        test_propensity: pd.Series,
        test_segment_name: pd.Series,
        test_T: pd.Series,
        # ---- options (reuse your existing flags) ----
        trainset_builder: str = "",
        pfn_split: float = 0.08,
    ):
        """
        Build ONLY (train_set, test_set).

        - train_set is built from the entire train file (no internal split).
        - test_set is built from the separate test file.
        """

        # ---- TRAIN SET (no split) ----
        if trainset_builder == "PseudoDataset":
            # Your pseudo flow usually pairs with ServedSampleDataset as "train"
            train_set = ServedSampleDataset(
                preprocessor,
                arms=arms,
                context=train_context,
                reward=train_reward,
                action_name=train_action_name,
                propensity=train_propensity,
                T=train_T,
            )

        elif trainset_builder == "CevibDataset":
            base_train = ServedSampleDataset(
                preprocessor,
                arms=arms,
                context=train_context,
                reward=train_reward,
                action_name=train_action_name,
                propensity=train_propensity,
                T=train_T,
            )
            cevib_train = CevibTrain(
                preprocessor,
                arms=arms,
                context=train_context,
                reward=train_reward,
                action_name=train_action_name,
                propensity=train_propensity,
                T=train_T,
            )
            # keep same length as base (your earlier pattern)
            cevib_train.samples = cevib_train.samples[: len(base_train)]
            train_set = cevib_train

        elif trainset_builder in {"CausalPFNDataset", "PFNSplit"}:
            # Fit PFN on the FULL train file (pfn_split decides fraction used for fitting internally)
            # For the actual trainer loop, you usually feed served samples:
            train_set = SampleDataset(
                preprocessor,
                arms=arms,
                context=train_context,
                reward=train_reward,
                action_name=train_action_name,
                propensity=train_propensity,
                T=train_T,
            )

        elif trainset_builder == "PretrainedCausalPFNDataset":
            # Builds samples with preloaded PFN score; many users still train on ServedSampleDataset

            train_set = ServedSampleDataset(
                preprocessor,
                arms=arms,
                context=train_context,
                reward=train_reward,
                action_name=train_action_name,
                propensity=train_propensity,
                T=train_T,
            )

        elif trainset_builder == "SampleDataset":
            train_set = SampleDataset(
                preprocessor,
                arms=arms,
                context=train_context,
                reward=train_reward,
                action_name=train_action_name,
                propensity=train_propensity,
                T=train_T,
            )

        elif trainset_builder == "PFNTrainset":
            # Special: you explicitly want the PFNTrainset tensor bundle
            train_set = PFNTrainset(
                preprocessor,
                arms=arms,
                context=train_context,
                reward=train_reward,
                action_name=train_action_name,
                propensity=train_propensity,
                T=train_T,
            )

        else:
            # Default: ServedSampleDataset over the full train file
            train_set = ServedSampleDataset(
                preprocessor,
                arms=arms,
                context=train_context,
                reward=train_reward,
                action_name=train_action_name,
                propensity=train_propensity,
                T=train_T,
            )

        # ---- TEST SET (separate file) ----
        # ValidationSetDataset matches your evaluation path (served arm + candidate arms).
        test_set = ValidationSetDataset(
            preprocessor,
            arms=arms,
            context=test_context,
            reward=test_reward,
            propensity=test_propensity,
            action_name=test_action_name,
            segment_name=test_segment_name,
            T=test_T,
        )

        return train_set, test_set
