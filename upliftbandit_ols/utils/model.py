import torch.nn as nn
from abc import ABC, abstractmethod
import torch
import os
from datetime import datetime
from typing import NamedTuple, Optional, Tuple


from typing import Optional, List
import torch


import torch
from typing import Optional

from causalpfn import CATEEstimator
from huggingface_hub import hf_hub_download
import numpy as np
import os
import tempfile
import getpass
import torch
from huggingface_hub import hf_hub_download


class RewardOutput:
    def __init__(
        self,
        reward: torch.Tensor,
        prob: Optional[torch.Tensor] = None,
        mu: Optional[torch.Tensor] = None,
        y1: Optional[torch.Tensor] = None,
        y0: Optional[torch.Tensor] = None,
        eps: Optional[torch.Tensor] = None,
        t_pred: Optional[torch.Tensor] = None,
        kl: Optional[torch.Tensor] = None,
    ):
        self.reward = reward
        self.prob = prob
        self.mu = mu
        self.y1 = y1
        self.y0 = y0
        self.eps = eps
        self.t_pred = t_pred
        self.kl = kl

    def __getattr__(self, name):
        return getattr(self.reward, name)

    def __repr__(self):
        return (
            f"RewardOutput(reward={self.reward}, prob={self.prob}, mu={self.mu}, "
            f"y0={self.y0}, y1={self.y1}, eps={self.eps}, t_pred={self.t_pred}, kl={self.kl})"
        )

    def __getitem__(self, key):
        return RewardOutput(
            reward=self.reward[key],
            prob=self.prob[key] if self.prob is not None else None,
            mu=self.mu[key] if self.mu is not None else None,
            y0=self.y0[key] if self.y0 is not None else None,
            y1=self.y1[key] if self.y1 is not None else None,
            eps=self.eps[key] if self.eps is not None else None,
            t_pred=self.t_pred[key] if self.t_pred is not None else None,
            kl=self.kl[key] if self.kl is not None else None,
        )

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        return func(self.reward, *args, **kwargs)

    def __add__(self, other):
        return self.reward + other

    def __sub__(self, other):
        return self.reward - other

    def __mul__(self, other):
        return self.reward * other

    def __truediv__(self, other):
        return self.reward / other

    def __len__(self):
        return self.reward.size(0)


class BaseRewardModel(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: torch.Tensor) -> RewardOutput:
        pass


class NullModel(BaseRewardModel):
    def __init__(self, **kwargs):
        super().init__()
        self.constant = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> RewardOutput:
        batch_size = x[0].shape[0]
        return RewardOutput(reward=self.constant.expand(batch_size, 1))


# class RewardModel(BaseRewardModel):
#     def __init__(self, input_dim: int, hidden_dim: int):
#         super().__init__()
#         self.fc = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, hidden_dim // 2),
#             nn.LayerNorm(hidden_dim // 2),
#             nn.ReLU(),
#             nn.Linear(hidden_dim // 2, 1),
#         )
#         for layer in self.fc:
#             if isinstance(layer, nn.Linear):
#                 nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return RewardOutput(reward=self.fc(x))


class RewardModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1, **kwargs):
        super().__init__()

        layers = []
        prev_dim = input_dim

        # Calculate hidden dims by halving at each step
        hidden_dims = [max(1, hidden_dim // (2**i)) for i in range(num_layers)]

        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(dim))
            prev_dim = dim

        # Final output layer (to 1-dim reward)
        layers.append(nn.Linear(prev_dim, 1))

        self.fc = nn.Sequential(*layers)

        # Weight initialization
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> RewardOutput:
        return RewardOutput(reward=self.fc(x))


class ZeroInflatedRewardModel(BaseRewardModel):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1, **kwargs):
        super().__init__()

        # Build adaptive shared base
        layers = []
        prev_dim = input_dim
        hidden_dims = [max(1, hidden_dim // (2**i)) for i in range(num_layers)]

        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(dim))
            prev_dim = dim

        self.shared = nn.Sequential(*layers)

        # Regression head: predicts non-zero reward magnitude
        self.regression_head = nn.Sequential(
            nn.LayerNorm(prev_dim),
            nn.Linear(prev_dim, 1),
            nn.Tanh(),  # outputs in [-1, 1]
        )

        # Classification head: predicts probability of reward > 0
        self.classification_head = nn.Sequential(
            nn.LayerNorm(prev_dim),
            nn.Linear(prev_dim, 1),
            nn.Sigmoid(),  # outputs in [0, 1]
        )

        # Initialize weights
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> RewardOutput:
        shared_rep = self.shared(x)
        mu = self.regression_head(shared_rep)
        p = self.classification_head(shared_rep)
        return RewardOutput(reward=p * mu, prob=p, mu=mu)


class VIB(nn.Module):
    def __init__(self, in_features, z_dim, beta=0.1):
        super().__init__()
        self.fc_mu = nn.Linear(in_features, z_dim)
        self.fc_logvar = nn.Linear(in_features, z_dim)
        self.beta = beta

    def forward(self, x):
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        logvar = torch.clamp(logvar, min=-10, max=10)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        kl_per_sample = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        self.kl = kl_per_sample.view(-1, 1)
        return z


class EpsilonLayer(nn.Module):
    def forward(self, t_pred):
        return torch.randn_like(t_pred)


class CEVIBNet(nn.Module):
    def __init__(
        self,
        input_dim=85,
        hidden_dim=32,  # now used for both y_shared and heads
        num_layers=1,
        z_dim=32,
        beta=0.1,
        head_dim=16,
        **kwargs,
    ):
        super().__init__()
        self.beta = beta

        # shared feature extractor (kept simple here, but could also use hidden_dim)
        self.shared = nn.Sequential(nn.Linear(input_dim, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU())

        self.vib = VIB(64, z_dim, beta)

        self.t_predictor = nn.Sequential(nn.Linear(z_dim, 16), nn.ELU(), nn.Linear(16, 1))

        # y_shared now uses hidden_dim instead of shared_head_dim
        self.y_shared = nn.Sequential(
            nn.Linear(z_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU()
        )

        # outcome heads built from hidden_dim
        self.y0_head = self._build_head(hidden_dim, head_dim, 1, num_layers)
        self.y1_head = self._build_head(hidden_dim, head_dim, 1, num_layers)

        self.epsilon_layer = EpsilonLayer()

    def _build_head(self, input_dim, hidden_dim, output_dim, num_layers):
        layers, in_dim = [], input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ELU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, output_dim))
        return nn.Sequential(*layers)

    def squash(self, x):
        return 2.0 * torch.sigmoid(x) - 1.0

    def forward(self, x):
        h = self.shared(x)
        z = self.vib(h)

        t_pred = torch.sigmoid(self.t_predictor(z))

        y_shared_out = self.y_shared(z)
        y0 = self.squash(self.y0_head(y_shared_out))
        y1 = self.squash(self.y1_head(y_shared_out))

        eps = self.epsilon_layer(t_pred)

        return RewardOutput(
            reward=y1 - y0,
            y0=y0,
            y1=y1,
            t_pred=t_pred,
            eps=eps,
            kl=self.vib.kl,
        )


class ZICEVIBNet(nn.Module):
    def __init__(
        self,
        input_dim=85,
        hidden_dim=32,  # now used instead of shared_head_dim
        num_layers=1,
        z_dim=32,
        beta=0.1,
        head_dim=16,
        **kwargs,
    ):
        super().__init__()
        self.beta = beta

        # Shared trunk (still fixed at 64, but can also be tied to hidden_dim if you want)
        self.shared = nn.Sequential(nn.Linear(input_dim, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU())

        self.vib = VIB(64, z_dim, beta)

        self.t_predictor = nn.Sequential(nn.Linear(z_dim, 16), nn.ELU(), nn.Linear(16, 1))

        self.zero_predictor = nn.Sequential(nn.Linear(z_dim, 16), nn.ELU(), nn.Linear(16, 1))

        # y_shared now uses hidden_dim
        self.y_shared = nn.Sequential(
            nn.Linear(z_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU()
        )

        # Outcome heads built from hidden_dim
        self.y0_head = self._build_head(hidden_dim, head_dim, 1, num_layers)
        self.y1_head = self._build_head(hidden_dim, head_dim, 1, num_layers)

        self.epsilon_layer = EpsilonLayer()

    def _build_head(self, input_dim, hidden_dim, output_dim, num_layers):
        layers, in_dim = [], input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ELU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, output_dim))
        return nn.Sequential(*layers)

    def squash(self, x):
        return 2.0 * torch.sigmoid(x) - 1.0

    def forward(self, x):
        h = self.shared(x)
        z = self.vib(h)

        t_pred = torch.sigmoid(self.t_predictor(z))
        zero_pred = torch.sigmoid(self.zero_predictor(z))

        y_shared_out = self.y_shared(z)
        y0 = self.squash(self.y0_head(y_shared_out))
        y1 = self.squash(self.y1_head(y_shared_out))

        eps = self.epsilon_layer(t_pred)
        mu = self.squash(y1 - y0)
        reward = mu * zero_pred

        return RewardOutput(
            reward=reward,
            prob=zero_pred,
            mu=mu,
            y0=y0,
            y1=y1,
            t_pred=t_pred,
            eps=eps,
            kl=self.vib.kl,
        )


class CausalPFNRewardModel(torch.nn.Module):
    """
    Minimal CausalPFN wrapper:

    - fit(X, T, Y, temperature=None):
        If `temperature` is provided, set it and skip calibration; else auto-calibrate.
        Returns the temperature actually used (float).

    - forward(X):
        Returns predicted CATE as a torch.Tensor of shape [n, 1].

    Notes:
    - X should already include any features you want (incl. treatment/arm encoding if you use it).
    - This class forces the HF cache to a definitely-writable temp dir to avoid permission issues in DSS.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_layers,
        model_dir: str = "tmp",
        verbose: bool = True,
        device: str | None = None,
        **kwargs,
    ):
        super().__init__()

        # Resolve device
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.verbose = verbose
        self.estimator = None  # type: ignore[assignment]

        # Ensure a writable model_dir
        self.model_dir = os.path.abspath(model_dir)
        os.makedirs(self.model_dir, exist_ok=True)

        # --- Hugging Face cache setup (rewrite per your hint) ---
        CACHE_DIR = "/tmp/hf_cache_maarten"  # or a DSS Managed Folder path
        os.makedirs(CACHE_DIR, exist_ok=True)
        os.environ["HF_HOME"] = CACHE_DIR  # make all HF caches live here
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # avoid xet backend quirks

        # Try online first (resume if partially downloaded). Avoid symlinks.
        try:
            self.model_path = hf_hub_download(
                repo_id="vdblm/causalpfn",
                filename="causalpfn_v0.pt",
                local_dir=CACHE_DIR,
                local_dir_use_symlinks=False,  # avoid permission/symlink issues
                local_files_only=False,  # allow network
                resume_download=True,
            )
        except Exception as e:
            # Fallback: offline/local-only if network blocked but file may exist in CACHE_DIR
            try:
                self.model_path = hf_hub_download(
                    repo_id="vdblm/causalpfn",
                    filename="causalpfn_v0.pt",
                    local_dir=CACHE_DIR,
                    local_dir_use_symlinks=False,
                    local_files_only=True,
                )
            except Exception as e2:
                raise RuntimeError(
                    f"Failed to obtain 'causalpfn_v0.pt' in {CACHE_DIR}. "
                    f"Online attempt error: {e}\nLocal-only attempt error: {e2}"
                ) from e

    def fit(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        T: torch.Tensor,
        temperature: float | None = None,
    ) -> float:
        """
        X: (n, d) torch float tensor
        T: (n,) torch int/float tensor (binary or multi-class as ints)
        Y: (n,) torch float tensor
        temperature: if given, use this fixed temperature and DO NOT calibrate; else calibrate.

        Returns: float temperature used.
        """
        # Move to CPU + numpy (estimator expects numpy)
        X_np = X.detach().cpu().numpy()
        T_np = T.detach().cpu().numpy()
        Y_np = Y.detach().cpu().numpy()

        calibrate_flag = temperature is None

        self.estimator = CATEEstimator(
            device=self.device,
            verbose=self.verbose,
            cache_dir=self.model_dir,  # model_dir is ours; HF cache is set above
            calibrate=calibrate_flag,
        )

        # Fit (auto-calibrates if calibrate=True)
        self.estimator.fit(X_np, T_np, Y_np)

        # If user supplies a temperature, enforce it after fit
        if temperature is not None:
            self.estimator.temperature = float(temperature)
            # If the estimator uses a separate prediction_temperature, keep them aligned
            if hasattr(self.estimator, "prediction_temperature"):
                self.estimator.prediction_temperature = float(temperature)

        # Return the effective temperature
        return float(getattr(self.estimator, "temperature", 1.0))

    @torch.no_grad()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Returns CATE predictions as shape [n, 1] torch float tensor.
        """
        X_np = X.detach().cpu().numpy()
        cate = self.estimator.estimate_cate(X=X_np)  # expects (n,)

        # Ensure consistent [n, 1] shape
        cate_t = torch.as_tensor(cate, dtype=torch.float32, device=self.device).reshape(-1, 1)
        return RewardOutput(reward=cate_t)

    # --- Unified CATE API on the model (numpy or torch in, numpy out) ---
    def estimate_cate(self, X, batch_size: int | None = None):
        """
        Estimate CATE for inputs X using the calibrated PFN estimator.
        Accepts numpy array or torch.Tensor (on any device).
        Returns a 1D numpy array of shape [n].
        """
        if self.estimator is None:
            raise RuntimeError("Call fit(...) before estimate_cate(...).")

        import numpy as np

        if isinstance(X, torch.Tensor):
            X_np = X.detach().cpu().numpy()
        else:
            X_np = np.asarray(X, dtype=np.float32)

        if batch_size is None:
            out = self.estimator.estimate_cate(X=X_np)
            return np.asarray(out).reshape(-1)

        outs = []
        for s in range(0, X_np.shape[0], batch_size):
            outs.append(self.estimator.estimate_cate(X=X_np[s : s + batch_size]))
        return np.concatenate(outs, axis=0).reshape(-1)

    @torch.no_grad()
    def estimate_cate_torch(
        self, X, batch_size: int | None = None, device: str | torch.device | None = None
    ):
        """
        Torch convenience wrapper: returns a torch.float32 tensor of shape [n, 1].
        """
        import numpy as np

        vals = self.estimate_cate(X, batch_size=batch_size)  # numpy [n]
        dev = torch.device(device) if device is not None else self.device
        return torch.as_tensor(vals, dtype=torch.float32, device=dev).reshape(-1, 1)


class ZICausalPFNRewardModel(torch.nn.Module):
    """
    Zero-inflated CATE wrapper:
    - A PFN-based CATE estimator (CATEEstimator) provides cate(x).
    - A small NN head predicts p = P(Y > 0 | x).
    - Output: RewardOutput(reward = p * cate, prob = p), both shaped [n, 1].

    Mirrors CausalPFNRewardModel's device/caching/calibration behavior.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        model_dir: str = "tmp",
        verbose: bool = True,
        device: str | None = None,
        **kwargs,
    ):
        super().__init__()

        # Resolve device
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.verbose = verbose
        self.estimator = None  # type: ignore[assignment]

        # Ensure a writable model_dir
        self.model_dir = os.path.abspath(model_dir)
        os.makedirs(self.model_dir, exist_ok=True)

        # --- Hugging Face cache setup (rewrite per your hint) ---
        CACHE_DIR = "/tmp/hf_cache_maarten"  # or a DSS Managed Folder path
        os.makedirs(CACHE_DIR, exist_ok=True)
        os.environ["HF_HOME"] = CACHE_DIR  # make all HF caches live here
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # avoid xet backend quirks

        # Try online first (resume if partially downloaded). Avoid symlinks.
        try:
            self.model_path = hf_hub_download(
                repo_id="vdblm/causalpfn",
                filename="causalpfn_v0.pt",
                local_dir=CACHE_DIR,
                local_dir_use_symlinks=False,  # avoid permission/symlink issues
                local_files_only=False,  # allow network
                resume_download=True,
            )
        except Exception as e:
            # Fallback: offline/local-only if network blocked but file may exist in CACHE_DIR
            try:
                self.model_path = hf_hub_download(
                    repo_id="vdblm/causalpfn",
                    filename="causalpfn_v0.pt",
                    local_dir=CACHE_DIR,
                    local_dir_use_symlinks=False,
                    local_files_only=True,
                )
            except Exception as e2:
                raise RuntimeError(
                    f"Failed to obtain 'causalpfn_v0.pt' in {CACHE_DIR}. "
                    f"Online attempt error: {e}\nLocal-only attempt error: {e2}"
                ) from e

        layers = []
        prev_dim = input_dim
        hidden_dims = [max(1, hidden_dim // (2**i)) for i in range(num_layers)]
        for dim in hidden_dims:
            layers += [nn.Linear(prev_dim, dim), nn.ReLU(), nn.LayerNorm(dim)]
            prev_dim = dim
        self.shared = nn.Sequential(*layers)

        # ---- zero-probability head: p = P(Y > 0 | x) in [0,1] ----
        self.classification_head = nn.Sequential(
            nn.LayerNorm(prev_dim),
            nn.Linear(prev_dim, 1),
            nn.Sigmoid(),
        )

        # ---- init weights ----
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

        # move whole module to device
        self.to(self.device)

    def fit(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        T: torch.Tensor,
        temperature: float | None = None,
    ) -> float:
        """
        X: (n, d) float tensor
        T: (n,) int/float tensor (binary or multi-class as ints)
        Y: (n,) float tensor
        temperature: if provided -> skip calibration and fix temperature.

        Returns: float temperature used.
        """
        # Estimator expects numpy (CPU)
        X_np = X.detach().cpu().numpy()
        T_np = T.detach().cpu().numpy()
        Y_np = Y.detach().cpu().numpy()

        calibrate_flag = temperature is None

        self.estimator = CATEEstimator(
            device=self.device,
            verbose=self.verbose,
            cache_dir=self.model_dir,
            calibrate=calibrate_flag,
        )

        self.estimator.fit(X_np, T_np, Y_np)

        if temperature is not None:
            self.estimator.temperature = float(temperature)
            if hasattr(self.estimator, "prediction_temperature"):
                self.estimator.prediction_temperature = float(temperature)

        return float(getattr(self.estimator, "temperature", 1.0))

    @torch.no_grad()
    def forward(self, X: torch.Tensor) -> RewardOutput:
        """
        Returns:
          - reward: [n, 1] tensor = p_nonzero * cate
          - prob:   [n, 1] tensor = p_nonzero
        """
        if self.estimator is None:
            raise RuntimeError("Call fit(...) before forward(...).")

        if self.training:
            # 2) p_nonzero from the zero-inflation head
            X_dev = X.to(self.device, non_blocking=True)
            shared_rep = self.shared(X_dev)
            p = self.classification_head(shared_rep)
            zeros_reward = torch.zeros_like(p)

            return RewardOutput(reward=zeros_reward, prob=p)
        else:
            # 1) CATE from PFN (numpy in, [n] out)
            X_np = X.detach().cpu().numpy()
            cate = self.estimator.estimate_cate(X=X_np)
            cate_t = torch.as_tensor(cate, dtype=torch.float32, device=self.device).reshape(-1, 1)

            # 2) p_nonzero from the zero-inflation head
            X_dev = X.to(self.device, non_blocking=True)
            shared_rep = self.shared(X_dev)
            p = self.classification_head(shared_rep)  # [n, 1], in [0,1]

            # 3) zero-inflated reward
            reward = p * cate_t  # broadcast-safe: both [n,1]

            return RewardOutput(reward=reward, prob=p)

    # --- Unified CATE API on the model (numpy or torch in, numpy out) ---
    def estimate_cate(self, X, batch_size: int | None = None):
        """
        Estimate CATE (without zero-inflation head) for inputs X using the PFN estimator.
        Accepts numpy array or torch.Tensor (on any device).
        Returns a 1D numpy array of shape [n].
        """
        if self.estimator is None:
            raise RuntimeError("Call fit(...) before estimate_cate(...).")

        import numpy as np

        if isinstance(X, torch.Tensor):
            X_np = X.detach().cpu().numpy()
        else:
            X_np = np.asarray(X, dtype=np.float32)

        if batch_size is None:
            out = self.estimator.estimate_cate(X=X_np)
            return np.asarray(out).reshape(-1)

        outs = []
        for s in range(0, X_np.shape[0], batch_size):
            outs.append(self.estimator.estimate_cate(X=X_np[s : s + batch_size]))
        return np.concatenate(outs, axis=0).reshape(-1)

    @torch.no_grad()
    def estimate_cate_torch(
        self, X, batch_size: int | None = None, device: str | torch.device | None = None
    ):
        """
        Torch convenience wrapper: returns a torch.float32 tensor of shape [n, 1].
        """
        import numpy as np

        vals = self.estimate_cate(X, batch_size=batch_size)  # numpy [n]
        dev = torch.device(device) if device is not None else self.device
        return torch.as_tensor(vals, dtype=torch.float32, device=dev).reshape(-1, 1)


class RewardModelWrapper(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        model: str,
        num_layers: int,
        device: str = "cpu",
        **kwargs,
    ):
        super().__init__()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
        self.models = {
            "RewardModel": RewardModel,
            "NullModel": NullModel,
            "ZeroInflatedRewardModel": ZeroInflatedRewardModel,
            "CEVIBNet": CEVIBNet,
            "ZICEVIBNet": ZICEVIBNet,
            "CausalPFNRewardModel": CausalPFNRewardModel,
            "ZICausalPFNRewardModel": ZICausalPFNRewardModel,
        }
        self.model = self.models[model](input_dim, hidden_dim, num_layers, **kwargs).to(device)
        self.device = device

    def forward(self, x: torch.Tensor) -> RewardOutput:
        return self.model.forward(x)

    def save(self, save_dir: str, model_name: str = "reward_model"):
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        model_path = os.path.join(save_dir, f"{model_name}_{timestamp}.pth")
        torch.save(self.model.state_dict(), model_path)
        print(f"Saved model to {model_path}")

    def load(self, path: str):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()
