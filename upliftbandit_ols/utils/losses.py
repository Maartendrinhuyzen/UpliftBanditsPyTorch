import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import Dict
from upliftbandit_ols.utils.model import RewardOutput


def _ensure_col_vector(x: torch.Tensor) -> torch.Tensor:
    """Make tensor shape [N,1] if it's [N]. Leave higher dims unchanged."""
    if x.dim() == 1:
        return x.unsqueeze(1)
    return x


def _match_shape_like(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Reshape/unsqueeze `a` so it has the same shape as `b` when they have the same number of elements,
    otherwise try to unsqueeze to [N,1] if needed. Assumes batch-first [N] or [N,1].
    """
    if a.shape == b.shape:
        return a
    if a.numel() == b.numel():
        return a.reshape_as(b)
    a2 = _ensure_col_vector(a)
    b2 = _ensure_col_vector(b)
    if a2.shape == b2.shape:
        return a2
    return a  


class BaseLoss(ABC):
    def __init__(self, **kwargs):
        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()  

    @abstractmethod
    def __call__(self, output: RewardOutput, target: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Computes the loss between model outputs and ground truth rewards.
        Args:
            output: RewardOutput namedtuple from the model
            target: ground truth rewards
        Returns:
            scalar torch.Tensor loss
        """
        pass


class MSELoss(BaseLoss):
    def __call__(self, output: RewardOutput, target: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.mse(output.reward, target)


class MSELossZeroDiscount(BaseLoss):
    def __call__(
        self, output: RewardOutput, target: torch.Tensor, zero_discount: float = 0.0, **kwargs
    ) -> torch.Tensor:
        is_zero = (target == 0.0).float()
        is_nonzero = 1.0 - is_zero
        weights = is_nonzero + zero_discount * is_zero
        # Per-sample loss via functional API
        loss = F.mse_loss(output.reward, target, reduction="none")
        return (loss * weights).mean()


class ZILoss(BaseLoss):
    def terms(
        self, output: RewardOutput, target: torch.Tensor, **kwargs
    ) -> Dict[str, torch.Tensor]:
        if output.mu is None or output.prob is None:
            raise ValueError("ZI model must return both `prob` and `mu` in RewardOutput")

        # Binary indicator for reward presence (match prob's shape/device/dtype)
        y_binary = (target != 0).float()
        y_binary = _ensure_col_vector(y_binary)
        y_binary = y_binary.to(device=output.prob.device, dtype=output.prob.dtype)
        prob = _match_shape_like(output.prob, y_binary)

        # BCE for sparsity prediction
        bce_loss = self.bce(prob, y_binary)

        # MSE for magnitude prediction on non-zero rewards
        mask = y_binary.view(-1) > 0
        if mask.any():
            mse_loss = self.mse(output.mu[mask], target.view(-1, 1)[mask])
        else:
            mse_loss = torch.tensor(0.0, device=target.device)

        return {"zi_bce": bce_loss, "mse_nonzero": mse_loss}

    def __call__(self, output: RewardOutput, target: torch.Tensor, **kwargs) -> torch.Tensor:
        d = self.terms(output, target, **kwargs)
        # Default behavior if called directly: sum (kept for backward-compat)
        return d["zi_bce"] + d["mse_nonzero"]


class OrthogonalLoss(BaseLoss):
    def __init__(
        self,
        w_kl=1e-3,
        w_t=1.0,
        w_reg=1.0,
        w_ortho=0.1,
        **kwargs,
    ):
        super().__init__()
        self.w_kl = w_kl  # on mean KL
        self.w_t = w_t  # on treatment BCE
        self.w_reg = w_reg  # on factual MSE (y0/y1)
        self.w_ortho = w_ortho  # on orthogonalization reg

    def terms(
        self, output: RewardOutput, target: torch.Tensor, t: torch.Tensor, **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Return raw per-term components (no weights)."""
        t = _ensure_col_vector(t).float()
        target = _ensure_col_vector(target)

        # factual regression (group-wise)
        loss0 = (((1 - t) * (target - output.y0).pow(2))).mean()
        loss1 = ((t * (target - output.y1).pow(2))).mean()
        regression_loss = loss0 + loss1

        # orthogonal regularizer
        y_pred = t * output.y1 + (1 - t) * output.y0
        t_pred = _match_shape_like(output.t_pred, t)
        h = t - t_pred
        y_pret = y_pred + output.eps * h
        ortho_reg = ((target - y_pret) * h).pow(2).mean()

        # treatment assignment
        treatment_bce = self.bce(t_pred, t)

        # KL (may be absent)
        kl = output.kl.mean() if getattr(output, "kl", None) is not None else target.new_tensor(0.0)

        return {"kl": kl, "t": treatment_bce, "reg": regression_loss, "ortho": ortho_reg}

    def __call__(self, output: RewardOutput, target: torch.Tensor, t: torch.Tensor, **kwargs):
        d = self.terms(output, target, t, **kwargs)
        # Default behavior if called directly: fixed weights (backward-compat)
        return (
            self.w_kl * d["kl"]
            + self.w_t * d["t"]
            + self.w_reg * d["reg"]
            + self.w_ortho * d["ortho"]
        )


class ZIOrthogonalLoss(BaseLoss):
    def __init__(
        self,
        w_zi: float = 1.0,  # zero-inflated BCE on output.prob vs y>0
        w_t: float = 1.0,  # treatment assignment BCE
        w_reg: float = 1.0,  # factual regression MSE (only on non-zero target)
        w_ortho: float = 0.1,  # orthogonalization regularizer
        w_kl: float = 1e-3,  # KL on bottleneck
        **kwargs,
    ):
        super().__init__()
        self.w_zi = w_zi
        self.w_t = w_t
        self.w_reg = w_reg
        self.w_ortho = w_ortho
        self.w_kl = w_kl

    def terms(
        self, output: RewardOutput, target: torch.Tensor, t: torch.Tensor, **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Return raw per-term components (no weights)."""
        t = _ensure_col_vector(t).float()
        target = _ensure_col_vector(target)

        # y_binary: 1 if reward != 0 (match prob's shape)
        y_binary = (target != 0).float()
        y_binary = _ensure_col_vector(y_binary)
        y_binary = y_binary.to(device=output.prob.device, dtype=output.prob.dtype)
        prob = _match_shape_like(output.prob, y_binary)

        # (1) ZI BCE
        zi_bce_loss = self.bce(prob, y_binary)

        # (2) Factual regression & orthogonal reg only on non-zero targets
        mask = y_binary.view(-1) > 0
        if mask.any():
            y0, y1 = output.y0, output.y1
            t_m = t[mask]
            tgt_m = target[mask]

            loss0 = (((1 - t_m) * (tgt_m - y0[mask]).pow(2))).mean()
            loss1 = ((t_m * (tgt_m - y1[mask]).pow(2))).mean()
            regression_loss = loss0 + loss1

            y_pred = t * y1 + (1 - t) * y0
            t_pred = _match_shape_like(output.t_pred, t)
            h = t - t_pred
            y_pret = y_pred + output.eps * h
            ortho_reg = (((target - y_pret) * h)[mask]).pow(2).mean()
        else:
            regression_loss = target.new_tensor(0.0)
            ortho_reg = target.new_tensor(0.0)

        # (3) Treatment assignment BCE
        t_pred = _match_shape_like(output.t_pred, t)
        treatment_bce = self.bce(t_pred, t)

        # (4) KL
        kl = output.kl.mean() if getattr(output, "kl", None) is not None else target.new_tensor(0.0)

        return {
            "zi": zi_bce_loss,
            "t": treatment_bce,
            "reg": regression_loss,
            "ortho": ortho_reg,
            "kl": kl,
        }

    def __call__(
        self, output: RewardOutput, target: torch.Tensor, t: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        d = self.terms(output, target, t, **kwargs)
        # Default behavior if called directly: fixed weights (backward-compat)
        return (
            self.w_zi * d["zi"]
            + self.w_t * d["t"]
            + self.w_reg * d["reg"]
            + self.w_ortho * d["ortho"]
            + self.w_kl * d["kl"]
        )


class ZICausalPFNLoss(BaseLoss):
    def __call__(self, output: RewardOutput, target: torch.Tensor, **kwargs):
        if output.prob is None:
            raise ValueError("ZICausalPFNLoss expects output.prob; got None.")

        # Binary target: 1 if reward != 0 else 0 (match prob's shape)
        y_binary = (target != 0).float()
        y_binary = _ensure_col_vector(y_binary)
        y_binary = y_binary.to(device=output.prob.device, dtype=output.prob.dtype)
        prob = _match_shape_like(output.prob, y_binary)

        return self.bce(prob, y_binary)


# ---------------------------
# High-level combiner (MAB)
# ---------------------------
class MABLoss:
    """
    High-level loss wrapper that:
      - If the loss exposes `terms(...)`, it averages the per-term components during training.
      - Adds optional L1/L2 regularization.
      - Falls back to the base scalar loss if no `terms(...)` is provided.

    Validation:
      - If called with valid=True, returns the underlying loss directly and skips averaging/reg.
        (Recommendation: use a predictive, reg-free metric for HPO outside this class.)
    """

    def __init__(self, method: str, l1_lambda: float = 0.0, l2_lambda: float = 0.0, **kwargs):
        loss_classes = {
            "mse": MSELoss,
            "mse_zero": MSELossZeroDiscount,
            "zi_loss": ZILoss,
            "orthogonal_loss": OrthogonalLoss,
            "zi_orthogonal_loss": ZIOrthogonalLoss,
            "zi_causalpfn": ZICausalPFNLoss,
        }
        if method not in loss_classes:
            raise ValueError(f"Unknown loss method: {method}")

        # Instantiate the chosen loss with any provided kwargs (e.g., w_kl, w_zi, etc.)
        self.loss_fn = loss_classes[method](**kwargs)
        self.l1_lambda = float(l1_lambda)
        self.l2_lambda = float(l2_lambda)

    # ---------- regularization ----------
    def _regularization(self, model: nn.Module) -> torch.Tensor:
        if model is None:
            return torch.tensor(0.0)
        device = next(model.parameters()).device
        l1_reg = torch.tensor(0.0, device=device)
        l2_reg = torch.tensor(0.0, device=device)
        for param in model.parameters():
            if param.requires_grad:
                l1_reg = l1_reg + param.abs().sum()
                l2_reg = l2_reg + (param * param).sum()
        return self.l1_lambda * l1_reg + self.l2_lambda * l2_reg

    # ---------- main ----------
    def __call__(self, output: RewardOutput, target: torch.Tensor, **kwargs) -> torch.Tensor:
        # Validation path: no averaging, no regularization
        if kwargs.get("valid", False):
            return self.loss_fn(output, target, **kwargs)

        # If the loss exposes 'terms', average them; else use scalar loss
        if hasattr(self.loss_fn, "terms"):
            terms: Dict[str, torch.Tensor] = self.loss_fn.terms(output, target, **kwargs)
            # simple average of available terms
            stacked = torch.stack([v for v in terms.values()])
            total = stacked.mean()
        else:
            total = self.loss_fn(output, target, **kwargs)

        # add model regularization if provided
        model = kwargs.get("model")
        reg_loss = (
            self._regularization(model).to(total.device)
            if model is not None
            else torch.tensor(0.0, device=total.device)
        )
        return total + reg_loss
