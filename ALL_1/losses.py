import torch
import torch.nn.functional as F


def cross_layer_loss(F_pred: torch.Tensor,
                     F_target: torch.Tensor,
                     lambda_cos: float = 1.0) -> tuple:
    """
    跨层预测损失 = MSE + lambda_cos * cosine_distance

    F_pred, F_target : (B, N, D)
    返回: (total_loss, mse_loss, cos_loss)
    """
    mse = (F_pred - F_target).pow(2).mean()
    cos = 1.0 - F.cosine_similarity(F_pred, F_target, dim=-1).mean()
    total = mse + lambda_cos * cos
    return total, mse, cos


def combined_predictor_loss(pred_results: list,
                            lambda_cos: float = 1.0) -> tuple:
    """
    多个跨层预测器的联合损失。

    pred_results: list of (F_pred, F_target, src, tgt)
    返回: (total_loss, dict of per-predictor losses)
    """
    total = torch.tensor(0.0, device=pred_results[0][0].device)
    details = {}

    for F_pred, F_tgt, src, tgt in pred_results:
        loss, mse, cos = cross_layer_loss(F_pred, F_tgt, lambda_cos)
        total = total + loss
        details[f"pred_{src}_{tgt}"] = {
            "loss": loss.item(), "mse": mse.item(), "cos": cos.item()
        }

    return total, details
