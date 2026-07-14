import torch


def feature_mse(F_pred: torch.Tensor,
                F_target: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
    """
    Masked patch 位置的特征 MSE 损失。

    F_pred, F_target : (B, N, D)
    mask             : (B, N) bool, True = 需要预测的位置
    返回标量
    """
    diff_sq = (F_pred - F_target).pow(2).mean(dim=-1)      # (B, N)
    return diff_sq[mask].mean()


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    """
    计算 Gram 矩阵（特征间的二阶统计量）。

    feat : (B, N, D)
    返回 : (B, D, D)
    """
    return torch.bmm(feat.transpose(1, 2), feat) / feat.shape[1]


def gram_loss(F_pred: torch.Tensor,
              F_target: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
    """
    Masked patch 位置的 Gram 矩阵损失：捕捉纹理统计差异。

    只对 masked patches 计算 Gram，衡量预测特征与目标特征的
    二阶统计量（通道间相关性）是否一致。

    F_pred, F_target : (B, N, D)
    mask             : (B, N) bool
    返回标量
    """
    B = F_pred.shape[0]
    total = torch.tensor(0.0, device=F_pred.device)
    count = 0

    for b in range(B):
        m = mask[b]
        if m.sum() == 0:
            continue
        pred_m   = F_pred[b, m].unsqueeze(0)    # (1, n_masked, D)
        target_m = F_target[b, m].unsqueeze(0)
        G_pred   = gram_matrix(pred_m)           # (1, D, D)
        G_target = gram_matrix(target_m)
        total = total + (G_pred - G_target).pow(2).mean()
        count += 1

    if count == 0:
        return torch.tensor(0.0, device=F_pred.device)
    return total / count


def feature_prediction_loss(F_pred: torch.Tensor,
                            F_target: torch.Tensor,
                            mask: torch.Tensor,
                            lambda_gram: float = 0.1) -> tuple:
    """
    总损失 = MSE + lambda_gram * GramLoss

    返回: (total_loss, mse_loss, gram_loss_val)
    """
    mse  = feature_mse(F_pred, F_target, mask)
    gram = gram_loss(F_pred, F_target, mask)
    total = mse + lambda_gram * gram
    return total, mse, gram
