import torch


def gaussian_nll(mu: torch.Tensor,
                 log_sigma: torch.Tensor,
                 h_gt: torch.Tensor) -> torch.Tensor:
    """
    全批次 Gaussian NLL（训练损失）。

    L = 0.5 * ((h_gt - mu) / sigma)^2 + log_sigma

    mu, log_sigma, h_gt: (B, N, D)
    返回标量均值
    """
    sigma = log_sigma.exp()
    nll = 0.5 * ((h_gt - mu) / sigma).pow(2) + log_sigma
    return nll.mean()


def image_nll_scores(mu: torch.Tensor,
                     log_sigma: torch.Tensor,
                     h_gt: torch.Tensor) -> torch.Tensor:
    """
    逐图 NLL 分数（推理评分）。

    NLL 越高 → 模型对该图的高频内容越"意外" → 越可能是 AI 图

    mu, log_sigma, h_gt: (B, N, D)
    返回 (B,)
    """
    sigma = log_sigma.exp()
    nll = 0.5 * ((h_gt - mu) / sigma).pow(2) + log_sigma  # (B, N, D)
    return nll.mean(dim=(1, 2))                             # (B,)
