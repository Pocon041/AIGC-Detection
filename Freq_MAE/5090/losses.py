import torch


def gaussian_nll(mu: torch.Tensor,
                 log_sigma: torch.Tensor,
                 h_gt: torch.Tensor,
                 mask: torch.Tensor) -> torch.Tensor:
    """
    Gaussian NLL（训练损失），仅在 mask=True 的 patches 上计算。

    公式： NLL = 0.5 * ((h_gt - mu) / sigma)^2 + log(sigma)

    mu, log_sigma, h_gt : (B, N, D)
    mask                : (B, N) bool，True = 被 mask 的 patch
    返回标量均値
    """
    sigma = log_sigma.exp()
    nll   = 0.5 * ((h_gt - mu) / sigma).pow(2) + log_sigma   # (B, N, D)
    nll_patch = nll.mean(dim=-1)                               # (B, N)
    return nll_patch[mask].mean()


def image_nll_scores(mu: torch.Tensor,
                     log_sigma: torch.Tensor,
                     h_gt: torch.Tensor,
                     mask: torch.Tensor) -> torch.Tensor:
    """
    逐图 NLL 分数（评估用），仅在 masked patches 上取均。

    mu, log_sigma, h_gt : (B, N, D)
    mask                : (B, N) bool
    返回 (B,)
    """
    sigma = log_sigma.exp()
    nll   = 0.5 * ((h_gt - mu) / sigma).pow(2) + log_sigma   # (B, N, D)
    nll_patch = nll.mean(dim=-1)                               # (B, N)
    # 每张图只对其被 mask 的 patches 取均値
    scores = []
    for b in range(mu.shape[0]):
        scores.append(nll_patch[b, mask[b]].mean())
    return torch.stack(scores)
