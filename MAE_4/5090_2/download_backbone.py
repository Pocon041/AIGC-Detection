"""
预下载 Backbone 权重到 autodl-tmp，避免每次从 HuggingFace 拉取。

用法：
  export HF_ENDPOINT=https://hf-mirror.com   # 可选，国内加速
  python download_backbone.py

下载完成后 config.py 中 BACKBONE_WEIGHTS 会指向本地缓存路径，
后续 train/evaluate 均离线加载。
"""

import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import timm
import torch

SAVE_DIR = "/autodl-tmp/timm_weights"
BACKBONE_NAME = "vit_base_patch16_dinov3.lvd1689m"
SAVE_PATH = os.path.join(SAVE_DIR, BACKBONE_NAME.replace("/", "_") + ".pth")

os.makedirs(SAVE_DIR, exist_ok=True)

if os.path.exists(SAVE_PATH):
    print(f"已存在: {SAVE_PATH}，跳过下载")
    sys.exit(0)

print(f"正在加载 {BACKBONE_NAME}（首次会触发下载）...")
model = timm.create_model(BACKBONE_NAME, pretrained=True, num_classes=0)
model.eval()

torch.save(model.state_dict(), SAVE_PATH)
print(f"已保存到: {SAVE_PATH}")
print("请在 config.py 中设置 BACKBONE_WEIGHTS = \"" + SAVE_PATH + "\"")
