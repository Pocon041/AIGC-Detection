import os

# ==================== 数据路径 ====================
GENIMAGE_TINY_DIR = r"D:\Genimage-Tiny"
CHAMELEON_REAL    = r"D:\Chameleon\test\0_real"
CHAMELEON_FAKE    = r"D:\Chameleon\test\1_fake"

GENIMAGE_GENERATORS = [
    "imagenet_ai_0419_biggan",
    "imagenet_ai_0419_vqdm",
    "imagenet_ai_0424_sdv5",
    "imagenet_ai_0424_wukong",
    "imagenet_ai_0508_adm",
    "imagenet_glide",
    "imagenet_midjourney",
]

# ==================== 实验输出 ====================
EXP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments")

# ==================== 图像参数 ====================
IMG_SIZE   = 256
PATCH_SIZE = 16
N_PATCHES  = (IMG_SIZE // PATCH_SIZE) ** 2   # 256

# ==================== Backbone ====================
BACKBONE_NAME = "vit_base_patch16_dinov3.lvd1689m"
BACKBONE_DIM  = 768

# hook 层: 中间层(6) + 最终层(11)
HOOK_LAYERS = [5, 8, 11]

# ImageNet 归一化
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ==================== 扰动参数 ====================
PERTURBATIONS = {
    "noise_002": {"type": "noise", "sigma": 0.02},
    "noise_005": {"type": "noise", "sigma": 0.05},
    "noise_010": {"type": "noise", "sigma": 0.10},
    "blur_2":    {"type": "blur", "kernel": 9, "sigma": 2.0},
    "hf_fft":    {"type": "hf_fft", "sigma": 0.03, "tau": 0.25},
}

# ==================== 评估参数 ====================
EVAL_BATCH  = 16
NUM_WORKERS = 4
MAX_PER_CLASS = 2000   # Chameleon 每类最多取多少张
SEED = 42
