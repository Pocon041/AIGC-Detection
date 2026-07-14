import os

# ==================== AutoDL 环境路径 ====================

_HOME        = os.path.expanduser("~")
_HOME_TMP    = os.path.join(_HOME, "autodl-tmp")
AUTODL_TMP   = "/autodl-tmp"

TRAIN_DIRS = [
    os.path.join(_HOME,     "COCO",    "train2017"),
    os.path.join(_HOME_TMP, "Flickr2K", "Flickr2K_HR"),
    os.path.join(_HOME_TMP, "DIV2K_train_HR"),
    os.path.join(_HOME_TMP, "DIV2K_valid_HR"),
]

GENIMAGE_TINY_DIR = AUTODL_TMP
GENIMAGE_GENERATORS = [
    "imagenet_ai_0419_biggan",
    "imagenet_ai_0419_vqdm",
    "imagenet_ai_0424_sdv5",
    "imagenet_ai_0424_wukong",
    "imagenet_ai_0508_adm",
    "imagenet_glide",
    "imagenet_midjourney",
]

CALIB_DIRS = [
    os.path.join(_HOME,     "COCO",        "train2017"),
    os.path.join(_HOME,     "COCO",        "val2017"),
    os.path.join(_HOME_TMP, "DIV2K_train_HR"),
    os.path.join(_HOME_TMP, "DIV2K_valid_HR"),
]

# ==================== Chameleon 跨域验证 ====================
CHAMELEON_REAL = os.path.join(_HOME_TMP, "Chameleon", "test", "0_real")
CHAMELEON_FAKE = os.path.join(_HOME_TMP, "Chameleon", "test", "1_fake")

# ==================== 实验输出 ====================

EXP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments")

# 已训练好的 decoder checkpoint（来自 MAE_4 项目）
CKPT_PATH = os.path.join(_HOME, "MAE_4", "experiments", "best.pt")

# ==================== 图像参数 ====================

IMG_SIZE   = 256
PATCH_SIZE = 16
N_PATCHES  = (IMG_SIZE // PATCH_SIZE) ** 2   # 256

# ==================== 预训练 Backbone ====================

BACKBONE_NAME    = "vit_base_patch16_dinov3.lvd1689m"
BACKBONE_DIM     = 768    # ViT-B embed_dim
BACKBONE_WEIGHTS = None
BACKBONE_LAYERS  = [3, 7, 11]   # 浅层/中层/深层特征提取（0-indexed）

# ImageNet 归一化
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ==================== 多尺度频率分解 ====================

BLUR_SIGMAS = [8.0, 4.0, 2.0]   # sigma_0, sigma_1, sigma_2
BLUR_KERNEL = 17

# ==================== 频域 Mask ====================

MASK_RATIO     = 0.75
TARGET_BAND    = 1       # 默认 mask B_2（中高频/纹理）
N_EVAL_MASKS   = 8

# ==================== 轻量 Decoder ====================

DECODER_EMBED_DIM = 256
DECODER_DEPTH     = 4
DECODER_HEADS     = 8
MLP_RATIO         = 4.0

# ==================== 训练参数 ====================

BATCH_SIZE   = 128
EPOCHS       = 100
LR           = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP    = 1.0
NUM_WORKERS  = 12
LAMBDA_GRAM  = 0.1

# ==================== 频率响应参数 ====================

N_FREQ_BANDS      = 3         # B_1, B_2, B_3
N_STABILITY_MASKS = 8

# ==================== 多域退化探测参数 ====================

# JPEG 压缩探测
JPEG_QUALITY = 75

# 高斯模糊探测
DEGRADE_BLUR_SIGMA  = 2.0
DEGRADE_BLUR_KERNEL = 9

# 降采样-升采样探测
RESIZE_FACTOR = 0.5

# 多尺度加噪探测
NOISE_STDS = [0.01, 0.02, 0.05, 0.10]   # 4 个强度梯度

# 选择性融合 top 信号 (基于第一轮实验结果)
TOP_SIGNALS = ["noise_0.01_cos", "noise_0.02_cos", "noise_0.05_cos", "noise_0.10_cos",
               "jpeg_cos", "C", "freq_1_cos"]

# ==================== 评估参数 ====================

EVAL_BATCH      = 48    # JPEG + 多尺度噪声，backbone forward 更多
CONFORMAL_ALPHA = 0.05
GMM_K           = 1
