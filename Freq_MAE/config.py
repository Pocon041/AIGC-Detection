import os

# ==================== 数据路径 ====================

TRAIN_DIRS = [
    r"D:\Flickr2K\Flickr2K_HR",
    r"D:\PNG_Dataset\DIV2K_train_HR",
]

GENIMAGE_TINY_DIR   = r"D:\Genimage-Tiny"
GENIMAGE_GENERATORS = [
    "imagenet_ai_0419_biggan",
    "imagenet_ai_0419_vqdm",
    "imagenet_ai_0424_sdv5",
    "imagenet_ai_0424_wukong",
    "imagenet_ai_0508_adm",
    "imagenet_glide",
    "imagenet_midjourney",
]

# 校准集额外目录（GenImage 各生成器 train/nature 由 collect_calib_paths 直接处理）
CALIB_DIRS = [
    r"D:\PNG_Dataset\DIV2K_train_HR",
    r"D:\PNG_Dataset\DIV2K_valid_HR",
]

# ==================== 实验输出 ====================

EXP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments")

# ==================== 图像参数 ====================

IMG_SIZE   = 256
PATCH_SIZE = 16     # patch 大小（像素）

# ==================== 频率分离参数 ====================

# 高斯模糊 σ（像素）：控制低/高频截止
# σ 越大，L 越模糊，H 包含越多中低频信息；σ 越小，H 越纯粹是高频噪声
BLUR_SIGMA  = 2.0
BLUR_KERNEL = 13    # 模糊核大小（必须为奇数，建议 ≥ 6*sigma+1）

# ==================== 模型架构（ViT 风格）====================

ENCODER_EMBED_DIM = 512
ENCODER_DEPTH     = 6
ENCODER_HEADS     = 8

DECODER_EMBED_DIM = 256
DECODER_DEPTH     = 4
DECODER_HEADS     = 8

MLP_RATIO = 4.0

# ==================== 训练参数 ====================

BATCH_SIZE   = 32
EPOCHS       = 200
LR           = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP    = 1.0
NUM_WORKERS  = 4

# ==================== 评估参数 ====================

EVAL_BATCH      = 16
CONFORMAL_ALPHA = 0.05   # FPR 上界：p_value < 0.05 判为 AI
