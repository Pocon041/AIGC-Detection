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

GENIMAGE_ROOT     = AUTODL_TMP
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

# ==================== 实验输出 ====================

EXP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments")

# ==================== 图像参数 ====================

IMG_SIZE   = 256
PATCH_SIZE = 16

# ==================== 频率分离 ====================

BLUR_SIGMA  = 2.0
BLUR_KERNEL = 13

# ==================== 空间 Masking ====================

MASK_RATIO   = 0.75   # 训练时 H patches 被 mask 的比例
N_EVAL_MASKS = 8      # NLL 评估时不同随机 mask 的数量，NLL 取均值

# ==================== 跨 mask 一致性评估 ====================

# 互补 mask 对的数量：每对 4 次 forward（2 真实 + 2 虚拟）
N_CONSISTENCY_PAIRS = 4

# ==================== 模型架构 ====================

ENCODER_EMBED_DIM = 512
ENCODER_DEPTH     = 6
ENCODER_HEADS     = 8

DECODER_EMBED_DIM = 256
DECODER_DEPTH     = 4
DECODER_HEADS     = 8

MLP_RATIO = 4.0

# ==================== 5090 训练参数 ====================

BATCH_SIZE   = 256
EPOCHS       = 200
LR           = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP    = 1.0
NUM_WORKERS  = 8
LAMBDA_SIGMA = 0.01   # sigma 正则化系数：惩罚 log_sigma 过大，迫使模型改善 mu 预测而非靠放大 sigma 降低 NLL

# ==================== 评估参数 ====================

EVAL_BATCH      = 64
CONFORMAL_ALPHA = 0.05
GMM_K           = 1    # COMB 联合密度估计的 GMM 分量数；K=1 等价于 Mahalanobis 距离
