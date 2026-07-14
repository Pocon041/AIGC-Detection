import os

# ==================== AutoDL 环境路径 ====================
# 约定：COCO 在 ~/COCO/，其余数据集在 /autodl-tmp/

_HOME        = os.path.expanduser("~")          # /root
_HOME_TMP    = os.path.join(_HOME, "autodl-tmp") # ~/autodl-tmp：用户数据（Flickr2K、DIV2K）
AUTODL_TMP   = "/autodl-tmp"                     # /autodl-tmp：系统级（GenImage 生成器）

TRAIN_DIRS = [
    os.path.join(_HOME,     "COCO",    "train2017"),          # /root/COCO/train2017
    os.path.join(_HOME_TMP, "Flickr2K", "Flickr2K_HR"),       # ~/autodl-tmp/Flickr2K/Flickr2K_HR
    os.path.join(_HOME_TMP, "DIV2K_train_HR"),                 # ~/autodl-tmp/DIV2K_train_HR
    os.path.join(_HOME_TMP, "DIV2K_valid_HR"),                 # ~/autodl-tmp/DIV2K_valid_HR
]

# GenImage 生成器直接在 /autodl-tmp/ 下，无中间层
GENIMAGE_ROOT     = AUTODL_TMP
GENIMAGE_TINY_DIR = AUTODL_TMP                           # /autodl-tmp/{generator}/train/nature/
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
    os.path.join(_HOME,     "COCO",        "train2017"),   # 训练数据（模型见过，NLL 低）
    os.path.join(_HOME,     "COCO",        "val2017"),     # 未训练（NLL 接近 val 分布）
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
N_EVAL_MASKS = 8      # 评估时不同随机 mask 的数量，NLL 取均值

# ==================== 模型架构 ====================

ENCODER_EMBED_DIM = 512
ENCODER_DEPTH     = 6
ENCODER_HEADS     = 8

DECODER_EMBED_DIM = 256
DECODER_DEPTH     = 4
DECODER_HEADS     = 8

MLP_RATIO = 4.0

# ==================== 5090 训练参数 ====================
# RTX 5090 32GB VRAM，可大幅提升 batch size 和 worker 数

BATCH_SIZE   = 256    # 5090 显存充裕，保守估计 ~4GB 显存占用
EPOCHS       = 200
LR           = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP    = 1.0
NUM_WORKERS  = 8      # AutoDL 通常 8 核 CPU

# ==================== 评估参数 ====================

EVAL_BATCH      = 64
CONFORMAL_ALPHA = 0.05
