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

# ==================== 实验输出 ====================

EXP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments")

# ==================== 图像参数 ====================

IMG_SIZE   = 256
PATCH_SIZE = 16
N_PATCHES  = (IMG_SIZE // PATCH_SIZE) ** 2   # 256

# ==================== 预训练 Backbone ====================

BACKBONE_NAME    = "vit_base_patch16_dinov3.lvd1689m"
BACKBONE_DIM     = 768    # ViT-B embed_dim
# 预下载本地权重路径（None = 从 HuggingFace 下载）
# 运行 download_backbone.py 后填入路径，例如：
# BACKBONE_WEIGHTS = "/autodl-tmp/timm_weights/vit_base_patch16_dinov3.lvd1689m.pth"
BACKBONE_WEIGHTS = None
BACKBONE_LAYERS  = [3, 7, 11]   # 浅层/中层/深层特征提取（0-indexed）

# ImageNet 归一化（Backbone 预训练时使用的统计量）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ==================== 多尺度频率分解 ====================

BLUR_SIGMAS = [8.0, 4.0, 2.0]   # sigma_0, sigma_1, sigma_2
BLUR_KERNEL = 17                 # 高斯核大小（需足够覆盖 sigma=8）

# ==================== 频域 Mask（信号 A 训练） ====================

MASK_RATIO     = 0.75
TARGET_BAND    = 1       # 默认 mask B_2（中高频/纹理），0=B_1, 1=B_2, 2=B_3
N_EVAL_MASKS   = 8       # 信号 A 评估时不同 mask 数量

# ==================== 轻量 Decoder ====================

DECODER_EMBED_DIM = 256
DECODER_DEPTH     = 4
DECODER_HEADS     = 8
MLP_RATIO         = 4.0

# ==================== 5090 训练参数 ====================

BATCH_SIZE   = 128
EPOCHS       = 100
LR           = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP    = 1.0
NUM_WORKERS  = 12
LAMBDA_GRAM  = 0.1      # Gram matrix loss 权重

# ==================== 信号 B 参数 ====================

N_FREQ_BANDS = 3         # B_1, B_2, B_3

# ==================== 信号 C 参数 ====================

N_STABILITY_MASKS = 8    # 多 mask 稳定性评估的 mask 数量

# ==================== 评估参数 ====================

EVAL_BATCH      = 128
CONFORMAL_ALPHA = 0.05
GMM_K           = 1
