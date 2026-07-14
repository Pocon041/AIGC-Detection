import os

# ==================== 环境路径 ====================

_HOME      = os.path.expanduser("~")
_HOME_TMP  = os.path.join(_HOME, "autodl-tmp")
AUTODL_TMP = "/autodl-tmp"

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

# ==================== DDA-COCO 跨域验证 ====================
DDA_COCO_DIR     = os.path.join(_HOME, "DDA-COCO")
DDA_COCO_REAL    = os.path.join(_HOME, "COCO", "val2017")
DDA_COCO_GENERATORS = [
    "FLUX.1", "sd-vae-ft-ema", "sd-vae-ft-mse",
    "sdxl-vae", "stable-diffusion-2-1", "stable-diffusion-3.5-large",
]

# ==================== 实验输出 ====================
EXP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments")

# ==================== 图像参数 ====================
IMG_SIZE   = 256
PATCH_SIZE = 16
N_PATCHES  = (IMG_SIZE // PATCH_SIZE) ** 2   # 256

# ==================== Backbone ====================
BACKBONE_NAME    = "vit_base_patch16_dinov3.lvd1689m"
BACKBONE_DIM     = 768
BACKBONE_WEIGHTS = None

# 中间层 hook 点 (0-indexed, DINOv2 ViT-B 共 12 block: 0-11)
HOOK_LAYERS = [2, 5, 8, 11]

# ImageNet 归一化
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ==================== 跨层预测器 ====================
PREDICTOR_EMBED_DIM = 256
PREDICTOR_DEPTH     = 2
PREDICTOR_HEADS     = 8
PREDICTOR_MLP_RATIO = 4.0

# 跨层预测对: (source_layer, target_layer)
PREDICTOR_PAIRS = [(2, 11), (5, 11), (8, 11)]

# ==================== 训练参数 ====================
BATCH_SIZE   = 128
EPOCHS       = 80
LR           = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP    = 1.0
NUM_WORKERS  = 12
LAMBDA_COS   = 1.0

# ==================== 评估参数 ====================
EVAL_BATCH = 64
GMM_K      = 1
