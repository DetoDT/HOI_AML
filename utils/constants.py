"""Paths and dataset constants shared by the whole project."""

from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
DEXYCB_DIR = DATASET_DIR / "dexycb"
CALIBRATION_DIR = DEXYCB_DIR / "calibration"
OBJECT_MODELS_DIR = DEXYCB_DIR / "models"
MANO_DIR = DATASET_DIR / "mano"
CHECKPOINT_DIR = ROOT / "checkpoints"

# Experiments
SEED = 42
WANDB_PROJECT = "hoi-aml"

# Input images
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480
CROP_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# DexYCB: the project uses subject 01 only (100 scenes, 8 synchronized cameras)
SUBJECT = "20200709-subject-01"
NUM_SCENES = 100
SERIALS = (
    "836212060125",
    "839512060362",
    "840412060917",
    "841412060263",
    "932122060857",
    "932122060861",
    "932122061900",
    "932122062010",
)

# The 20 DexYCB objects, keyed by the YCB id used in meta.yml.
# 051_large_clamp (id 19) has a mesh and a toolkit entry, but it is not one of the 20 objects.
YCB_CLASSES = {
    1: "002_master_chef_can",
    2: "003_cracker_box",
    3: "004_sugar_box",
    4: "005_tomato_soup_can",
    5: "006_mustard_bottle",
    6: "007_tuna_fish_can",
    7: "008_pudding_box",
    8: "009_gelatin_box",
    9: "010_potted_meat_can",
    10: "011_banana",
    11: "019_pitcher_base",
    12: "021_bleach_cleanser",
    13: "024_bowl",
    14: "025_mug",
    15: "035_power_drill",
    16: "036_wood_block",
    17: "037_scissors",
    18: "040_large_marker",
    20: "052_extra_large_clamp",
    21: "061_foam_brick",
}
NUM_OBJECTS = len(YCB_CLASSES)
# YCB id -> contiguous index in [0, 20), used as "obj_id" everywhere in the code
YCB_ID_TO_OBJ_ID = {ycb_id: i for i, ycb_id in enumerate(YCB_CLASSES)}

# Hand
NUM_VERTICES = 778
NUM_JOINTS = 21
NUM_MANO_ROTATIONS = 16  # global orientation + 15 finger joints
WRIST = 0
JOINT_NAMES = (
    "wrist",
    "thumb_mcp", "thumb_pip", "thumb_dip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "little_mcp", "little_pip", "little_dip", "little_tip",
)
JOINT_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
# MANO vertices that DexYCB uses as fingertips (thumb to little).
# smplx and HaMeR use different ones: replace them before computing joint metrics.
TIP_VERTICES = {
    "right": (745, 317, 444, 556, 673),
    "left": (745, 317, 445, 556, 673),
}

# Hand-object contact threshold, in meters
CONTACT_THRESHOLD = 0.005
