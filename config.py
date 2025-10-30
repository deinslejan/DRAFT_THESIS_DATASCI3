"""
Central configuration for the ASL Translation Thesis project.
All paths are relative to the project root directory.
"""
import os

# Get the absolute path of the project's root directory
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# ============================================================================
# DATA & MODEL PATHS
# ============================================================================

# --- Input Data ---
# Absolute paths to your external data
DATA_BASE_DIR = 'd:/ASL' # Use the original base directory for your data
VIDEO_DIRS = [
    os.path.join(DATA_BASE_DIR, 'NOUNS', 'ALL'),
    os.path.join(DATA_BASE_DIR, 'VERBS', 'ALL')
]
DATASET_JSON = os.path.join(DATA_BASE_DIR, 'dataset.json')
T5_TRAINING_DATA_PATH = os.path.join(DATA_BASE_DIR, 'asl_medical_sentences_comprehensive.csv')

# --- Input Models (Pre-trained) ---
# Absolute path to your I3D weights
I3D_WEIGHTS_PATH = os.path.join(DATA_BASE_DIR, 'I3D_baseline', 'weights', 'rgb_charades.pt')

# --- Processed Data & Output Models (These can stay inside your new project) ---
MODELS_DIR = os.path.join(BASE_DIR, 'models') # BASE_DIR is your new project root
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
T5_MODEL_OUTPUT_DIR = os.path.join(MODELS_DIR, 't5_model')

# --- Key Output Files ---
FEATURES_OUTPUT_FILE = os.path.join(PROCESSED_DATA_DIR, 'i3d_features.pkl')
TRAIN_TEMPLATES_FILE = os.path.join(PROCESSED_DATA_DIR, 'train_templates_multi.pkl')
EVALUATION_RESULTS_FILE = os.path.join(RESULTS_DIR, 'evaluation_results.json')
METRICS_OUTPUT_FILE = os.path.join(RESULTS_DIR, 'translation_metrics.json')


# ============================================================================
# I3D FEATURE EXTRACTION SETTINGS
# ============================================================================
NUM_FRAMES = 64  # Number of frames to sample from each video
I3D_FEATURE_DIM = 1024  # I3D feature dimensionality

# ============================================================================
# DTW CLASSIFICATION SETTINGS
# ============================================================================
TOP_K_VALUES = [1, 3, 5]
USE_FASTDTW = True
USE_STANDARD_DTW = False
SAKOE_CHIBA_RADIUS = 10
DBA_MAX_ITERATIONS = 10
DBA_CONVERGENCE_THRESHOLD = 1e-4
TEMPLATE_METHOD = 'dba'

# --- Multi-Template Settings ---
NUM_TEMPLATES_PER_CLASS = 3  # k for k-means
RANDOM_SEED = 42             # For k-means reproducibility

# ============================================================================
# SOV DATASET CREATION SETTINGS
# ============================================================================
SOV_SAMPLES_PER_COMBO = 10   # Number of samples per valid S-O-V combo
SOV_TRAIN_RATIO = 0.8
SOV_VAL_RATIO = 0.1
# Note: Test ratio is implied as (1 - 0.8 - 0.1) = 0.1

# ============================================================================
# T5 TRANSLATION SETTINGS
# ============================================================================
T5_MODEL_NAME = 't5-base'
T5_NUM_EPOCHS = 15
T5_BATCH_SIZE = 2
T5_GRADIENT_ACCUMULATION_STEPS = 4
T5_LEARNING_RATE = 3e-4
T5_MAX_INPUT_LENGTH = 128
T5_MAX_TARGET_LENGTH = 64
T5_NUM_BEAMS = 4
T5_TEMPERATURE = 0.7

# ============================================================================
# LOGGING AND DISPLAY
# ============================================================================
VERBOSE = True
SHOW_SAMPLE_PREDICTIONS = 5