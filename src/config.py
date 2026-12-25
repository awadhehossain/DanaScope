# Shared settings and paths for the whole project.
from pathlib import Path

# Project root = the folder that holds src/, models/, data/ ...
ROOT = Path(__file__).resolve().parents[1]

# Data folders 
RAW_WINGBEATS = ROOT / "data" / "raw" / "wingbeats"
METADATA_DIR = ROOT / "data" / "metadata"
FEATURES_DIR = ROOT / "data" / "features"

METADATA_WINGBEATS = METADATA_DIR / "metadata_wingbeats.csv"
FEATURES_CSV = FEATURES_DIR / "features.csv"

# Results folders 
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "saved_models"

# Audio settings 
SR = 8000              # sampling rate (Hz) of every clip
CLIP_SAMPLES = 5000    # 0.625 s at 8 kHz

# Sampling and splitting
N_PER_SPECIES = 5000   # clips taken from each species
SEED = 42              # same random choice for the whole team
TEST_SIZE = 0.2        # 80/20 train/test split

# Species
# keyword found in the folder name -> label used everywhere in the project
SPECIES_KEYWORDS = {
    "aegypti": "Ae. aegypti",
    "albopictus": "Ae. albopictus",
    "arabiensis": "An. arabiensis",
    "gambiae": "An. gambiae",
    "quinquefasciatus": "Cu. quinquefasciatus",
    "pipiens": "Cu. pipiens",
}
AEDES = {"Ae. aegypti", "Ae. albopictus"}   # the dengue carriers