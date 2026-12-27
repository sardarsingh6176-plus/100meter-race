
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent

ASSETS_DIR = PROJECT_ROOT/'assets'
MODELS_DIR = PROJECT_ROOT/'models'
REPLAYS_DIR = PROJECT_ROOT/'replays'
VIDEOS_DIR = PROJECT_ROOT/'videos'
LOGS_DIR = PROJECT_ROOT/'logs'

def ensure_dirs():
    for folder in (ASSETS_DIR, MODELS_DIR, REPLAYS_DIR, VIDEOS_DIR, LOGS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    
   
STAGES = {
        "stage1_flat": {"timesteps": 2_500_000, "lr": 3e-4}, 
        "stage2a_slopes_turns": {"timesteps": 1_500_000, "lr": 1.5e-4},
        "stage2b_hurdles": {"timesteps": 1_500_000, "lr": 1e-4},
        "stage3_gauntlet": {"timesteps": 2_000_000, "lr": 5e-5}
}

MAX_EPISODE_STEPS = 4000
N_ENVS = 8

def xml_path(name):
    return ASSETS_DIR/f"{name}.xml"
def model_path(run_name, stage):
    return MODELS_DIR/f"{run_name}_{stage}.zip"
def vecnorm_path(run_name, stage):
    return MODELS_DIR/f"{run_name}_{stage}_vecnorm.pkl"
def replay_path(run_name):
    return REPLAYS_DIR/f"{run_name}.npz"


def require_file(path, label = "file"):
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty {label}: {p}")
    else:
        return p

def require_artifacts(items):
    for path, label in items:
        require_file(path, label)

def get_device(override=None):
    import torch
    if override is not None:
        dev = override.lower()
        if dev not in ("cpu", "cuda", "mps"):
            raise ValueError(f"Invalid device override: {override}")
        if dev == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on this system.")
        if dev == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available on this system.")
        return dev
    if torch.cuda.is_available():
        return "cuda" 
    else:
        return "cpu"
