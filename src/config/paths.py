from pathlib import Path

# ROOT is the root of the project (2 levels up from src/config/paths.py)
ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"

def get_model_output_dirs(model_name):
    """
    Returns a dictionary of paths for a specific model's outputs.
    Automatically creates the directories if they don't exist.
    """
    base = RESULTS_DIR / "models" / model_name
    
    dirs = {
        "base": base,
        "plots": base / "plots",
        "data": base / "data",
        "metrics": base / "metrics",
    }
    
    # Create directories
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        
    return dirs

def get_checkpoint_dir(model_name):
    """
    Returns the checkpoint directory for a specific model.
    """
    cp_dir = CHECKPOINT_DIR / model_name
    cp_dir.mkdir(parents=True, exist_ok=True)
    return cp_dir
