import yaml
from pathlib import Path

def load_config():
    root_dir = Path(__file__).resolve().parent.parent.parent.parent
    config_path = root_dir / "config" / "main.yaml"
    
    with open(config_path, "r") as f:
        return yaml.safe_load(f)