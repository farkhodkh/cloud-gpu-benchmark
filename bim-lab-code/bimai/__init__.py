"""NormaBIM: учебный конвейер «запрос → нормы → спецификация → агенты → BIM-команды»."""
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
DATA_DIR = PKG_DIR / "data"
NORMS_DIR = DATA_DIR / "norms"
GOLDEN_DIR = DATA_DIR / "golden"
