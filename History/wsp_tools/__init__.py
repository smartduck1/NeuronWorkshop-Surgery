"""Historical research modules. Import a specific tool to use it."""
from pathlib import Path
__path__.append(str(Path(__file__).resolve().parents[2]/"NeuronWorkshop"/"wsp_tools"))
