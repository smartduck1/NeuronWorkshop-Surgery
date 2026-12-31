"""Portable Neuron Workshop. The model adapters load their optional dependencies lazily."""

__version__ = "208.0.0"
__all__ = ["Project", "ArchiveProject", "open_model", "evaluate", "Resident", "LayerAtlas", "TorchProgram", "Workbench", "checkout", "preview", "__version__"]


def __getattr__(name):
    if name == "Project":
        from .history import Project
        return Project
    if name=="LayerAtlas":
        from .density import LayerAtlas
        return LayerAtlas
    if name=="Workbench":
        from .workbench import Workbench
        return Workbench
    if name=="ArchiveProject":
        from .archive import ArchiveProject
        return ArchiveProject
    if name in ("Resident","TorchProgram","checkout"):
        from . import resident
        return getattr(resident,name)
    if name == "preview":
        from .probe import preview
        return preview
    if name == "open_model":
        from .formats import open_model
        return open_model
    if name == "evaluate":
        from .evaluation import evaluate
        return evaluate
    raise AttributeError(name)
