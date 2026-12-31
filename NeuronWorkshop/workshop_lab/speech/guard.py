"""Restrict class changes to an explicit group in a pair of ONNX classifiers."""
from workshop_core.graph import guard_classes


def guard(original,candidate,*,allowed,output=None,margin=1e-4):
    """Compile into ONNX. Use identical class order and check held-out behavior after baking."""
    return guard_classes(original,candidate,allowed,output=output,margin=margin)


__all__=["guard"]
