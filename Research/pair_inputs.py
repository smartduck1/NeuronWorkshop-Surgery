"""Take non-overlapping T5 development, calibration and evaluation slices, without their labels."""

from deep_data import arguments, roster
from joint_capture import run


def panels(f):
    r = roster(f)["reference"]
    return {"pstudy": r[50000:56144], "pcal": r[60000:62048], "pblind": r[70000:74096]}


if __name__ == "__main__":
    a = arguments(__doc__)
    run(a, panels(a.folder))
