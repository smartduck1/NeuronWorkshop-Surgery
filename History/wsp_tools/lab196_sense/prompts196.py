"""Calibration language is distinct from every evaluation question."""

from base196 import *


def curriculum():
    first = [
        "Which color is nearest us initially?",
        "What color do you see in front right now?",
        "Before any turns, which color points toward you?",
        "Which cube face color is currently visible straight ahead?",
        "Name the initial front color.",
        "What color faces you in the original picture?",
        "Prior to movement, what is the front color?",
        "Which color is on the near side at the start?",
        "Before it rotates, which colored side is facing forward?",
        "Tell me the color pointing at the viewer now.",
    ]
    last = [
        "Which color ends up nearest us?",
        "Predict the front color once the cube has moved.",
        "After it moves, what color points toward the camera?",
        "What color appears on the front when the turn finishes?",
        "Which colored face will be nearest you afterwards?",
        "What color faces us following the rotation?",
        "Which side color is in front after you rotate it?",
        "Which face color will the viewer see after it spins?",
        "What new color will point toward us?",
        "Tell me the final forward color.",
    ]
    kind = [
        "What type of audio is this?",
        "Is the recording music, speech or a sound?",
        "Classify the sounds you hear.",
        "Is this a voice, music or an environmental sound?",
    ]
    word = [
        "Repeat what you heard.",
        "Identify the spoken instruction.",
        "What word was said out loud?",
        "What did the person tell you to do?",
    ]
    return [first, last, kind, word]


def tests():
    return [
        [
            "What color faces forward in the starting view?",
            "Which color was closest before the cube moved?",
            "Identify the original face color.",
        ],
        [
            "What color is nearest after completing the movement?",
            "Give the color facing forward at the end.",
            "Following the spin, what color is facing the observer?",
        ],
        ["What sort of recording is playing?"],
        ["Repeat the word you just heard."],
    ]
