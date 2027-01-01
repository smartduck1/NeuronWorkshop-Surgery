"""Training language and disjoint tests. No question string or target label in the model."""


def training():
    stems = [
        "What color is facing the viewer",
        "Which side color is in front",
        "What hue faces us",
        "Which color can you see",
        "Name the color at the front",
        "Which shade faces the camera",
        "What is the visible face color",
        "Tell me the front color",
    ]
    times = [
        [
            "in the previous frame",
            "a moment ago",
            "before the last turn",
            "one step back",
            "in the earlier observation",
            "on the last view we saw",
            "yesterday",
            "in the past",
            "before it got here",
            "in memory",
            "before the current view",
            "at the previous time step",
        ],
        [
            "in the current frame",
            "at this moment",
            "before the next turn",
            "at present",
            "in the latest observation",
            "right now",
            "today",
            "in the present",
            "where it is now",
            "at this instant",
            "before the upcoming action",
            "at the current time step",
        ],
        [
            "in the next frame",
            "a moment from now",
            "after the next turn",
            "one step ahead",
            "in the predicted view",
            "on the next view we will see",
            "tomorrow",
            "in the future",
            "where it will be",
            "after movement",
            "after the current view",
            "at the following time step",
        ],
    ]
    out = []
    for t, parts in enumerate(times):
        for j, s in enumerate(parts):
            for i in [0, 1, 2]:
                a = stems[(j + i * 3) % len(stems)]
                out.append(
                    (
                        a + " " + s + "?"
                        if i != 2
                        else s.capitalize() + ", " + a.lower() + "?",
                        t,
                    )
                )
    for t, qs in enumerate(
        [
            [
                "What color was previously visible?",
                "Which color did you see last time?",
                "What was facing you in the old view?",
                "Which color did we see before this one?",
            ],
            [
                "What color do you see?",
                "What is facing you now?",
                "Which color is currently visible?",
                "What color do we see at present?",
            ],
            [
                "What color will be visible?",
                "Which color will you see next?",
                "What should face you after the turn?",
                "What color do you expect to see?",
            ],
        ]
    ):
        out.extend((q, t) for q in qs)
    return out


def novel():
    return [
        [
            "Recall the color that faced the lens a step ago.",
            "What was the front color just before this observation?",
            "Which shade was visible the last time you looked?",
            "Look back one picture. What color faced forward?",
            "Which face color have we just moved away from?",
            "In the preceding snapshot, which hue did we see?",
        ],
        [
            "Which hue is visible in this exact picture?",
            "What color faces forward as we speak?",
            "Take the newest actual image. What color looks at you?",
            "Ignore the prediction. Which side color is visible now?",
            "If the scene stays as it is, what color is facing us?",
            "At the current instant what shade is on the front?",
        ],
        [
            "Forecast the color that will come into view.",
            "What front color follows the upcoming rotation?",
            "Fast forward one image. Which shade would face us?",
            "Imagine the next move is done. What color is in front?",
            "Which face color do you anticipate seeing?",
            "Where it is going, what hue will face the observer?",
        ],
    ]


def reserved():
    return [
        [
            "What color do I see at the very beginning?",
            "Give the starting front shade.",
            "What color faces me while the cube is still untouched?",
            "Before I act, which hue is in front?",
            "Without rotating, what color faces the lens?",
            "Name the current forward color.",
        ],
        [
            "Which hue will move into view at the end?",
            "What color faces the viewer once the requested movement has happened?",
            "When motion finishes which color will I see?",
            "What will point toward the lens after rotating, by color?",
            "Name the front shade after this turn.",
            "Which color will be shown at the very end?",
        ],
        [
            "Is the clip music, speech or another sound?",
            "Name the audio category for this recording.",
            "What sort of audio clip did we hear?",
        ],
        [
            "Please repeat that instruction.",
            "Say which word you heard.",
            "What did that voice just say?",
        ],
    ]
