"""Training language and independent queries. Reserved prompts have no scene-specific targets in the inference code."""


def binding():
    sides = ["left", "middle", "right", "top", "bottom"]
    variants = [
        ["left", "far left", "leftmost", "left-hand", "left side"],
        ["middle", "center", "central", "centre", "middle one"],
        ["right", "far right", "rightmost", "right-hand", "right side"],
        ["top", "upper", "highest", "very top", "topmost"],
        ["bottom", "lower", "lowest", "very bottom", "bottommost"],
    ]
    pos = []
    for k, words in enumerate(variants):
        for i, s in enumerate(words):
            if i in (0, 1, 4):
                ts = [
                    f"What color is on the {s}?",
                    f"What color is the object on the {s}?",
                    f"Which hue do you see at the {s}?",
                    f"What colour is at the {s}?",
                    f"Name the color at the {s}.",
                ]
            else:
                ts = [
                    f"Which color is the {s} shape?",
                    f"What color is the {s} object?",
                    f"What shade is the {s} one?",
                    f"Tell me the hue of the {s} item.",
                ]
            pos.extend((q, k) for q in ts)
    from learn_thought195 import QUESTIONS

    omit = sum(QUESTIONS, []) + [
        "Which shape is on the left?",
        "What color is the sky?",
        "Which item is closest to an edge?",
        "What is above the tree?",
        "How many objects are there?",
        "Name a color.",
        "What is the time?",
        "Is the tree green?",
        "What is on the left?",
        "What is in the center?",
        "Where is the red object?",
        "What shape is on the right?",
        "Which side is blue?",
        "Count the objects.",
        "Which boundary does the drawing approach?",
        "What color is the apple?",
        "Explain this picture.",
        "Does this look right?",
        "Can you move this to the top?",
        "What do you see?",
    ]
    return pos + [(q, 5) for q in omit]


def blind_binding():
    return [
        [
            "Looking left, which hue is visible?",
            "What shade does the far-left figure have?",
            "Tell me the left object’s color.",
            "Give the color of the leftmost figure.",
        ],
        [
            "What colour do you see in the centre?",
            "In the middle, what is the color?",
            "How is the central symbol colored?",
            "Name the hue in the very center.",
        ],
        [
            "Tell me the colour on the right.",
            "What shade does the rightmost figure have?",
            "On the far right, what color appears?",
            "The symbol to your right is what hue?",
        ],
        [
            "What color appears at the very top?",
            "Which hue is the highest figure?",
            "Name the color of the upper symbol.",
            "What shade is above the others?",
        ],
        [
            "Give me the bottom color.",
            "Which hue is lowest in the picture?",
            "The lower figure has what color?",
            "What shade is below the others?",
        ],
        [
            "Which margin is smallest horizontally?",
            "Do you see more room above or below?",
            "What number follows nine?",
            "Which shape sits in the middle?",
            "Tell me about your painting.",
            "How many colors did you use?",
        ],
    ]


def styles():
    domains = [
        [
            "a mountain lake",
            "peaks reflected in water",
            "a landscape",
            "a peaceful lake",
            "a mountain range at sunset",
            "a lake at dawn",
            "a valley with a sun",
            "a misty mountain vista",
        ],
        [
            "a ringed planet",
            "an alien world in space",
            "a planet in orbit",
            "a view of Saturn",
            "a distant planet",
            "a cosmic world with rings",
            "a giant moon in space",
            "a world in the stars",
        ],
        [
            "a glowing spiral",
            "a luminous vortex",
            "a swirl of ribbons",
            "an abstract whirlpool",
            "a spiral of light",
            "a cosmic flower",
            "a twisting mandala",
            "a dream of flowing curves",
        ],
    ]
    swatches = [
        ["amber", "warm orange", "golden", "fiery sunset"],
        ["blue", "teal", "cold cyan", "ocean blue"],
        ["pink", "purple", "violet", "magenta"],
    ]
    pos = ["left", "middle", "right"]
    for k, family in enumerate(domains):
        for j, item in enumerate(family):
            for i in range(3):
                for l, p in enumerate(pos):
                    c = swatches[i][(j + l) % 4]
                    q = [
                        f"Dream of {item} in {c}, on the {p}.",
                        f"Imagine {item} on the {p} in {c} tones.",
                        f"Paint {item} in {c} with a focal point on the {p}.",
                        f"Picture {item}, {c}, {p}.",
                    ][(j + i + l) % 4]
                    yield q, [k, i, l]


def blind_event():
    return [
        [
            "Right before acting, which painted face looks at me?",
            "What hue does the camera capture on the stationary block?",
            "At the moment, identify the visible front color.",
            "Skip the action and report the color in view.",
            "What is facing the lens by color in frame one?",
            "While we wait, what is the nearest face color?",
        ],
        [
            "Which colored face comes out at the front after that instruction?",
            "Apply the heard motion and tell me the final hue.",
            "Which color faces the lens in the resulting view?",
            "Having turned it, what color am I looking at?",
            "Which hue would come around once you make that move?",
            "Look one move ahead and report the nearest color.",
        ],
        [
            "What kind of recording did you listen to?",
            "Categorize the audio into music, sounds or speech.",
        ],
        [
            "Quote the word from the voice recording.",
            "What command did the person just give?",
        ],
    ]
