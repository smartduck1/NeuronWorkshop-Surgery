"""Only the brief and the object inventory are sent to the planner. Relations are for independent scoring."""

from base195 import *

CASES = [
    (
        "harbor",
        "Arrange the yellow moon above the pink heart. Place the fish to the left of the heart and the star to its right, all three on the same row. The cloud belongs below the heart. Align moon, heart and cloud vertically.",
        "yellow-moon-148 pink-heart-136 orange-fish-172 teal-star-142 blue-cloud-148",
        "0U1 2L1 1L3 2Y1 1Y3 1U4 0X1 1X4",
    ),
    (
        "kite",
        "Make a square of four icons. In the upper row put the bolt left of the apple. Below them put the ring left of the flower. Stack the bolt directly over the ring.",
        "red-apple-185 blue-ring-158 purple-bolt-156 yellow-flower-179",
        "2L0 1L3 2U1 0U3 2Y0 1Y3 2X1 0X3",
    ),
    (
        "stair",
        "Create a staircase rising from left to right. Start low with a cloud, then the drop, then the tree, with a star at the highest end.",
        "green-tree-130 blue-drop-132 yellow-star-138 pink-cloud-156",
        "3L1 1L0 0L2 1U3 0U1 2U0",
    ),
    (
        "sail",
        "A tree is centered between a diamond on the left and the moon on the right. Keep all three at the same height. Float a star directly above the tree and place an apple below the tree.",
        "red-apple-106 yellow-star-126 pink-diamond-142 green-tree-178 teal-moon-154",
        "2L3 3L4 2Y3 3Y4 1U3 3U0 1X3 0X3",
    ),
    (
        "towers",
        "Two columns. Stack the red heart, yellow bolt, and purple flower down the left side. On the right, the green apple sits over the blue fish which sits over the orange ring. Match heights across rows.",
        "blue-fish-143 purple-flower-132 orange-ring-128 red-heart-142 green-apple-140 yellow-bolt-126",
        "3U5 5U1 4U0 0U2 3L4 5L0 1L2 3Y4 5Y0 1Y2 3X5 4X0",
    ),
    (
        "shelter",
        "Build a triangle. The moon should be above and horizontally between the fish and the tree. Put the fish and tree on one level, fish on the right.",
        "teal-moon-202 orange-fish-182 green-tree-196",
        "0U1 0U2 2L0 0L1 1Y2",
    ),
    (
        "crown",
        "Put the heart below a straight row of three objects. The flower is first, the sun-like ring in the middle and the bolt last. Align the heart with the ring.",
        "blue-bolt-161 pink-flower-165 red-heart-206 yellow-ring-169",
        "1L3 3L0 3Y1 3Y0 3U2 3X2",
    ),
    (
        "pair",
        "The star and fish are in a vertical line on the right, with the star below the fish. Put the heart directly over the cloud on the left. The two upper objects should be level and so should the two lower ones.",
        "pink-star-177 teal-cloud-199 red-heart-202 yellow-fish-177",
        "3U0 2U1 2L3 1L0 3X0 2X1 2Y3 1Y0",
    ),
    (
        "tilt",
        "A descending diagonal of four icons. From highest left to lowest right the order is tree, flower, heart, diamond.",
        "purple-diamond-142 pink-flower-136 green-tree-126 red-heart-128",
        "2L1 1L3 3L0 2U1 1U3 3U0",
    ),
    (
        "cross",
        "Place the diamond in the center. Put a drop above it, a fish below it, a flower to its left, and a moon to its right. Make a symmetric plus sign.",
        "blue-drop-142 teal-diamond-166 orange-fish-147 yellow-moon-158 pink-flower-148",
        "0U1 1U2 4L1 1L3 0X1 2X1 4Y1 3Y1",
    ),
    (
        "shelf",
        "On the bottom row, arrange the star, apple and flower from left to right. Put the ring directly above the star and the cloud directly above the flower. Keep the ring and cloud level.",
        "purple-flower-177 green-apple-145 yellow-star-174 blue-cloud-191 orange-ring-186",
        "2L1 1L0 4U2 3U0 2Y1 1Y0 4Y3 4X2 3X0",
    ),
    (
        "boat",
        "Put a fish at the lowest point, directly under a heart. The ring belongs left of the heart and right of the tree. Put the star on the far right. Align all objects except the fish in one horizontal row.",
        "pink-fish-170 yellow-star-146 green-tree-142 orange-ring-128 red-heart-148",
        "4U0 0X4 2L3 3L4 4L1 2Y3 3Y4 4Y1",
    ),
]


def panels():
    result = []
    for name, text, items, rules in CASES:
        obj = []
        for item in items.split():
            color, shape, size = item.split("-")
            obj.append(dict(shape=shape, color=color, size=int(size)))
        result.append(
            (name, dict(width=640, height=448, brief=text, objects=obj), rules.split())
        )
    return result


if __name__ == "__main__":
    write("briefs.json", {k: v for k, v, _ in panels()})
    write("judge.json", {k: s for k, _, s in panels()})
