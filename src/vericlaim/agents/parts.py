"""Shared vocabulary for visually reported and estimated vehicle parts."""

from enum import StrEnum
from unicodedata import normalize


class Part(StrEnum):
    FRONT_BUMPER = "front_bumper"
    REAR_BUMPER = "rear_bumper"
    HOOD = "hood"
    TRUNK = "trunk"
    ROOF = "roof"
    WINDSCREEN = "windscreen"
    REAR_WINDOW = "rear_window"
    SIDE_WINDOW = "side_window"
    FRONT_LEFT_DOOR = "front_left_door"
    FRONT_RIGHT_DOOR = "front_right_door"
    REAR_LEFT_DOOR = "rear_left_door"
    REAR_RIGHT_DOOR = "rear_right_door"
    FRONT_LEFT_WING = "front_left_wing"
    FRONT_RIGHT_WING = "front_right_wing"
    REAR_LEFT_WING = "rear_left_wing"
    REAR_RIGHT_WING = "rear_right_wing"
    HEADLIGHT = "headlight"
    TAILLIGHT = "taillight"
    MIRROR = "mirror"
    WHEEL = "wheel"
    OTHER = "other"


PART_SIDES = {
    Part.FRONT_BUMPER: "front", Part.HOOD: "front", Part.WINDSCREEN: "front", Part.HEADLIGHT: "front",
    Part.REAR_BUMPER: "rear", Part.TRUNK: "rear", Part.REAR_WINDOW: "rear", Part.TAILLIGHT: "rear",
    Part.ROOF: "top",
    Part.FRONT_LEFT_DOOR: "left", Part.REAR_LEFT_DOOR: "left",
    Part.FRONT_LEFT_WING: "left", Part.REAR_LEFT_WING: "left",
    Part.FRONT_RIGHT_DOOR: "right", Part.REAR_RIGHT_DOOR: "right",
    Part.FRONT_RIGHT_WING: "right", Part.REAR_RIGHT_WING: "right",
}

PART_ALIASES = {
    "pare chocs avant": Part.FRONT_BUMPER, "pare chocs arriere": Part.REAR_BUMPER, "capot": Part.HOOD,
    "coffre": Part.TRUNK, "toit": Part.ROOF, "pare brise": Part.WINDSCREEN, "windshield": Part.WINDSCREEN,
    "lunette arriere": Part.REAR_WINDOW, "vitre laterale": Part.SIDE_WINDOW,
    "phare": Part.HEADLIGHT, "feu avant": Part.HEADLIGHT, "feu arriere": Part.TAILLIGHT,
    "tail light": Part.TAILLIGHT, "retroviseur": Part.MIRROR, "roue": Part.WHEEL, "jante": Part.WHEEL,
}
for position, french_position in (("front", "avant"), ("rear", "arriere")):
    for side, french_side in (("left", "gauche"), ("right", "droite")):
        door, wing = Part(f"{position}_{side}_door"), Part(f"{position}_{side}_wing")
        PART_ALIASES[f"portiere {french_position} {french_side}"] = door
        PART_ALIASES[f"porte {french_position} {french_side}"] = door
        PART_ALIASES[f"aile {french_position} {french_side}"] = wing
        PART_ALIASES[f"{position} {side} fender"] = wing


def part_from_label(label: str) -> Part:
    plain = normalize("NFKD", label.casefold()).encode("ascii", errors="ignore").decode("ascii")
    words = " ".join(plain.replace("-", " ").replace("_", " ").split())
    try:
        return Part(words.replace(" ", "_"))
    except ValueError:
        return PART_ALIASES.get(words, Part.OTHER)
