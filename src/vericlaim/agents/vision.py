"""Structured damage observations from image pixels."""

from collections.abc import Callable
from typing import Literal

import dspy
from pydantic import BaseModel

from vericlaim.agents.parts import Part
from vericlaim.schemas import Probability

View = Literal["front", "rear", "left", "right", "top", "interior", "unknown"]
DamageSeverity = Literal["none", "minor", "moderate", "major"]


class DamageDescription(BaseModel):
    view: View
    damage_present: bool
    parts: list[Part]
    severity: DamageSeverity
    is_photograph: bool
    confidence: Probability


class DescribeDamage(dspy.Signature):
    """Describe visible vehicle damage using only the image.

    Drawings can indicate damage with a highlighted region or crack marks.
    Distinguish those annotations from ordinary vehicle features like panel
    boundaries, tires and reflections. List only damaged parts. Use the
    vehicle's own left and right sides. In a level side profile, a vehicle
    facing image-left shows its left side and one facing image-right shows
    its right side. Identify the front by a recognizable hood, grille or
    headlights. The first door behind the windshield is the front door.

    In a simplified side-profile diagram without distinctive front or rear
    details, use the conventional left-facing orientation and lower the
    confidence. Sloping outlines alone do not establish orientation. If
    only one distinct door is depicted, use the front door. Identify a rear
    door only when a separate door is identifiable ahead of it. Do not infer
    a separate front door from angled glazing alone. For a photograph with
    unclear orientation, use unknown.

    In schematics, a region callout identifies the exterior assembly it
    covers. A door includes its upper window area. If a symbolic damage mark
    is over a door's window area, identify the door assembly unless the
    illustration specifically shows damaged glass, such as shattered or
    missing glass. Color fills and abstract marks alone do not identify glass.

    Severity is none for no visible damage, minor for small cosmetic marks,
    moderate for clear damage localized to one or a few panels, and major
    for extensive deformation, widespread damage or visible structural damage.
    Set is_photograph to false for drawings, diagrams and rendered illustrations.
    """

    image: dspy.Image = dspy.InputField()
    damage: DamageDescription = dspy.OutputField()


DamageDescriber = Callable[[dspy.Image], DamageDescription]


def dspy_damage_describer(lm: dspy.BaseLM) -> DamageDescriber:
    predict = dspy.Predict(DescribeDamage)

    def describe(image: dspy.Image) -> DamageDescription:
        with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
            return predict(image=image).damage

    return describe
