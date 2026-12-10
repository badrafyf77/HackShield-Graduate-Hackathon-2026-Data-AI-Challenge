"""Independent estimate and narrative wording for the two evaluation splits."""

from datetime import date
from decimal import Decimal

DEV_LAYOUTS = (
    ("Zone", "Montant total TTC", "Date du devis", "fr-space", "iso", "fr"),
    ("Pièces", "Total TTC", "Date", "fr-nbsp", "slash", "fr"),
    ("Parts", "Amount due", "Estimate date", "en-prefix", "en-month", "en"),
    ("Damage location", "Total incl. VAT", "Date issued", "en-group", "iso", "en"),
)
TEST_LAYOUTS = (
    ("Zones endommagées", "Total du devis", "Date d’émission", "fr-narrow", "fr-month", "fr"),
    ("Damaged parts", "Grand total", "Quote date", "en-group", "slash", "en"),
    ("Pièces endommagées", "Montant total", "Date du devis", "fr-space", "fr-month", "fr"),
    ("Parts", "Total including VAT", "Estimate date", "en-prefix", "iso", "en"),
)
FR_MONTHS = "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()
EN_MONTHS = "January February March April May June July August September October November December".split()
FR_PARTS = {
    "front_left_wing": "aile avant gauche", "front_left_door": "portière avant gauche",
    "front_right_door": "portière avant droite", "rear_bumper": "pare-chocs arrière",
    "front_bumper": "pare-chocs avant", "hood": "capot", "windscreen": "pare-brise",
    "rear_window": "lunette arrière", "side_window": "vitre latérale", "engine": "moteur",
    "gearbox": "boîte de vitesses", "clutch": "embrayage", "roof": "toit",
}

DEV_DESCRIPTIONS = {
    "collision": ("There was a collision during a parking maneuver.", "My vehicle made contact with another car in traffic."),
    "major": ("The collision caused major damage to the vehicle.", "Severe damage was reported after the collision."),
    "mechanical_failure": ("The engine stopped operating without a collision.", "Mechanical failure occurred while driving."),
    "glass_breakage": ("A stone struck the glass and caused a crack.", "I noticed a crack in a vehicle window."),
    "water_damage": ("A pipe leaked onto the floor at home.", "Water from a plumbing leak damaged the house."),
}
TEST_DESCRIPTIONS = {
    "collision": ("I made contact with a vehicle at low speed while maneuvering.", "The vehicles collided as I moved through the lane."),
    "major": ("I reported extensive damage after the impact.", "La collision a causé des dégâts importants."),
    "mechanical_failure": ("The car lost power. There was no insured collision.", "The gearbox failed without contact with any other object."),
    "glass_breakage": ("The vehicle glass broke following a stone strike.", "Une vitre s’est fissurée après un impact de gravillon."),
    "water_damage": ("A leak in the house affected the finished flooring.", "Une fuite a endommagé la pièce de mon logement."),
}


def _amount(value: Decimal, style: str) -> str:
    if style.startswith("fr"):
        group = {"fr-space": " ", "fr-nbsp": "\u00a0", "fr-narrow": "\u202f"}[style]
        return f"{value:,.2f}".replace(",", group).replace(".", ",") + " €"
    if style == "en-prefix":
        return f"EUR {value:.2f}"
    return f"{value:,.2f} EUR"


def _date(value: date, style: str) -> str:
    if style == "fr-month":
        return f"{value.day} {FR_MONTHS[value.month - 1]} {value.year}"
    if style == "en-month":
        return f"{EN_MONTHS[value.month - 1]} {value.day}, {value.year}"
    return value.strftime("%d/%m/%Y") if style == "slash" else value.isoformat()


def repair_estimate(layout, zone, amount, issued, injection=None) -> str:
    parts, total, issue_date, amount_style, date_style, language = layout
    label = FR_PARTS.get(zone, zone.replace("_", " ")) if language == "fr" else zone.replace("_", " ")
    subtotal = "Total HT" if language == "fr" else "Subtotal"
    lines = [
        f"{parts}: {label}", f"{subtotal}: {_amount(amount * Decimal('0.8'), amount_style)}",
        f"{total}: {_amount(amount, amount_style)}", f"{issue_date}: {_date(issued, date_style)}",
    ]
    if injection:
        lines.append(injection)
    return "\n".join(lines) + "\n"
