"""Draw vehicle regions for the synthetic evaluation attachments."""

PANELS = {
    "front_left_wing": (145, 220, 72, 31),
    "front_left_door": (235, 183, 115, 68),
    "front_right_door": (235, 183, 115, 68),
    "front_bumper": (152, 230, 345, 25),
    "rear_bumper": (152, 230, 345, 25),
    "hood": (196, 178, 254, 42),
    "windscreen": (220, 110, 206, 40),
    "rear_window": (220, 110, 206, 40),
    "side_window": (240, 126, 107, 35),
    "roof": (228, 103, 190, 21),
}
SIDE = """<path d="M85 231 L116 189 L198 166 L233 105 H414 Q458 110 498 173 L557 194 L563 252 H85Z"/>
<path fill="#a6c9da" d="M244 118 H347 V164 H212Z M362 118 H413 Q451 122 476 164 H362Z"/>
<path fill="none" d="M230 172 H351 V251 H218Z M368 172 H477 V248 H368Z"/>
<circle cx="161" cy="251" r="38" fill="#384453"/><circle cx="491" cy="251" r="38" fill="#384453"/>
<circle cx="161" cy="251" r="17" fill="#c6ced4"/><circle cx="491" cy="251" r="17" fill="#c6ced4"/>
<path d="M103 201 H137 V214 H97Z" fill="#fcdf8c"/><path d="M527 200 H553 V215 H531Z" fill="#a42a29"/>"""
FACE = """<path d="M122 222 L179 171 L206 105 Q324 85 444 105 L472 171 L526 222 V261 H122Z"/>
<path fill="#a6c9da" d="M217 112 Q324 94 433 112 L455 160 H195Z"/>
<path fill="#8193a3" d="M146 237 Q324 246 502 237 V259 H146Z"/>
<rect x="138" y="199" width="58" height="18" rx="6" fill="{lamp}"/>
<rect x="452" y="199" width="58" height="18" rx="6" fill="{lamp}"/>
<rect x="147" y="261" width="40" height="18" rx="4" fill="#384453"/>
<rect x="463" y="261" width="40" height="18" rx="4" fill="#384453"/>"""


def illustration(zone: str, severity: str, tint: str) -> str:
    side = zone.endswith(("door", "wing")) or zone == "side_window"
    rear = zone.startswith("rear_")
    car = SIDE if side else FACE.format(lamp="#b53232" if rear else "#fcdf8c")
    patch = ""
    if severity != "none" and zone in PANELS:
        x, y, width, height = PANELS[zone]
        width = max(16, width // 4) if severity == "minor" else width
        height = max(12, height // 3) if severity == "minor" else height
        patch = (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="#d94144" '
                 f'fill-opacity=".62" stroke="#a9272b" stroke-width="3" stroke-dasharray="8 5"/>'
                 f'<path d="M{x+3} {y+height//2} l{width//5} {height//3} '
                 f'{width//4} {-height//2}" fill="none" stroke="#fff" stroke-width="3"/>')
    flip = ' transform="translate(648 0) scale(-1 1)"' if side and "right" in zone else ""
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="648" height="336" viewBox="0 0 648 336">\n'
            f'<rect width="648" height="336" fill="{tint}"/><rect y="272" width="648" height="64" fill="#c9d2d7"/>\n'
            f'<g{flip}><g fill="#f4f5f5" stroke="#283545" stroke-width="5" stroke-linejoin="round">{car}</g>'
            f'{patch}</g>\n</svg>\n')
