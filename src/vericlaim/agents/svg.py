"""Remove nonvisual SVG labels before rendering claim illustrations."""

from xml.etree.ElementTree import register_namespace, tostring

from defusedxml import ElementTree
from resvg_py import svg_to_bytes

SVG_NS = "http://www.w3.org/2000/svg"
REMOVED_ELEMENTS = {"title", "desc", "text", "tspan", "textPath", "metadata", "foreignObject", "script"}

register_namespace("", SVG_NS)
register_namespace("xlink", "http://www.w3.org/1999/xlink")


def sanitize_svg(source: bytes) -> str:
    root = ElementTree.fromstring(source, forbid_dtd=True)
    if root.tag not in {"svg", f"{{{SVG_NS}}}svg"}:
        raise ValueError("The attachment has no SVG root.")
    for element in root.iter():
        for child in list(element):
            if child.tag.rsplit("}", 1)[-1] in REMOVED_ELEMENTS:
                element.remove(child)
        for attribute, value in list(element.attrib.items()):
            name = attribute.rsplit("}", 1)[-1]
            if name.startswith("aria-") or name == "role" or (name == "href" and not value.startswith("#")):
                del element.attrib[attribute]
    if root.tag == "svg":
        root.set("xmlns", SVG_NS)
    return tostring(root, encoding="unicode")


def rasterize_svg(source: bytes) -> bytes:
    return svg_to_bytes(svg_string=sanitize_svg(source), skip_system_fonts=True)
