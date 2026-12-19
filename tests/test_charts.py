import xml.etree.ElementTree as ET

from benchmarks.charts import chart


def test_chart_is_valid_svg_and_escapes_text():
    svg = chart("A & B", [("Speed <fast>", [("Q4", 80, "80", True), ("Q8", 50, "50", False)])])
    root = ET.fromstring(svg)
    texts = [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")]
    assert texts == ["A & B", "Speed <fast>", "Q4", "80", "Q8", "50"]
