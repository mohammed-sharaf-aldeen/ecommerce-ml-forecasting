"""Regenerate the GitHub social preview with overflow-safe layouts."""

from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "social-preview.png"
WIDTH, HEIGHT = 1280, 640


def font(size, bold=False):
    name = font_manager.findfont(
        font_manager.FontProperties(
            family="DejaVu Sans", weight="bold" if bold else "normal"
        )
    )
    return ImageFont.truetype(name, size)


def text_width(draw, text, text_font):
    bounds = draw.textbbox((0, 0), text, font=text_font)
    return bounds[2] - bounds[0]


def fitted_font(draw, text, max_width, start_size, bold=False):
    size = start_size
    while size > 8:
        candidate = font(size, bold=bold)
        if text_width(draw, text, candidate) <= max_width:
            return candidate
        size -= 1
    raise RuntimeError(f"Text cannot fit: {text!r}")


def assert_fits(draw, text, text_font, box, label):
    bounds = draw.textbbox((0, 0), text, font=text_font)
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    if width > box[2] - box[0] or height > box[3] - box[1]:
        raise RuntimeError(
            f"{label} overflow: {width}x{height} exceeds "
            f"{box[2] - box[0]}x{box[3] - box[1]}"
        )


def draw_text(draw, xy, text, text_font, fill, max_width=None, label="text"):
    if max_width is not None:
        text_font = fitted_font(draw, text, max_width, text_font.size, text_font.getname()[1] == "Bold")
    assert_fits(draw, text, text_font, (xy[0], xy[1], xy[0] + (max_width or 1000), xy[1] + 100), label)
    draw.text(xy, text, font=text_font, fill=fill)


def rounded(draw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def main():
    image = Image.new("RGB", (WIDTH, HEIGHT), "#07111f")
    draw = ImageDraw.Draw(image)

    for y in range(HEIGHT):
        draw.line((0, y, WIDTH, y), fill=(6, 17, 10 + int(8 * (1 - y / HEIGHT))))
    for x in range(0, WIDTH, 40):
        draw.line((x, 0, x, HEIGHT), fill=(20, 38, 58))
    for y in range(0, HEIGHT, 40):
        draw.line((0, y, WIDTH, y), fill=(20, 38, 58))
    draw.rectangle((0, 0, WIDTH, 7), fill="#20c9b5")

    title = "E-commerce ML Forecasting"
    title_font = fitted_font(draw, title, 690, 43, bold=True)
    assert_fits(draw, title, title_font, (72, 63, 762, 120), "title")
    draw.text((72, 63), title, font=title_font, fill="#f8fafc")

    subtitle = "Turn sales signals into demand and inventory decisions."
    subtitle_font = fitted_font(draw, subtitle, 690, 22)
    assert_fits(draw, subtitle, subtitle_font, (72, 126, 762, 160), "subtitle")
    draw.text((72, 126), subtitle, font=subtitle_font, fill="#9fb3c8")

    feature_cards = [
        ("DEMAND FORECASTING", "60-day rolling holdout", "#20c9b5"),
        ("SMART RECOMMENDER", "Item-item cosine ranking", "#7aa2ff"),
        ("SENTIMENT INTELLIGENCE", "DistilBERT review scoring", "#f6b94a"),
    ]
    card_x, card_width = 72, 650
    card_y = 218
    card_height = 78
    for index, (label, detail, accent) in enumerate(feature_cards):
        y = card_y + index * 92
        rounded(draw, (card_x, y, card_x + card_width, y + card_height), 18, "#101d2e", "#294158", 2)
        draw.rectangle((card_x + 18, y + 18, card_x + 27, y + 60), fill=accent)

        label_font = fitted_font(draw, label, 330, 16, bold=True)
        detail_font = fitted_font(draw, detail, 265, 15)
        assert_fits(draw, label, label_font, (card_x + 42, y + 18, card_x + 372, y + 60), "feature title")
        assert_fits(draw, detail, detail_font, (card_x + 398, y + 18, card_x + 630, y + 60), "feature detail")
        draw.text((card_x + 42, y + 27), label, font=label_font, fill="#f8fafc")
        draw.text((card_x + 398, y + 28), detail, font=detail_font, fill="#9fb3c8")

    pill_y = 552
    pill_x = 72
    for pill in ["Python", "Scikit-learn", "Pandas", "Statsmodels", "Jupyter"]:
        pill_font = font(15, bold=True)
        pill_width = text_width(draw, pill, pill_font) + 34
        rounded(draw, (pill_x, pill_y, pill_x + pill_width, pill_y + 38), 19, "#18283b", "#345169")
        bounds = draw.textbbox((0, 0), pill, font=pill_font)
        text_x = pill_x + (pill_width - (bounds[2] - bounds[0])) / 2
        text_y = pill_y + (38 - (bounds[3] - bounds[1])) / 2 - bounds[1]
        draw.text((text_x, text_y), pill, font=pill_font, fill="#dce8f5")
        pill_x += pill_width + 10

    card = (820, 78, 1208, 558)
    rounded(draw, card, 26, "#0d1928", "#304860", 2)
    draw.text((854, 112), "ML PIPELINE", font=font(16, bold=True), fill="#20c9b5")

    headline = "From raw data to decisions"
    headline_font = fitted_font(draw, headline, 320, 21, bold=True)
    assert_fits(draw, headline, headline_font, (854, 145, 1174, 180), "pipeline headline")
    draw.text((854, 145), headline, font=headline_font, fill="#f8fafc")

    steps = [
        ("01", "Raw e-commerce data", "#20c9b5"),
        ("02", "Clean + engineer features", "#7aa2ff"),
        ("03", "Forecast + rank models", "#f6b94a"),
        ("04", "Evaluate with metrics", "#c27cff"),
        ("05", "Demand + inventory output", "#20c9b5"),
    ]
    step_y = 207
    for index, (number, label, accent) in enumerate(steps):
        y = step_y + index * 66
        draw.ellipse((858, y + 8, 884, y + 34), fill=accent)
        number_font = font(11, bold=True)
        bounds = draw.textbbox((0, 0), number, font=number_font)
        draw.text(
            (871 - (bounds[2] - bounds[0]) / 2, y + 11 - bounds[1]),
            number,
            font=number_font,
            fill="#07111f",
        )
        label_font = fitted_font(draw, label, 274, 17, bold=True)
        assert_fits(draw, label, label_font, (902, y, 1176, y + 42), "pipeline step")
        draw.text((902, y), label, font=label_font, fill="#e8f1fa")
        if index < len(steps) - 1:
            draw.line((871, y + 35, 871, y + 65), fill="#3a5268", width=2)

    footer = "TIME-SERIES  ·  ML  ·  NLP"
    footer_font = font(12, bold=True)
    assert_fits(draw, footer, footer_font, (854, 518, 1174, 544), "pipeline footer")
    draw.text((854, 518), footer, font=footer_font, fill="#9fb3c8")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT, format="PNG", optimize=True)


if __name__ == "__main__":
    main()
