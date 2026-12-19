"""Regenerate the dark architecture diagram with overflow-safe text."""

from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "architecture.png"
WIDTH, HEIGHT = 1600, 800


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
    while size >= 10:
        candidate = font(size, bold=bold)
        if text_width(draw, text, candidate) <= max_width:
            return candidate
        size -= 1
    raise RuntimeError(f"Text cannot fit: {text!r}")


def wrap_text(draw, text, max_width, text_font):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and text_width(draw, candidate, text_font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def assert_box(draw, text, text_font, box, label):
    bounds = draw.textbbox((0, 0), text, font=text_font)
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    available_width = box[2] - box[0]
    available_height = box[3] - box[1]
    if width > available_width or height > available_height:
        raise RuntimeError(
            f"{label} overflow: {width}x{height} exceeds "
            f"{available_width}x{available_height}"
        )


def draw_wrapped(
    draw,
    lines,
    xy,
    text_font,
    fill,
    max_width,
    line_gap=8,
    label="text",
):
    x, y = xy
    line_height = text_font.size + line_gap
    for index, line in enumerate(lines):
        assert_box(draw, line, text_font, (x, y, x + max_width, y + line_height), label)
        draw.text((x, y + index * line_height), line, font=text_font, fill=fill)


def main():
    image = Image.new("RGB", (WIDTH, HEIGHT), "#0B1220")
    draw = ImageDraw.Draw(image)

    # Subtle grid and a teal accent line echo the social preview.
    for x in range(0, WIDTH, 40):
        draw.line((x, 0, x, HEIGHT), fill=(17, 31, 49), width=1)
    for y in range(0, HEIGHT, 40):
        draw.line((0, y, WIDTH, y), fill=(17, 31, 49), width=1)
    draw.rectangle((0, 0, WIDTH, 6), fill="#20C9B5")

    title = "E-commerce ML Architecture / Workflow"
    title_font = fitted_font(draw, title, 1120, 38, bold=True)
    draw.text((58, 52), title, font=title_font, fill="#F8FAFC")
    subtitle = "End-to-end flow from generated e-commerce data to operational forecasts"
    subtitle_font = fitted_font(draw, subtitle, 1120, 21)
    draw.text((58, 108), subtitle, font=subtitle_font, fill="#94A3B8")

    stages = [
        (
            "01",
            ["Raw E-commerce", "Data"],
            ["Daily sales", "orders · reviews"],
            "#20C9B5",
        ),
        (
            "02",
            ["Cleaning & Feature", "Engineering"],
            ["Lag / rolling features", "calendar"],
            "#3B82F6",
        ),
        (
            "03",
            ["Time-Series & ML", "Modeling"],
            ["Seasonal naive /", "Random Forest", "Holt-Winters · DistilBERT"],
            "#8B5CF6",
        ),
        (
            "04",
            ["Evaluation Metrics"],
            ["MAE · RMSE · sMAPE", "Hit-rate@5 · Accuracy"],
            "#F59E0B",
        ),
        (
            "05",
            ["Demand & Inventory", "Forecasts"],
            ["Category demand", "stock decisions"],
            "#F43F5E",
        ),
    ]

    margin = 36
    gap = 20
    box_y = 244
    box_height = 390
    box_width = (WIDTH - 2 * margin - 4 * gap) // 5
    title_width = box_width - 56
    detail_width = box_width - 56

    for index, (number, title_lines, detail_lines, accent) in enumerate(stages):
        x = margin + index * (box_width + gap)
        draw.rounded_rectangle(
            (x, box_y, x + box_width, box_y + box_height),
            radius=22,
            fill="#111827",
            outline="#334155",
            width=2,
        )
        draw.ellipse(
            (x + 28, box_y + 30, x + 72, box_y + 74),
            fill=accent,
        )
        number_font = font(16, bold=True)
        number_bounds = draw.textbbox((0, 0), number, font=number_font)
        draw.text(
            (
                x + 50 - (number_bounds[2] - number_bounds[0]) / 2,
                box_y + 52 - (number_bounds[3] - number_bounds[1]) / 2 - number_bounds[1],
            ),
            number,
            font=number_font,
            fill="#0B1220",
        )

        title_font = fitted_font(
            draw,
            max(title_lines, key=len),
            title_width,
            23,
            bold=True,
        )
        title_line_height = title_font.size + 8
        title_block_height = len(title_lines) * title_line_height
        if title_block_height > 126:
            title_font = fitted_font(
                draw,
                max(title_lines, key=len),
                title_width,
                21,
                bold=True,
            )
            title_line_height = title_font.size + 8
            title_block_height = len(title_lines) * title_line_height
        assert title_block_height <= 126
        draw_wrapped(
            draw,
            title_lines,
            (x + 28, box_y + 105),
            title_font,
            "#F8FAFC",
            max_width=title_width,
            line_gap=8,
            label=f"stage {number} title",
        )

        detail_font = font(17)
        detail_y = box_y + 268
        detail_line_height = detail_font.size + 8
        assert detail_y + len(detail_lines) * detail_line_height <= box_y + box_height - 28
        draw_wrapped(
            draw,
            detail_lines,
            (x + 28, detail_y),
            detail_font,
            "#94A3B8",
            max_width=detail_width,
            line_gap=8,
            label=f"stage {number} detail",
        )

        if index < len(stages) - 1:
            arrow_y = box_y + box_height / 2
            arrow_x = x + box_width + 4
            arrow_end = x + box_width + gap - 4
            draw.line(
                (arrow_x, arrow_y, arrow_end, arrow_y),
                fill="#64748B",
                width=3,
            )
            draw.polygon(
                (
                    (arrow_end, arrow_y),
                    (arrow_end - 10, arrow_y - 7),
                    (arrow_end - 10, arrow_y + 7),
                ),
                fill="#64748B",
            )

    footer = "Reproducible synthetic-data experiments  ·  Chronological validation  ·  No target leakage"
    footer_font = fitted_font(draw, footer, 1180, 19)
    draw.text((WIDTH // 2, 700), footer, font=footer_font, fill="#94A3B8", anchor="ma")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT, format="PNG", optimize=True)


if __name__ == "__main__":
    main()
