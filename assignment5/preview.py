"""Small, offline GIF previews of the two sliders for GitHub Markdown."""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


W, H = 1008, 472
CENTERS = (174, 504, 834)
INK, TEAL, MUTED = "#183348", "#076D70", "#486275"


@lru_cache(None)
def _font(size, bold=False):
    for family in (("DejaVuSans-Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf")
                   if bold else ("DejaVuSans.ttf", "arial.ttf", "LiberationSans-Regular.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _text(draw, x, y, text, size, color=INK, bold=False, anchor="mm"):
    draw.text((x, y), text, font=_font(size, bold), fill=color, anchor=anchor)


def _slider(draw, name, pos, value, ticks=0):
    y, left, right = 437, 201, 866
    x = round(left + pos * (right - left))
    _text(draw, 34, y, name, 21, INK, True, "lm")
    _text(draw, W-34, y, value, 22, TEAL, True, "rm")
    draw.line((left, y, right, y), fill="#DAE6EA", width=7)
    draw.line((left, y, x, y), fill=TEAL, width=7)
    for i in range(ticks):
        tx = left + i * (right - left) / (ticks - 1)
        draw.ellipse((tx-6, y-6, tx+6, y+6), fill=TEAL if tx <= x else "#94B0BB")
    draw.ellipse((x-12, y-12, x+12, y+12), fill=TEAL)
    draw.ellipse((x-5, y-5, x+5, y+5), fill="white")


def _heat_frames(payload):
    case = next((c for c in payload["cases"] if c["index"] == 161), payload["cases"][0])
    palette = [tuple(rgb) for rgb in payload["colors"]]
    original = Image.frombytes("RGB", (28, 28), bytes(case["im"]))
    base = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(base)
    layers = [original]
    _text(draw, CENTERS[0], 26, "Original", 24, INK, True)
    _text(draw, CENTERS[0], 60, f"#{case['index']}   /   true {case['truth']}", 19, MUTED)
    for x, model, title in zip(CENTERS[1:], ("cnn", "vit"), ("CNN / Grad-CAM", "ViT / Rollout")):
        data = case[model]
        _text(draw, x, 26, title, 24, TEAL, True)
        _text(draw, x, 60, f"pred {data['pred']}   /   {data['confidence']:.1%}", 19, MUTED)
        heat = Image.new("RGB", (28, 28))
        heat.putdata([palette[i] for i in data["heat"]])
        layers.append(heat)
    for i, rgb in enumerate(palette):
        draw.line((376+i, 382, 376+i, 394), fill=rgb)
    _text(draw, 362, 388, "Low", 17, MUTED, anchor="rm")
    _text(draw, 646, 388, "High", 17, MUTED, anchor="lm")

    # One palette across time avoids flickering type and limits file size.
    sample = Image.new("RGB", (84, 28 * 21))
    for i in range(21):
        for j, layer in enumerate(layers):
            sample.paste(Image.blend(original, layer, i/20), (28*j, 28*i))
    colors = sample.quantize(202).getpalette()[:606]
    colors += base.quantize(54).getpalette()[:162]
    # Pillow's palette lookup bins nearby whites together.
    for i in range(0, len(colors), 3):
        if min(colors[i:i+3]) > 248:
            colors[i:i+3] = [255, 255, 255]
    ref = Image.new("P", (1, 1))
    ref.putpalette(colors)
    frames = []
    for percent in range(0, 101, 5):
        frame = base.copy()
        for x, layer in zip(CENTERS, layers):
            tile = Image.blend(original, layer, percent/100)
            frame.paste(tile.resize((280, 280), Image.Resampling.NEAREST), (x-140, 86))
        _slider(ImageDraw.Draw(frame), "Heat overlay", percent/100, f"{percent}%")
        frames.append(frame.quantize(palette=ref, dither=Image.Dither.NONE))
    return frames + frames[-2:0:-1]


def _edge_frames():
    matrices = ((2, 1, 1, 1, 1, 1, 1, 1, 1), (1, 2, 1, 1, 1, 1, 1, 1, 1),
                (2, 1.5, 1.5, 1.5, 1.5, .5, .5, .5, .5))
    shades = {.5: "#EFF4F7", 1: "#DBECEF", 1.5: "#A6D8D2", 2: TEAL}
    base = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(base)
    for x, values, name in zip(CENTERS, matrices, ("Reference X", "Reconstruction A", "Reconstruction B")):
        sse = sum((a-b)**2 for a, b in zip(values, matrices[0]))
        mse = f"{sse:g}/9" if sse else "0"
        _text(draw, x, 26, name, 23, INK if not sse else TEAL, True)
        _text(draw, x, 60, f"Sum {sum(values):g}     MSE {mse}", 19, MUTED)
        for k, v in enumerate(values):
            cx, cy = x + (k % 3 - 1)*84, 130 + (k//3)*84
            draw.rounded_rectangle((cx-40, cy-40, cx+40, cy+40), 5, fill=shades[v])
            _text(draw, cx, cy, f"{v:g}", 30, "white" if v == 2 else INK, v == 2)
    frames = []
    for step in range(6):
        row, col = divmod(step, 2)
        i = 3*row + col
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        for x, values in zip(CENTERS, matrices):
            left, right = values[i:i+2]
            v = right - left
            label = f"{v:+g}" if v else "0"
            x0, y0 = x-126 + col*84, 88 + row*84
            draw.rounded_rectangle((x0, y0, x0+168, y0+84), 7, outline="#D1771B", width=5)
            _text(draw, x, 375, f"{right:g} - {left:g} = {label}", 25, INK, True)
        _slider(draw, "Right - left", step/5, f"{step+1} / 6", 6)
        frames.append(frame.quantize(128, dither=Image.Dither.NONE))
    return frames


def make_previews(folder, payload):
    """Write the paired case #161 overlay and the six valid horizontal differences."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frames in (("heat", _heat_frames(payload)), ("edge", _edge_frames())):
        duration = ([1100 if i in (0, 20) else 100 for i in range(len(frames))]
                    if name == "heat" else [1800] * len(frames))
        frames[0].save(folder / f"{name}-slider.gif", save_all=True, append_images=frames[1:],
                       duration=duration, loop=0, disposal=1, optimize=True)
