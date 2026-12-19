"""Render an ordered 3-by-3 grid or a variable-length, uncropped spread."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


WIDTH, MARGIN, GAP = 1080, 36, 12
PAPER, INK = "#FAF9F5", "#282828"


def grid_boxes():
    """Read left to right, then top to bottom. The fifth photo is at the center."""
    side = (WIDTH - 2 * MARGIN - 2 * GAP) // 3
    return [(MARGIN + col * (side + GAP), MARGIN + row * (side + GAP), side, side)
            for row in range(3) for col in range(3)]


def layout_rows(sizes):
    """Find contiguous rows that fit the source ratios and keep the first row prominent."""
    if not sizes or any(w <= 0 or h <= 0 for w, h in sizes):
        raise ValueError("请提供有效的照片宽高")
    inner = WIDTH - 2 * MARGIN
    ratios = [w / h for w, h in sizes]
    # Optimize across all row boundaries, not just a fixed number of columns.
    target = inner / min(3, max(1, len(sizes) ** 0.5))
    cost, prev = [0.0], []
    for end in range(1, len(sizes) + 1):
        options = []
        for start in range(max(0, end - 3), end):
            available = inner - GAP * (end - start - 1)
            h = available / sum(ratios[start:end])
            goal = target * (1.15 if start == 0 else 1.0)
            # Avoid very tall single portraits when grouping them is possible.
            loss = (h / goal - 1) ** 2 * (end - start)
            options.append((cost[start] + loss, start, h))
        score, start, height = min(options)
        cost.append(score)
        prev.append((start, height))

    rows, end = [], len(sizes)
    while end:
        start, height = prev[end - 1]
        rows.append((start, end, height))
        end = start
    boxes, y = [], MARGIN
    for start, end, height in reversed(rows):
        x = MARGIN
        h = max(1, round(height))
        for i in range(start, end):
            w = WIDTH - MARGIN - x if i == end - 1 else round(height * ratios[i])
            if w < 1 or h > 6000:
                raise ValueError("照片比例过于极端，请更换照片或分组")
            boxes.append((x, y, w, h))
            x += w + GAP
        y += h + GAP
    return boxes


def _font(font_path):
    candidates = [font_path] if font_path else [
        "msyh.ttc", "PingFang.ttc", "NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(str(name), 36)
        except OSError:
            continue
    raise ValueError("找不到中文字体，请用 --font 指定字体文件")


def _wrap(text, font):
    lines = [""]
    for ch in text:
        if font.getlength(lines[-1] + ch) > WIDTH - 2 * MARGIN - 48:
            if ch in "，。？！、；：）”》…":
                lines[-1] += ch
                lines.append("")
                continue
            lines.append("")
        lines[-1] += ch
    return "\n".join(line.strip() for line in lines if line.strip())


def captioned_image(collage, caption, font_path=None):
    """Add copy to an existing collage so a rewrite can skip the original photos."""
    font = _font(font_path)
    lines = _wrap(caption.strip(), font)
    height = collage.height + MARGIN + 52 * len(lines.splitlines())
    post = Image.new("RGB", (WIDTH, height), PAPER)
    post.paste(collage)
    ImageDraw.Draw(post).multiline_text((MARGIN, collage.height), lines, font=font,
                                       fill=INK, spacing=16, anchor="la")
    return post


def render_post(paths, caption, output_dir, *, font_path=None, layout="grid", fit="cover", preserve=()):
    """Write the grid/post, caption and, in grid mode, nine upload-ready tiles."""
    paths = [Path(p) for p in paths]
    if layout not in ("grid", "flow") or fit not in ("cover", "contain"):
        raise ValueError("不支持的排版或缩放模式")
    if layout == "grid" and len(paths) != 9:
        raise ValueError(f"九宫格需要恰好 9 张照片，收到 {len(paths)} 张。其他张数可用 --layout flow")
    out = Path(output_dir)
    destinations = [out / name for name in ("post.png", "collage.png", "caption.txt")]
    tiles = [out / "tiles" / f"{i:02d}.jpg" for i in range(1, 10)] if layout == "grid" else []
    if {p.resolve() for p in paths} & {p.resolve() for p in destinations + tiles}:
        raise ValueError("导出位置与原图重名，请选择其他目录")
    if layout == "grid":
        boxes = grid_boxes()
    else:
        sizes = []
        for path in paths:
            with Image.open(path) as source:
                rotated = source.getexif().get(274, 1) in (5, 6, 7, 8)
                sizes.append(source.size[::-1] if rotated else source.size)
        boxes = layout_rows(sizes)
    bottom = boxes[-1][1] + boxes[-1][3]
    if bottom > 16000:
        raise ValueError("拼图过长，请分组导出")
    collage = Image.new("RGB", (WIDTH, bottom + MARGIN), PAPER)
    squares = []
    for path, (x, y, w, h) in zip(paths, boxes):
        with Image.open(path) as source:
            if source.format == "JPEG":
                # Decode only the resolution needed by the largest exported version.
                target = WIDTH if layout == "grid" else max(w, h)
                source.draft("RGB", (target, target))
            img = ImageOps.exif_transpose(source).convert("RGBA")
            if layout == "grid":
                if path in preserve and fit == "cover" and img.width != img.height:
                    # Keep everyone in group portraits, including people at the edges.
                    bg = ImageOps.fit(img, (WIDTH, WIDTH)).filter(ImageFilter.GaussianBlur(WIDTH/24))
                    fg = ImageOps.contain(img, (WIDTH, WIDTH), method=Image.Resampling.LANCZOS)
                    bg.paste(fg, ((WIDTH-fg.width)//2,(WIDTH-fg.height)//2),fg)
                    img = bg
                else:
                    resize = ImageOps.fit if fit == "cover" else ImageOps.pad
                    img = resize(img, (WIDTH, WIDTH), method=Image.Resampling.LANCZOS)
                square = Image.new("RGB", img.size, PAPER)
                square.paste(img, mask=img)
                squares.append(square)
                img = square
            img = img.resize((w, h), Image.Resampling.LANCZOS)
            collage.paste(img, (x, y), img if img.mode == "RGBA" else None)
    post = captioned_image(collage, caption, font_path)
    out.mkdir(parents=True, exist_ok=True)
    if tiles:
        tiles[0].parent.mkdir(exist_ok=True)
        for square, destination in zip(squares, tiles):
            square.save(destination, quality=95, subsampling=0)
    post.save(destinations[0], compress_level=2)
    collage.save(destinations[1], compress_level=2)
    destinations[2].write_text(caption.strip() + "\n", encoding="utf-8")
    return boxes
