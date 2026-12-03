# -*- coding: utf-8 -*-
"""
拼豆材料统计与图纸绘制模块

原文件位置：算法/pattern_generator.py 第 3、4 节
包含函数（逐字保留，未改绘制逻辑）：
    calculate_bead_statistics
    draw_bead_pattern
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def calculate_bead_statistics(bead_grid, palette):
    """
    统计拼豆图案中每种颜色的使用数量。

    返回：
        [
            {
                "color_id": 颜色编号,
                "rgb": RGB颜色,
                "count": 拼豆数量
            }
        ]
    """

    bead_grid = np.asarray(bead_grid)
    palette = np.asarray(palette, dtype=np.uint8)

    if bead_grid.ndim != 2:
        raise ValueError("拼豆网格必须是二维矩阵")

    if palette.ndim != 2 or palette.shape[1] != 3:
        raise ValueError("调色板必须是 K×3 的 RGB 数组")

    if bead_grid.size == 0:
        raise ValueError("拼豆网格不能为空")

    if bead_grid.min() < 0 or bead_grid.max() >= len(palette):
        raise ValueError("网格中的颜色编号超出调色板范围")

    color_ids, counts = np.unique(
        bead_grid,
        return_counts=True
    )

    statistics = []

    for color_id, count in zip(color_ids, counts):

        rgb = palette[int(color_id)]

        statistics.append({
            "color_id": int(color_id),
            "rgb": tuple(map(int, rgb)),
            "count": int(count)
        })

    # 校验拼豆总数
    total = sum(item["count"] for item in statistics)

    if total != bead_grid.size:
        raise RuntimeError("拼豆数量统计异常")

    return statistics


def draw_bead_pattern(bead_grid, palette, cell_size=24):
    """
    绘制拼豆图纸。

    包含：
        1. 拼豆颜色格子
        2. 网格线
        3. 每隔5格的辅助线
        4. 行列坐标
        5. 颜色图例
        6. 每种颜色的 RGB 和拼豆数量

    返回：
        PIL RGB 图像
    """

    bead_grid = np.asarray(bead_grid)
    palette = np.asarray(palette, dtype=np.uint8)

    if bead_grid.ndim != 2:
        raise ValueError("拼豆网格必须是二维矩阵")

    if cell_size <= 0:
        raise ValueError("格子像素尺寸必须大于 0")

    statistics = calculate_bead_statistics(
        bead_grid, palette
    )

    rows, cols = bead_grid.shape

    # 图纸布局参数
    margin_left = 45
    margin_top = 45
    margin_right = 240
    margin_bottom = 35

    grid_width = cols * cell_size
    grid_height = rows * cell_size

    # 根据实际颜色数量动态计算画布高度
    legend_height = 55 + len(statistics) * 28

    canvas_height = max(
        margin_top + grid_height + margin_bottom,
        legend_height + margin_top
    )

    canvas = Image.new(
        "RGB",
        (
            margin_left + grid_width + margin_right,
            canvas_height
        ),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    # 加载 macOS 中文字体
    font_paths = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc"
    ]

    font = ImageFont.load_default()

    for font_path in font_paths:
        try:
            font = ImageFont.truetype(font_path, 12)
            break
        except OSError:
            continue

    title_font = font

    # 绘制标题
    draw.text(
        (margin_left, 12),
        f"PixelCraft Bead Pattern ({rows} x {cols})",
        fill="black",
        font=title_font
    )

    # 绘制每个拼豆格子
    for r in range(rows):
        for c in range(cols):

            color_id = int(bead_grid[r, c])
            color = tuple(map(int, palette[color_id]))

            x1 = margin_left + c * cell_size
            y1 = margin_top + r * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size

            draw.rectangle(
                [x1, y1, x2, y2],
                fill=color,
                outline="#BBBBBB",
                width=1
            )

    # 每隔5格绘制较粗的辅助线
    for c in range(cols + 1):

        x = margin_left + c * cell_size

        if c % 5 == 0:
            draw.line(
                [
                    (x, margin_top),
                    (x, margin_top + grid_height)
                ],
                fill="black",
                width=2
            )

    for r in range(rows + 1):

        y = margin_top + r * cell_size

        if r % 5 == 0:
            draw.line(
                [
                    (margin_left, y),
                    (margin_left + grid_width, y)
                ],
                fill="black",
                width=2
            )

    # 绘制列坐标
    for c in range(cols):

        if c % 5 == 0:

            x = margin_left + c * cell_size + 3

            draw.text(
                (x, 27),
                str(c + 1),
                fill="black",
                font=font
            )

    # 绘制行坐标
    for r in range(rows):

        if r % 5 == 0:

            y = margin_top + r * cell_size + 5

            draw.text(
                (8, y),
                str(r + 1),
                fill="black",
                font=font
            )

    # 绘制颜色图例
    legend_x = margin_left + grid_width + 20
    legend_y = margin_top

    draw.text(
        (legend_x, legend_y),
        "Color Legend",
        fill="black",
        font=font
    )

    for i, item in enumerate(statistics):

        color_id = item["color_id"]
        rgb = item["rgb"]
        count = item["count"]

        y = legend_y + 25 + i * 28

        draw.rectangle(
            [
                legend_x,
                y,
                legend_x + 18,
                y + 18
            ],
            fill=rgb,
            outline="black"
        )

        label = f"#{color_id}  {count} pcs"
        rgb_text = f"RGB{rgb}"

        draw.text(
            (legend_x + 25, y),
            label,
            fill="black",
            font=font
        )

        draw.text(
            (legend_x + 25, y + 13),
            rgb_text,
            fill="gray",
            font=font
        )

    # 绘制拼豆总数
    total_beads = bead_grid.size

    draw.text(
        (legend_x, legend_y + 32 + len(statistics) * 28),
        f"Total: {total_beads} pcs",
        fill="black",
        font=font
    )

    return canvas
