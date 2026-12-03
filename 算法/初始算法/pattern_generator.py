
# -*- coding: utf-8 -*-
"""
PixelCraft 拼豆图案生成模块

功能：
1. 支持四种颜色量化算法：
   A：K-means
   B：Median Cut
   C：K-means + Floyd-Steinberg
   D：Median Cut + Floyd-Steinberg

2. 将量化图像转换为保持原图比例的拼豆网格。
3. 绘制拼豆图纸，包括坐标、网格线和颜色图例。
4. 统计每种颜色的拼豆数量，生成材料清单。
5. 自动保存 PNG 图纸。

依赖：
numpy
Pillow
scikit-learn
"""

from pathlib import Path
import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.segmentation import slic, find_boundaries
from skimage.filters import sobel
from skimage.color import rgb2lab, lab2rgb


# ============================================================
# 1. 项目路径
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CURRENT_DIR.parent

INPUT_DIR = PROJECT_DIR / "input_images"
OUTPUT_DIR = PROJECT_DIR / "output_patterns"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Lab 感知色差工具与算法（替代 RGB 欧氏距离）
# ============================================================

def nearest_palette_indices(image_rgb, palette_rgb):
    """在 Lab 空间把每个像素映射到最近调色板颜色，返回索引数组。"""
    im = np.asarray(image_rgb, dtype=np.uint8)
    pal = np.asarray(palette_rgb, dtype=np.uint8)
    im_lab = rgb2lab(im.reshape(-1, 3))
    pal_lab = rgb2lab(pal)
    dist = np.sum(
        (im_lab[:, None, :] - pal_lab[None, :, :]) ** 2,
        axis=2,
    )
    return np.argmin(dist, axis=1)


def remap_to_palette(image_rgb, palette_rgb):
    """把图像按 Lab 最近色重新映射到调色板，返回 RGB 图。"""
    im = np.asarray(image_rgb, dtype=np.uint8)
    pal = np.asarray(palette_rgb, dtype=np.uint8)
    idx = nearest_palette_indices(im, pal)
    return pal[idx].reshape(im.shape)


def kmeans_quantize_lab(pixels_rgb, k, random_state=42):
    """在 Lab 空间做 K-means 聚类，返回 (量化RGB像素[N×3], RGB调色板[k×3])。"""
    from sklearn.cluster import KMeans
    lab = rgb2lab(np.asarray(pixels_rgb, dtype=np.uint8))
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=random_state,
    )
    labels = model.fit_predict(lab)
    centers_lab = model.cluster_centers_
    quant_rgb = (
        lab2rgb(centers_lab[labels]) * 255
    ).clip(0, 255).astype(np.uint8)
    palette_rgb = (
        lab2rgb(centers_lab) * 255
    ).clip(0, 255).astype(np.uint8)
    return quant_rgb, palette_rgb


def median_cut_lab(pixels_rgb, k):
    """在 Lab 空间做 Median Cut，返回 (量化RGB像素[N×3], RGB调色板[k×3])。"""
    lab = rgb2lab(np.asarray(pixels_rgb, dtype=np.uint8))
    boxes = [np.arange(len(lab))]
    while len(boxes) < k:
        best_index, best_range = -1, -1
        for i, indices in enumerate(boxes):
            if len(indices) < 2:
                continue
            r = float(
                (lab[indices].max(axis=0) - lab[indices].min(axis=0)).max()
            )
            if r > best_range:
                best_range, best_index = r, i
        if best_index == -1:
            break
        indices = boxes.pop(best_index)
        bp = lab[indices]
        channel = int(np.argmax(bp.max(axis=0) - bp.min(axis=0)))
        order = np.argsort(bp[:, channel])
        si = indices[order]
        middle = len(si) // 2
        boxes.append(si[:middle])
        boxes.append(si[middle:])
    palette_lab = np.array([lab[b].mean(axis=0) for b in boxes])
    labels = np.empty(len(lab), dtype=np.int32)
    for i, b in enumerate(boxes):
        labels[b] = i
    quant_rgb = (
        lab2rgb(palette_lab[labels]) * 255
    ).clip(0, 255).astype(np.uint8)
    palette_rgb = (
        lab2rgb(palette_lab) * 255
    ).clip(0, 255).astype(np.uint8)
    return quant_rgb, palette_rgb


def floyd_steinberg_lab(image_rgb, palette_rgb):
    """在 Lab 空间做 Floyd-Steinberg 误差扩散，返回 RGB 图。"""
    im = np.asarray(image_rgb, dtype=np.uint8)
    pal = np.asarray(palette_rgb, dtype=np.uint8)
    image = rgb2lab(im)
    palette_lab = rgb2lab(pal)
    h, w = image.shape[:2]
    for y in range(h):
        for x in range(w):
            old = image[y, x].copy()
            new = palette_lab[
                np.argmin(np.sum((palette_lab - old) ** 2, axis=1))
            ]
            err = old - new
            image[y, x] = new
            if x + 1 < w:
                image[y, x + 1] += err * (7 / 16)
            if x - 1 >= 0 and y + 1 < h:
                image[y + 1, x - 1] += err * (3 / 16)
            if y + 1 < h:
                image[y + 1, x] += err * (5 / 16)
            if x + 1 < w and y + 1 < h:
                image[y + 1, x + 1] += err * (1 / 16)
    image[:, :, 0] = np.clip(image[:, :, 0], 0, 100)
    image[:, :, 1] = np.clip(image[:, :, 1], -128, 127)
    image[:, :, 2] = np.clip(image[:, :, 2], -128, 127)
    return (lab2rgb(image) * 255).clip(0, 255).astype(np.uint8)


def merge_similar_colors(palette_rgb, delta_e=5.0):
    """按 Lab 空间 ΔE 阈值贪心合并相近色，返回精简后的 RGB 调色板。"""
    pal = np.asarray(palette_rgb, dtype=np.uint8)
    if len(pal) <= 1:
        return pal
    lab = rgb2lab(pal)
    groups = [[i] for i in range(len(pal))]
    while True:
        n = len(groups)
        if n <= 1:
            break
        centers = np.array(
            [np.mean([lab[g] for g in grp], axis=0) for grp in groups]
        )
        best_d, best_i, best_j = float("inf"), -1, -1
        for i in range(n):
            for j in range(i + 1, n):
                d = float(np.linalg.norm(centers[i] - centers[j]))
                if d < best_d:
                    best_d, best_i, best_j = d, i, j
        if best_d >= delta_e:
            break
        groups[best_i].extend(groups[best_j])
        groups.pop(best_j)
    new_lab = np.array(
        [np.mean([lab[g] for g in grp], axis=0) for grp in groups]
    )
    return (lab2rgb(new_lab) * 255).clip(0, 255).astype(np.uint8)


def clean_isolated_cells(bead_grid, min_area=3):
    """把面积 ≤ min_area 的连通区域（四邻域、同色）合并到相邻最大的同色区域。

    注意：不能使用 scipy.ndimage.label——它把 0 当背景、且不区分不同的非零值，
    会把不同颜色误合并成一个区域。这里改用并查集按“相同颜色 + 四邻域”标注，
    与项目评价脚本（6. 拼豆图案可制作性评价_v2.py 的 analyze_grid）口径一致。
    只把面积 ≤ min_area 的区域并入“面积 > min_area”的相邻区域（颜色取面积最大者）。
    """
    grid = np.asarray(bead_grid, dtype=np.int32)
    h, w = grid.shape
    n = h * w

    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 只合并右邻与下邻（等价四邻域）
    for i in range(h):
        for j in range(w):
            idx = i * w + j
            if j + 1 < w and grid[i, j + 1] == grid[i, j]:
                union(idx, idx + 1)
            if i + 1 < h and grid[i + 1, j] == grid[i, j]:
                union(idx, idx + w)

    root = np.array([find(i) for i in range(n)])
    area = np.bincount(root, minlength=n)
    small = area[root] <= min_area

    # 为每个小区域记录其相邻“大区域”中面积最大的颜色
    best = {}  # root -> (面积, 颜色)
    for idx in range(n):
        if not small[idx]:
            continue
        r = root[idx]
        i, j = divmod(idx, w)
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < h and 0 <= nj < w:
                nr = root[ni * w + nj]
                if nr == r:
                    continue
                a = int(area[nr])
                if a <= min_area:      # 只并入“大”区域
                    continue
                if a > best.get(r, (-1, -1))[0]:
                    best[r] = (a, int(grid[ni, nj]))

    if not best:
        return grid

    new_grid = grid.copy()
    for idx in range(n):
        r = root[idx]
        if r in best:
            new_grid[idx // w, idx % w] = best[r][1]
    return new_grid



def image_to_bead_grid(
    quantized_image,
    palette,
    grid_size=52,
    source_image=None
):
    """
    基于区域连续性和轮廓信息的拼豆网格映射。

    quantized_image: 高清量化 RGB 图像
    palette: K×3 调色板
    source_image: 原始高清 RGB 图像
    """

    image = np.asarray(quantized_image, dtype=np.uint8)
    palette = np.asarray(palette, dtype=np.float64)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("图像必须是 H×W×3 RGB 数组")

    if len(palette) == 0:
        raise ValueError("调色板不能为空")

    height, width, _ = image.shape

    source = (
        image.copy()
        if source_image is None
        else np.asarray(source_image, dtype=np.uint8)
    )

    if source.shape != image.shape:
        raise ValueError("原始图像与量化图像尺寸必须一致")

    # 1. 计算最终网格尺寸
    grid_width = int(grid_size)
    grid_height = max(
        1, round(height * grid_width / width)
    )

    # 2. 将高清量化图像转换成颜色编号（Lab 感知色差）
    index_image = nearest_palette_indices(
        image, palette
    ).reshape(height, width)

    # 3. SLIC区域分割
    target_segments = min(
        height * width,
        max(100, grid_height * grid_width * 3)
    )

    segments = slic(
        source,
        n_segments=target_segments,
        compactness=12,
        sigma=0.8,
        start_label=0,
        channel_axis=-1
    )

    # 4. 提取区域边界和图像梯度
    boundary_map = find_boundaries(
        segments,
        mode="thick"
    )

    gray = (
        0.299 * source[:, :, 0] +
        0.587 * source[:, :, 1] +
        0.114 * source[:, :, 2]
    ) / 255.0

    gradient = sobel(gray)

    max_gradient = gradient.max()

    if max_gradient > 0:
        gradient = gradient / max_gradient

    # 5. 建立像素权重
    weights = (
        1.0
        + boundary_map.astype(np.float64) * 1.5
        + np.clip(gradient * 2.0, 0, 2.0)
    )

    # 6. 划分网格
    row_blocks = np.array_split(
        np.arange(height), grid_height
    )

    col_blocks = np.array_split(
        np.arange(width), grid_width
    )

    bead_grid = np.zeros(
        (grid_height, grid_width),
        dtype=np.int32
    )

    # 7. 逐格进行颜色决策
    for row in range(grid_height):
        for col in range(grid_width):

            rows = row_blocks[row]
            cols = col_blocks[col]

            block_indices = index_image[
                np.ix_(rows, cols)
            ]

            block_weights = weights[
                np.ix_(rows, cols)
            ]

            block_segments = segments[
                np.ix_(rows, cols)
            ]

            flat_indices = block_indices.ravel()
            flat_weights = block_weights.ravel()

            # 基础得分：颜色出现频率 + 边缘权重
            scores = np.bincount(
                flat_indices,
                weights=flat_weights,
                minlength=len(palette)
            ).astype(np.float64)

            # 8. 区域连续性奖励
            segment_ids, segment_counts = np.unique(
                block_segments,
                return_counts=True
            )

            total_pixels = flat_indices.size

            for segment_id, segment_count in zip(
                segment_ids, segment_counts
            ):

                # 至少两个像素才考虑区域保护
                if segment_count < 2:
                    continue

                segment_mask = (
                    block_segments == segment_id
                )

                segment_colors = block_indices[
                    segment_mask
                ]

                color_counts = np.bincount(
                    segment_colors.ravel(),
                    minlength=len(palette)
                )

                color_id = int(np.argmax(color_counts))

                # 区域内部主要颜色的集中程度
                purity = (
                    color_counts[color_id] / segment_count
                )

                # 区域平均边缘强度
                segment_gradient = gradient[
                    np.ix_(rows, cols)
                ][segment_mask].mean()

                # 小区域保留奖励
                # 连续、颜色集中的区域获得更高奖励
                protection = (
                    segment_count
                    * purity
                    * (1.0 + segment_gradient)
                    * 1.5
                )

                # 防止大区域获得过度奖励
                protection = min(
                    protection,
                    total_pixels * 0.5
                )

                scores[color_id] += protection

            # 9. 选择最终颜色
            bead_grid[row, col] = int(
                np.argmax(scores)
            )

    return (
        bead_grid,
        np.clip(
            np.rint(palette),
            0,
            255
        ).astype(np.uint8)
    )


# ============================================================
# 3. 拼豆材料清单统计
# ============================================================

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


# ============================================================
# 4. 绘制拼豆图纸
# ============================================================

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


# ============================================================
# 5. 完整图纸生成流程
# ============================================================

def generate_bead_pattern(
    image_path,
    algorithm="A",
    grid_size=52,
    cell_size=24,
    output_path=None,
    K=32,
    merge_colors=True,
    merge_delta_e=5.0,
    clean_isolated=True,
    clean_min_area=3,
):
    """
    从原始图片生成拼豆图纸（Lab 感知色差版）。

    algorithm:
        A: K-means
        B: Median Cut
        C: K-means + Floyd-Steinberg
        D: Median Cut + Floyd-Steinberg

    新增参数：
        K: 量化目标颜色数（默认 32，拼豆实际建议 24~32）
        merge_colors: 是否按 ΔE 阈值合并相近色
        merge_delta_e: 颜色合并的 ΔE 阈值（Lab 空间欧氏距离）
        clean_isolated: 是否清理孤立点 / 小色块
        clean_min_area: 清理的面积阈值（≤该面积的连通区域会被合并）

    返回：
        bead_grid
        grid_palette
        pattern
    """

    algorithm = algorithm.upper()

    if algorithm not in ("A", "B", "C", "D"):
        raise ValueError("算法参数只能是 A、B、C 或 D")

    if grid_size <= 0:
        raise ValueError("网格尺寸必须大于 0")

    if K <= 0:
        raise ValueError("K 必须大于 0")

    # 1. 读取原始图片（最长边 512，高清量化，保持比例）
    im = Image.open(image_path).convert("RGB")
    im.thumbnail((512, 512))
    image = np.asarray(im, dtype=np.uint8)

    height, width, _ = image.shape

    # 2. 计算最终拼豆网格尺寸
    grid_width = int(grid_size)
    grid_height = max(1, round(height * grid_width / width))

    print(f"原图尺寸：{width} × {height}")
    print(f"目标拼豆网格：{grid_width} × {grid_height}")

    # 3. 在 Lab 空间做颜色量化
    pixels = image.reshape(-1, 3)

    if algorithm in ("A", "C"):
        quantized_flat, palette = kmeans_quantize_lab(pixels, K)
    else:
        quantized_flat, palette = median_cut_lab(pixels, K)

    quantized_image = quantized_flat.reshape(
        height, width, 3
    ).astype(np.uint8)

    print(f"量化后颜色数：{len(palette)}")

    # 4. C/D 在 Lab 空间执行误差扩散
    if algorithm in ("C", "D"):
        quantized_image = floyd_steinberg_lab(
            image,
            palette
        )

    # 5. 颜色合并（按 ΔE 阈值精简近重复色）
    if merge_colors:
        new_palette = merge_similar_colors(palette, merge_delta_e)
        if len(new_palette) < len(palette):
            palette = new_palette
            quantized_image = remap_to_palette(
                quantized_image, palette
            )
            print(f"颜色合并后：{len(palette)} 色")

    # 6. 将高清图像映射到最终拼豆网格
    bead_grid, grid_palette = image_to_bead_grid(
        quantized_image,
        palette,
        grid_size,
        source_image=image
    )

    # 孤立点 / 小色块清理
    if clean_isolated:
        bead_grid = clean_isolated_cells(
            bead_grid, clean_min_area
        )

    # 7. 统计材料清单
    statistics = calculate_bead_statistics(
        bead_grid,
        grid_palette
    )

    # 8. 绘制拼豆图纸
    pattern = draw_bead_pattern(
        bead_grid,
        grid_palette,
        cell_size
    )

    # 9. 确定输出路径
    if output_path is None:

        output_path = (
            OUTPUT_DIR /
            f"{Path(image_path).stem}_{algorithm}_{grid_size}.png"
        )

    else:

        output_path = Path(output_path)

        if not output_path.is_absolute():
            output_path = PROJECT_DIR / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 10. 保存 PNG
    pattern.save(output_path)

    # 11. 输出运行结果
    print("\n========== 拼豆图纸生成成功 ==========")

    print("输入图片：", image_path)
    print("使用算法：", algorithm)
    print("网格尺寸：", bead_grid.shape)
    print("实际使用颜色数：", len(statistics))
    print("拼豆总数：", bead_grid.size)

    print("\n========== 拼豆材料清单 ==========")

    for item in statistics:

        print(
            f"颜色编号：{item['color_id']:2d} | "
            f"RGB：{item['rgb']} | "
            f"数量：{item['count']} 颗"
        )

    print("\n材料清单总数：", sum(
        item["count"] for item in statistics
    ))

    print("\n图纸保存位置：", output_path)

    return bead_grid, grid_palette, pattern


# ============================================================
# 6. 批量生成拼豆图纸
# ============================================================

def batch_generate_patterns(
    input_dir,
    algorithm="A",
    grid_size=52,
    cell_size=24,
    K=64,
    merge_colors=True,
    merge_delta_e=5.0,
    clean_isolated=True,
    clean_min_area=3,
):
    """
    批量读取文件夹中的图片，逐张生成拼豆图纸。

    参数：
        input_dir：待转换图片文件夹
        algorithm：A、B、C、D
        grid_size：拼豆网格宽度
        cell_size：每格绘制像素尺寸
        K：目标颜色数量
    """

    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"输入文件夹不存在：{input_dir}"
        )

    # 支持的图片格式
    extensions = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".webp", ".tif", ".tiff"
    }

    # 读取文件夹中的图片
    image_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )

    if not image_files:
        print("输入文件夹中没有找到图片！")
        return

    # 每批图片单独建立输出目录
    batch_output_dir = (
        OUTPUT_DIR / input_dir.name
    )

    batch_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    total = len(image_files)
    success = 0
    failed = 0

    records = []

    print("\n================================")
    print("PixelCraft 批量拼豆图纸生成")
    print("================================")

    print(f"输入目录：{input_dir}")
    print(f"输出目录：{batch_output_dir}")
    print(f"图片数量：{total}")
    print(f"使用算法：{algorithm}")
    print(f"目标颜色数：{K}")
    print(f"网格宽度：{grid_size}")

    for index, image_path in enumerate(
        image_files, start=1
    ):

        print("\n--------------------------------")
        print(f"正在处理：{index}/{total}")
        print(f"图片名称：{image_path.name}")
        print("--------------------------------")

        output_path = (
            batch_output_dir /
            f"{image_path.stem}_{algorithm}_{grid_size}.png"
        )

        try:

            bead_grid, palette, pattern = generate_bead_pattern(
                image_path=image_path,
                algorithm=algorithm,
                grid_size=grid_size,
                cell_size=cell_size,
                output_path=output_path,
                K=K,
                merge_colors=merge_colors,
                merge_delta_e=merge_delta_e,
                clean_isolated=clean_isolated,
                clean_min_area=clean_min_area,
            )

            success += 1

            records.append({
                "图片名称": image_path.name,
                "使用算法": algorithm,
                "网格尺寸": f"{bead_grid.shape[1]}×{bead_grid.shape[0]}",
                "实际颜色数": len(
                    calculate_bead_statistics(
                        bead_grid, palette
                    )
                ),
                "拼豆总数": bead_grid.size,
                "生成状态": "成功",
                "输出文件": str(output_path)
            })

            print(f"完成：{image_path.name}")

        except Exception as e:

            failed += 1

            records.append({
                "图片名称": image_path.name,
                "使用算法": algorithm,
                "网格尺寸": "",
                "实际颜色数": "",
                "拼豆总数": "",
                "生成状态": "失败",
                "输出文件": str(e)
            })

            print(f"处理失败：{image_path.name}")
            print(f"错误原因：{e}")

    # 保存批量处理记录
    csv_path = (
        batch_output_dir / "批量生成记录.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "图片名称",
                "使用算法",
                "网格尺寸",
                "实际颜色数",
                "拼豆总数",
                "生成状态",
                "输出文件"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    # 汇总
    print("\n================================")
    print("批量转换任务结束")
    print("================================")

    print(f"总图片数：{total}")
    print(f"成功数量：{success}")
    print(f"失败数量：{failed}")
    print(f"结果目录：{batch_output_dir}")
    print(f"处理记录：{csv_path}")


# ============================================================
# 7. 主程序入口
# ============================================================

if __name__ == "__main__":

    batch_generate_patterns(
        input_dir=INPUT_DIR / "popmart_plush_dolls8",

        algorithm="A",

        grid_size=52,
        cell_size=24,

        K=64,

        merge_colors=True,
        merge_delta_e=5.0,

        clean_isolated=True,
        clean_min_area=3,
    )


# ============================================================
# 6. 主程序测试入口
# ============================================================

"""if __name__ == "__main__":

    image_path = (
        INPUT_DIR / "input4.png"
    )

    bead_grid, palette, pattern = generate_bead_pattern(
        image_path=image_path,
        algorithm="A",
        grid_size=52,
        cell_size=24
    )"""
