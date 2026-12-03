# -*- coding: utf-8 -*-
"""
单张图纸生成流程模块

原文件位置：算法/pattern_generator.py 第 5 节「generate_bead_pattern」
本模块负责联动其他模块：
    config              -> 路径
    color_algorithms    -> 量化 / 误差扩散 / 颜色合并 / 孤立点清理
    grid_mapper         -> 高清图映射到拼豆网格
    pattern_renderer    -> 统计 / 绘图

算法逻辑与参数逐字保留，未改动。
"""

from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .config import OUTPUT_DIR, PROJECT_DIR
    from .color_algorithms import (
        kmeans_quantize_lab,
        median_cut_lab,
        floyd_steinberg_lab,
        merge_similar_colors,
        remap_to_palette,
        clean_isolated_cells,
    )
    from .grid_mapper import image_to_bead_grid
    from .pattern_renderer import (
        calculate_bead_statistics,
        draw_bead_pattern,
    )
except ImportError:
    from config import OUTPUT_DIR, PROJECT_DIR
    from color_algorithms import (
        kmeans_quantize_lab,
        median_cut_lab,
        floyd_steinberg_lab,
        merge_similar_colors,
        remap_to_palette,
        clean_isolated_cells,
    )
    from grid_mapper import image_to_bead_grid
    from pattern_renderer import (
        calculate_bead_statistics,
        draw_bead_pattern,
    )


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
