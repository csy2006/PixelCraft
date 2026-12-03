# -*- coding: utf-8 -*-
"""
高清量化图像 → 拼豆网格映射模块

原文件位置：算法/pattern_generator.py 中「image_to_bead_grid」函数
算法逻辑逐字保留（SLIC 超像素 + 边缘梯度加权 + 区域连续性保护）。
"""

import numpy as np
from skimage.segmentation import slic, find_boundaries
from skimage.filters import sobel

try:
    from .color_algorithms import nearest_palette_indices
except ImportError:
    from color_algorithms import nearest_palette_indices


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
