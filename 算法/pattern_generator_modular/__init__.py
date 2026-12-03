# -*- coding: utf-8 -*-
"""
PixelCraft 拼豆图纸生成模块（拆分版）

对源文件 算法/pattern_generator.py 的模块化重构，算法逻辑未改动。
可直接作为包导入，也可从文件夹内直接运行 main.py。

包导入示例：
    from 算法.pattern_generator_modular import generate_bead_pattern

直接运行示例：
    python "算法/pattern_generator_modular/main.py" --algorithm A
"""

from .config import INPUT_DIR, OUTPUT_DIR, PROJECT_DIR
from .color_algorithms import (
    nearest_palette_indices,
    remap_to_palette,
    kmeans_quantize_lab,
    median_cut_lab,
    floyd_steinberg_lab,
    merge_similar_colors,
    clean_isolated_cells,
)
from .grid_mapper import image_to_bead_grid
from .pattern_renderer import (
    calculate_bead_statistics,
    draw_bead_pattern,
)
from .pipeline import generate_bead_pattern
from .batch_runner import batch_generate_patterns

__all__ = [
    "INPUT_DIR",
    "OUTPUT_DIR",
    "PROJECT_DIR",
    "nearest_palette_indices",
    "remap_to_palette",
    "kmeans_quantize_lab",
    "median_cut_lab",
    "floyd_steinberg_lab",
    "merge_similar_colors",
    "clean_isolated_cells",
    "image_to_bead_grid",
    "calculate_bead_statistics",
    "draw_bead_pattern",
    "generate_bead_pattern",
    "batch_generate_patterns",
]
