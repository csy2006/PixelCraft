# -*- coding: utf-8 -*-
"""
路径配置模块

原文件位置：算法/pattern_generator.py 第 1 节「项目路径」
拆分后层级多了一层，PROJECT_DIR 需要向上多退一级。
"""

from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ALGO_DIR = MODULE_DIR.parent
PROJECT_DIR = ALGO_DIR.parent

INPUT_DIR = PROJECT_DIR / "input_images"
OUTPUT_DIR = PROJECT_DIR / "output_patterns"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
