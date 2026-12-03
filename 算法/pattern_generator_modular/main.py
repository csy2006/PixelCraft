# -*- coding: utf-8 -*-
"""
拼豆图纸生成系统 - 启动入口

联动本文件夹内的模块：
    config.py           路径配置
    color_algorithms.py Lab 量化 / 误差扩散 / 颜色合并 / 孤立点清理
    grid_mapper.py      高清图 → 拼豆网格
    pattern_renderer.py 材料统计 / 图纸绘制
    pipeline.py         单张图纸完整流程
    batch_runner.py     批量生成流程

运行：
    python "算法/pattern_generator_modular/main.py"                    # 默认批量
    python "算法/pattern_generator_modular/main.py" --algorithm C \
        --input-dir input_images/sanrio --K 32 --grid-size 52          # 指定参数
"""

import argparse

try:
    from .config import INPUT_DIR
    from .batch_runner import batch_generate_patterns
except ImportError:
    from config import INPUT_DIR
    from batch_runner import batch_generate_patterns


def main():
    """启动函数：解析参数并调用批量生成流程。"""
    parser = argparse.ArgumentParser(
        description="PixelCraft 拼豆图纸生成系统（模块化版）"
    )

    parser.add_argument(
        "--input-dir",
        default=str(INPUT_DIR / "popmart_plush_dolls8"),
        help="输入图片文件夹（默认：input_images/popmart_plush_dolls8）",
    )
    parser.add_argument(
        "--algorithm",
        default="A",
        choices=["A", "B", "C", "D"],
        help="算法：A=K-means, B=Median Cut, C=K-means+FS, D=MedianCut+FS",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=52,
        help="拼豆网格宽度（默认 52）",
    )
    parser.add_argument(
        "--cell-size",
        type=int,
        default=24,
        help="每格绘制像素尺寸（默认 24）",
    )
    parser.add_argument(
        "--K",
        type=int,
        default=64,
        help="量化目标颜色数（默认 64）",
    )
    parser.add_argument(
        "--merge-delta-e",
        type=float,
        default=5.0,
        help="颜色合并的 Lab ΔE 阈值（默认 5.0）",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="关闭颜色合并",
    )
    parser.add_argument(
        "--clean-min-area",
        type=int,
        default=3,
        help="孤立点清理的面积阈值（默认 3）",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="关闭孤立点清理",
    )

    args = parser.parse_args()

    batch_generate_patterns(
        input_dir=args.input_dir,
        algorithm=args.algorithm,
        grid_size=args.grid_size,
        cell_size=args.cell_size,
        K=args.K,
        merge_colors=not args.no_merge,
        merge_delta_e=args.merge_delta_e,
        clean_isolated=not args.no_clean,
        clean_min_area=args.clean_min_area,
    )


if __name__ == "__main__":
    main()
