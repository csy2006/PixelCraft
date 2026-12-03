# -*- coding: utf-8 -*-
"""
批量生成图纸模块

原文件位置：算法/pattern_generator.py 第 6 节「batch_generate_patterns」
联动 pipeline + pattern_renderer + config，逻辑逐字保留。
"""

import csv
from pathlib import Path

try:
    from .config import OUTPUT_DIR
    from .pipeline import generate_bead_pattern
    from .pattern_renderer import calculate_bead_statistics
except ImportError:
    from config import OUTPUT_DIR
    from pipeline import generate_bead_pattern
    from pattern_renderer import calculate_bead_statistics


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
