
def median_cut(pixels, k):
    """
    pixels: N×3 的 RGB 像素数组
    k: 目标颜色数量
    """
    # 每个区域保存像素在原数组中的索引
    boxes = [np.arange(len(pixels))]

    while len(boxes) < k:
        # 找到跨度最大的、且至少包含两个像素的区域
        best_index = -1
        best_range = -1

        for i, indices in enumerate(boxes):
            if len(indices) < 2:
                continue

            box_pixels = pixels[indices]
            channel_ranges = (
                box_pixels.max(axis=0) - box_pixels.min(axis=0)
            )

            current_range = int(channel_ranges.max())

            if current_range > best_range:
                best_range = current_range
                best_index = i

        # 没有可继续切分的区域
        if best_index == -1:
            break

        # 取出待切分区域
        indices = boxes.pop(best_index)
        box_pixels = pixels[indices]

        # 找到 RGB 跨度最大的通道
        channel_ranges = (
            box_pixels.max(axis=0) - box_pixels.min(axis=0)
        )
        channel = int(np.argmax(channel_ranges))

        # 按该通道的数值排序
        order = np.argsort(box_pixels[:, channel])
        sorted_indices = indices[order]

        # 从中位数位置切分
        middle = len(sorted_indices) // 2

        left_box = sorted_indices[:middle]
        right_box = sorted_indices[middle:]

        boxes.append(left_box)
        boxes.append(right_box)

    # 计算每个区域的平均 RGB 颜色
    palette = np.array([
        np.rint(pixels[indices].mean(axis=0))
        for indices in boxes
    ], dtype=np.uint8)

    # 将每个原始像素映射回所属区域的代表色
    labels = np.empty(len(pixels), dtype=np.int32)

    for i, indices in enumerate(boxes):
        labels[indices] = i

    new_pixels = palette[labels]

    return new_pixels, palette

"2"
import time
from pathlib import Path

import numpy as np
from PIL import Image


# 1. 实验参数
INPUT_DIR = Path("input_images")
OUTPUT_DIR = Path("results")

IMAGE_SIZE = (256, 256)
K_VALUES = [8, 16, 32]

IMAGE_FILES = [
    "input1.jpg",
    "input2.JPG",
    "input3.jpg",
    "ZV_05657(1).jpg"
]

OUTPUT_DIR.mkdir(exist_ok=True)


# 2. 图片读取
def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image.thumbnail(IMAGE_SIZE)

    image_array = np.array(image)
    height, width = image_array.shape[:2]
    pixels = image_array.reshape(-1, 3)

    return image_array, pixels, height, width


# 3. Median Cut 核心算法
def median_cut(pixels, k):
    boxes = [np.arange(len(pixels))]

    while len(boxes) < k:
        best_index = -1
        best_range = -1

        for i, indices in enumerate(boxes):
            if len(indices) < 2:
                continue

            box_pixels = pixels[indices]
            channel_ranges = (
                box_pixels.max(axis=0) - box_pixels.min(axis=0)
            )

            current_range = int(channel_ranges.max())

            if current_range > best_range:
                best_range = current_range
                best_index = i

        if best_index == -1:
            break

        indices = boxes.pop(best_index)
        box_pixels = pixels[indices]

        channel_ranges = (
            box_pixels.max(axis=0) - box_pixels.min(axis=0)
        )
        channel = int(np.argmax(channel_ranges))

        order = np.argsort(box_pixels[:, channel])
        sorted_indices = indices[order]

        middle = len(sorted_indices) // 2

        boxes.append(sorted_indices[:middle])
        boxes.append(sorted_indices[middle:])

    palette = np.array([
        np.rint(pixels[indices].mean(axis=0))
        for indices in boxes
    ], dtype=np.uint8)

    labels = np.empty(len(pixels), dtype=np.int32)

    for i, indices in enumerate(boxes):
        labels[indices] = i

    new_pixels = palette[labels]

    return new_pixels, palette


# 4. 计算评价指标
def calculate_metrics(original, quantized):
    diff = (
        original.astype(np.float64)
        - quantized.astype(np.float64)
    )

    mae = np.mean(np.abs(diff))
    mse = np.mean(diff ** 2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10(255 ** 2 / mse)

    return mae, mse, psnr


# 5. 批量实验
for filename in IMAGE_FILES:
    image_path = INPUT_DIR / filename

    if not image_path.exists():
        print(f"\n找不到图片，跳过：{filename}")
        continue

    print(f"\n正在处理：{filename}")

    original, pixels, height, width = load_image(image_path)

    print(f"缩放后尺寸：{width} × {height}")

    for k in K_VALUES:
        start_time = time.perf_counter()

        quantized_pixels, palette = median_cut(pixels, k)

        elapsed_time = time.perf_counter() - start_time

        quantized_image = quantized_pixels.reshape(
            height, width, 3
        )

        mae, mse, psnr = calculate_metrics(
            original, quantized_image
        )

        output_name = (
            f"{Path(filename).stem}_median_k{k}.png"
        )

        result_path = OUTPUT_DIR / output_name

        Image.fromarray(quantized_image).save(result_path)

        print(
            f"K={k:2d} | "
            f"耗时={elapsed_time:.4f}s | "
            f"MAE={mae:.4f} | "
            f"MSE={mse:.4f} | "
            f"PSNR={psnr:.2f}dB | "
            f"颜色数={len(palette)}"
        )

print("\n全部 Median Cut 实验完成！")
