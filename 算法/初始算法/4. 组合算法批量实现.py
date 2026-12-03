
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans


# =========================
# 1. 实验参数
# =========================

INPUT_DIR = Path("input_images")
OUTPUT_DIR = Path("results-组合算法")

IMAGE_SIZE = (256, 256)
K_VALUES = [8, 16, 32]

IMAGE_FILES = [
    "input1.jpg",
    "input2.JPG",
    "input3.jpg",
    "ZV_05657(1).jpg"
]

OUTPUT_DIR.mkdir(exist_ok=True)


# =========================
# 2. 读取图片
# =========================

def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image.thumbnail(IMAGE_SIZE)
    return np.array(image)


# =========================
# 3. Median Cut 调色板生成
# =========================

def median_cut(pixels, k):
    boxes = [np.arange(len(pixels))]

    while len(boxes) < k:
        best_index = -1
        best_range = -1

        # 寻找当前颜色跨度最大的区域
        for i, indices in enumerate(boxes):
            if len(indices) < 2:
                continue

            box_pixels = pixels[indices]
            channel_ranges = (
                box_pixels.max(axis=0) -
                box_pixels.min(axis=0)
            )

            current_range = int(channel_ranges.max())

            if current_range > best_range:
                best_range = current_range
                best_index = i

        if best_index == -1:
            break

        indices = boxes.pop(best_index)
        box_pixels = pixels[indices]

        # 选择颜色跨度最大的 RGB 通道
        channel_ranges = (
            box_pixels.max(axis=0) -
            box_pixels.min(axis=0)
        )
        channel = int(np.argmax(channel_ranges))

        # 按照所选通道排序，再从中位数处分割
        order = np.argsort(box_pixels[:, channel])
        sorted_indices = indices[order]

        middle = len(sorted_indices) // 2

        boxes.append(sorted_indices[:middle])
        boxes.append(sorted_indices[middle:])

    # 计算每个区域的平均颜色
    palette = np.array([
        np.rint(pixels[indices].mean(axis=0))
        for indices in boxes
    ], dtype=np.uint8)

    return palette


# =========================
# 4. Floyd-Steinberg 误差扩散
# =========================

def floyd_steinberg(image_array, palette):
    image = image_array.astype(np.float64).copy()

    height, width = image.shape[:2]

    for y in range(height):
        for x in range(width):

            old_pixel = np.clip(
                image[y, x], 0, 255
            ).copy()

            # 寻找调色板中距离最近的颜色
            distances = np.sum(
                (palette - old_pixel) ** 2,
                axis=1
            )

            new_pixel = palette[np.argmin(distances)]

            # 计算量化误差
            error = old_pixel - new_pixel

            image[y, x] = new_pixel

            # 按 Floyd-Steinberg 权重扩散误差
            if x + 1 < width:
                image[y, x + 1] += error * (7 / 16)

            if x - 1 >= 0 and y + 1 < height:
                image[y + 1, x - 1] += error * (3 / 16)

            if y + 1 < height:
                image[y + 1, x] += error * (5 / 16)

            if x + 1 < width and y + 1 < height:
                image[y + 1, x + 1] += error * (1 / 16)

    return np.clip(image, 0, 255).astype(np.uint8)


# =========================
# 5. 图像评价指标
# =========================

def calculate_metrics(original, result):
    original_float = original.astype(np.float64)
    result_float = result.astype(np.float64)

    difference = original_float - result_float

    mae = np.mean(np.abs(difference))
    mse = np.mean(difference ** 2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10((255 ** 2) / mse)

    actual_colors = len(
        np.unique(result.reshape(-1, 3), axis=0)
    )

    return mae, mse, psnr, actual_colors


# =========================
# 6. 批量实验
# =========================

def main():
    all_results = []

    for image_file in IMAGE_FILES:

        image_path = INPUT_DIR / image_file

        if not image_path.exists():
            print(f"\n找不到图片，跳过：{image_path}")
            continue

        print("\n" + "=" * 55)
        print(f"正在处理图片：{image_file}")

        original = load_image(image_path)

        height, width = original.shape[:2]
        print(f"图片尺寸：{width} × {height}")

        pixels = original.reshape(-1, 3)

        for k in K_VALUES:

            print(f"\n当前颜色数量 K = {k}")

            # ---------------------------------
            # 实验 C：K-means + Floyd-Steinberg
            # ---------------------------------

            print("  [C] K-means + Floyd-Steinberg")

            start = time.perf_counter()

            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=10,
                random_state=42
            )

            model.fit(pixels)
            kmeans_palette = model.cluster_centers_

            palette_time = time.perf_counter() - start

            start = time.perf_counter()

            kmeans_result = floyd_steinberg(
                original,
                kmeans_palette
            )

            fs_time = time.perf_counter() - start
            total_time = palette_time + fs_time

            mae, mse, psnr, actual_colors = calculate_metrics(
                original, kmeans_result
            )

            output_path = OUTPUT_DIR / (
                f"{Path(image_file).stem}_K{k}_KMeans_FS.png"
            )

            Image.fromarray(kmeans_result).save(output_path)

            all_results.append({
                "图片": image_file,
                "算法": "K-means + Floyd-Steinberg",
                "K": k,
                "调色板生成时间(s)": round(palette_time, 6),
                "误差扩散时间(s)": round(fs_time, 6),
                "总时间(s)": round(total_time, 6),
                "MAE": round(float(mae), 6),
                "MSE": round(float(mse), 6),
                "PSNR(dB)": round(float(psnr), 6),
                "实际颜色数": actual_colors
            })

            print(
                f"    调色板生成：{palette_time:.4f}s"
            )
            print(
                f"    误差扩散：{fs_time:.4f}s"
            )
            print(
                f"    总耗时：{total_time:.4f}s"
            )
            print(
                f"    MAE={mae:.4f}, MSE={mse:.4f}, PSNR={psnr:.4f}"
            )

            # ---------------------------------
            # 实验 D：Median Cut + Floyd-Steinberg
            # ---------------------------------

            print("  [D] Median Cut + Floyd-Steinberg")

            start = time.perf_counter()

            median_palette = median_cut(pixels, k)

            palette_time = time.perf_counter() - start

            start = time.perf_counter()

            median_result = floyd_steinberg(
                original,
                median_palette.astype(np.float64)
            )

            fs_time = time.perf_counter() - start
            total_time = palette_time + fs_time

            mae, mse, psnr, actual_colors = calculate_metrics(
                original, median_result
            )

            output_path = OUTPUT_DIR / (
                f"{Path(image_file).stem}_K{k}_MedianCut_FS.png"
            )

            Image.fromarray(median_result).save(output_path)

            all_results.append({
                "图片": image_file,
                "算法": "Median Cut + Floyd-Steinberg",
                "K": k,
                "调色板生成时间(s)": round(palette_time, 6),
                "误差扩散时间(s)": round(fs_time, 6),
                "总时间(s)": round(total_time, 6),
                "MAE": round(float(mae), 6),
                "MSE": round(float(mse), 6),
                "PSNR(dB)": round(float(psnr), 6),
                "实际颜色数": actual_colors
            })

            print(
                f"    调色板生成：{palette_time:.4f}s"
            )
            print(
                f"    误差扩散：{fs_time:.4f}s"
            )
            print(
                f"    总耗时：{total_time:.4f}s"
            )
            print(
                f"    MAE={mae:.4f}, MSE={mse:.4f}, PSNR={psnr:.4f}"
            )

    # =========================
    # 7. 保存实验数据
    # =========================

    if all_results:
        csv_path = OUTPUT_DIR / "Floyd_Steinberg实验数据.csv"

        fieldnames = list(all_results[0].keys())

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(all_results)

        print("\n" + "=" * 55)
        print("全部实验完成！")
        print(f"成功实验次数：{len(all_results)}")
        print(f"实验数据：{csv_path}")
        print(f"结果图片目录：{OUTPUT_DIR}")

    else:
        print("\n没有完成任何实验，请检查输入图片目录。")


if __name__ == "__main__":
    main()
