
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

# =========================
# 1. 实验参数
# =========================

INPUT_DIR = Path("input_images")
OUTPUT_DIR = Path("results")

IMAGE_SIZE = (256, 256)  # 最长边限制，保持原图比例
K_VALUES = [8, 16, 32]

OUTPUT_DIR.mkdir(exist_ok=True)

# 指定本次参与实验的图片
IMAGE_FILES = [
    "input1.jpg",
    "input2.JPG",
    "input3.jpg",
    "ZV_05657(1).jpg"
]


# =========================
# 2. 图片读取
# =========================

def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image.thumbnail(IMAGE_SIZE)

    image_array = np.array(image)
    height, width = image_array.shape[:2]
    pixels = image_array.reshape(-1, 3)

    return image_array, pixels, height, width


# =========================
# 3. K-means 颜色量化
# =========================

def kmeans_quantization(pixels, k):
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    start_time = time.perf_counter()
    labels = model.fit_predict(pixels)
    elapsed_time = time.perf_counter() - start_time

    centers = model.cluster_centers_

    new_pixels = centers[labels]
    new_pixels = np.clip(new_pixels, 0, 255).astype(np.uint8)

    return new_pixels, elapsed_time, centers


# =========================
# 4. 计算评价指标
# =========================

def calculate_metrics(original, quantized):
    diff = original.astype(np.float64) - quantized.astype(np.float64)

    mae = np.mean(np.abs(diff))
    mse = np.mean(diff ** 2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10(255 ** 2 / mse)

    return mae, mse, psnr


# =========================
# 5. 批量实验
# =========================

for filename in IMAGE_FILES:

    image_path = INPUT_DIR / filename

    if not image_path.exists():
        print(f"\n找不到图片，跳过：{filename}")
        continue

    print(f"\n正在处理：{filename}")

    original, pixels, height, width = load_image(image_path)

    print(f"缩放后尺寸：{width} × {height}")

    for k in K_VALUES:

        quantized_pixels, elapsed_time, centers = (
            kmeans_quantization(pixels, k)
        )

        quantized_image = quantized_pixels.reshape(
            height, width, 3
        )

        mae, mse, psnr = calculate_metrics(
            original, quantized_image
        )

        result_image = Image.fromarray(quantized_image)

        output_name = f"{Path(filename).stem}_k{k}.png"
        result_path = OUTPUT_DIR / output_name

        result_image.save(result_path)

        print(
            f"K={k:2d} | "
            f"耗时={elapsed_time:.4f}s | "
            f"MAE={mae:.4f} | "
            f"MSE={mse:.4f} | "
            f"PSNR={psnr:.2f}dB | "
            f"颜色数={len(centers)}"
        )

print("\n全部 K-means 实验完成！")
