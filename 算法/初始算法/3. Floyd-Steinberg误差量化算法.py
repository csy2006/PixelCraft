
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans


# 1. 实验参数
INPUT_DIR = Path("input_images")
OUTPUT_DIR = Path("results")

IMAGE_SIZE = (256, 256)
K = 16

IMAGE_FILE = "input1.jpg"

OUTPUT_DIR.mkdir(exist_ok=True)


# 2. 读取图片
def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image.thumbnail(IMAGE_SIZE)

    image_array = np.array(image)

    return image_array


# 3. 寻找调色板中距离最近的颜色
def find_nearest_color(pixel, palette):
    distances = np.sum((palette - pixel) ** 2, axis=1)

    index = np.argmin(distances)

    return palette[index]


# 4. Floyd-Steinberg 误差扩散
def floyd_steinberg(image_array, palette):

    image = image_array.astype(np.float64).copy()

    height, width = image.shape[:2]

    for y in range(height):
        for x in range(width):

            # 获取当前像素，并限制到合法 RGB 范围
            old_pixel = np.clip(image[y, x], 0, 255).copy()

            # 寻找调色板中最近的颜色
            new_pixel = find_nearest_color(old_pixel, palette)

            # 计算量化误差
            error = old_pixel - new_pixel

            # 当前像素替换为调色板颜色
            image[y, x] = new_pixel

            # 误差扩散：右侧
            if x + 1 < width:
                image[y, x + 1] += error * (7 / 16)

            # 误差扩散：左下
            if x - 1 >= 0 and y + 1 < height:
                image[y + 1, x - 1] += error * (3 / 16)

            # 误差扩散：正下方
            if y + 1 < height:
                image[y + 1, x] += error * (5 / 16)

            # 误差扩散：右下
            if x + 1 < width and y + 1 < height:
                image[y + 1, x + 1] += error * (1 / 16)

    return np.clip(image, 0, 255).astype(np.uint8)


# 5. 主程序
def main():

    image_path = INPUT_DIR / IMAGE_FILE

    if not image_path.exists():
        print(f"找不到图片：{image_path}")
        return

    print(f"正在处理：{IMAGE_FILE}")

    original = load_image(image_path)

    height, width = original.shape[:2]

    print(f"图片尺寸：{width} × {height}")

    pixels = original.reshape(-1, 3)

    # 第一步：使用 K-means 生成调色板
    print("\n正在生成 K-means 调色板...")

    model = KMeans(
        n_clusters=K,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    model.fit(pixels)

    palette = model.cluster_centers_

    print(f"调色板生成完成，颜色数：{len(palette)}")

    # 第二步：执行 Floyd-Steinberg
    print("\n正在执行 Floyd-Steinberg 误差扩散...")

    start_time = time.perf_counter()

    result = floyd_steinberg(original, palette)

    elapsed_time = time.perf_counter() - start_time

    # 第三步：保存图片
    output_path = OUTPUT_DIR / "input1_floyd_steinberg.png"

    Image.fromarray(result).save(output_path)

    print(f"\n处理完成！")
    print(f"误差扩散耗时：{elapsed_time:.4f}s")
    print(f"结果图片：{output_path}")


if __name__ == "__main__":
    main()
