# -*- coding: utf-8 -*-
"""
拼豆图案可制作性评价实验（独立脚本，不修改任何原有算法脚本）

实验目的：
    对四种颜色量化结果（A/B/C/D）在拼豆网格上进行"可制作性"量化评价，
    重点考察：孤立格子、连通区域、小色块、实际使用颜色数。

四组算法（与现有算法脚本实现完全一致）：
    A = K-means 颜色量化（无误差扩散）
    B = Median Cut 颜色量化（无误差扩散）
    C = K-means + Floyd-Steinberg 误差扩散
    D = Median Cut + Floyd-Steinberg 误差扩散

固定参数：
    K = 16；K-means 使用 init="k-means++", n_init=10, random_state=42；
    网格尺寸 = 32×32 与 64×64。

======================== 各指标的精确定义 ========================
1. 网格映射（block-mode 众数）：
    将缩放后（最长边 256）的量化图 Q(H×W) 均匀划分为 G×G 个连续、
    不重叠、覆盖全部像素的矩形块（用 np.array_split 保证每块非空）。
    每个格子的颜色 = 该块内所有像素颜色的“众数”（出现次数最多的 RGB 颜色，
    并列时取数值最小者）。因此格子颜色必然来自调色板，不会产生新颜色。

2. 邻域：四邻域（上、下、左、右），不使用八邻域。

3. 连通区域：
    网格中“颜色完全相同”且“四邻域相连”的格子构成一个连通区域。
    不同颜色即使相邻也不算同一区域。用并查集合并，遍历时只合并右邻与下邻
    （等价于四邻域，左/上是右/下的反向）。

4. 孤立格子数量：
    四邻域内没有任何同色邻居的格子数量。
    其数值恒等于“面积为 1 的连通区域数量”。

5. 连通区域数量：上述连通区域的总数。

6. 小色块数量：面积 ≤ 3 个格子的连通区域数量。

7. 小色块比例 = 小色块数量 / 连通区域总数（0~1 的小数）。

8. 实际使用颜色数：网格中实际出现过的不同颜色数（≤ K，
    若因网格尺寸变化导致某些颜色消失，如实记录 < K 的值）。

注意：
    - 统计对象是 G×G 网格上的“格子”（32×32=1024 格 / 64×64=4096 格），
      不是 256×256 图像上的像素数量。
    - 本实验不提前假设 FS 会产生更多孤立格子，以实际数据为准。
"""

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans

# ================= 实验参数 =================
INPUT_DIR = Path("input_images")
OUTPUT_DIR = Path("results-拼豆评价")
if not OUTPUT_DIR.exists():
    OUTPUT_DIR.mkdir(parents=True)

IMAGE_SIZE = (256, 256)          # 最长边限制，保持原图比例
K = 16                           # 固定调色板颜色数
GRID_SIZES = [32, 64]            # 拼豆网格尺寸
RANDOM_SEED = 42                 # 固定随机种子，保证可复现
IMAGE_FILES = [
    "input1.jpg",
    "input2.JPG",
    "input3.jpg",
    "ZV_05657(1).jpg",
]
# 网格渲染时每个格子的像素边长（便于人工检查）
CELL_SIZE = {32: 8, 64: 5}


# ================= 1. 图片读取 =================
def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image.thumbnail(IMAGE_SIZE)
    return np.array(image)  # H × W × 3, uint8


# ================= 2. K-means 颜色量化（A 组）=================
def kmeans_quantize(pixels):
    model = KMeans(
        n_clusters=K,
        init="k-means++",
        n_init=10,
        random_state=RANDOM_SEED,
    )
    labels = model.fit_predict(pixels)
    centers = model.cluster_centers_  # float, K×3

    new_pixels = centers[labels]
    new_pixels = np.clip(new_pixels, 0, 255).astype(np.uint8)

    return new_pixels, centers


# ================= 3. Median Cut 颜色量化（B 组）=================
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

    palette = np.array(
        [np.rint(pixels[indices].mean(axis=0)) for indices in boxes],
        dtype=np.uint8,
    )

    labels = np.empty(len(pixels), dtype=np.int32)
    for i, indices in enumerate(boxes):
        labels[indices] = i

    return palette[labels], palette


# ================= 4. Floyd-Steinberg 误差扩散 =================
def floyd_steinberg(image_array, palette):
    image = image_array.astype(np.float64).copy()
    height, width = image.shape[:2]

    for y in range(height):
        for x in range(width):
            old_pixel = np.clip(image[y, x], 0, 255).copy()

            distances = np.sum((palette - old_pixel) ** 2, axis=1)
            new_pixel = palette[np.argmin(distances)]

            error = old_pixel - new_pixel
            image[y, x] = new_pixel

            if x + 1 < width:
                image[y, x + 1] += error * (7 / 16)
            if x - 1 >= 0 and y + 1 < height:
                image[y + 1, x - 1] += error * (3 / 16)
            if y + 1 < height:
                image[y + 1, x] += error * (5 / 16)
            if x + 1 < width and y + 1 < height:
                image[y + 1, x + 1] += error * (1 / 16)

    return np.clip(image, 0, 255).astype(np.uint8)


# ================= 5. 网格映射（分块众数）=================
def rgb_to_int(arr):
    """H×W×3 uint8 -> H×W int（每个颜色编码为单个整数，便于比较）"""
    return (
        arr[:, :, 0].astype(np.int32) << 16
    ) | (arr[:, :, 1].astype(np.int32) << 8) | arr[:, :, 2].astype(np.int32)


def to_grid(quantized, G):
    """
    将量化图(H×W) 映射为 G×G 拼豆网格，每个格子取块内颜色众数。
    返回 G×G 的 int 数组（每个元素是编码后的 RGB 颜色）。
    """
    height, width = quantized.shape[:2]
    flat = rgb_to_int(quantized)

    row_ids = np.array_split(np.arange(height), G)
    col_ids = np.array_split(np.arange(width), G)

    grid = np.empty((G, G), dtype=np.int32)
    for i in range(G):
        for j in range(G):
            block = flat[np.ix_(row_ids[i], col_ids[j])]
            vals, counts = np.unique(block, return_counts=True)
            grid[i, j] = vals[np.argmax(counts)]

    return grid


# ================= 6. 连通域统计（四邻域 + 并查集）=================
def analyze_grid(grid, G):
    """
    统计指标，返回 (孤立格子数, 连通区域数, 小色块数量, 小色块比例, 实际颜色数)
    """
    parent = list(range(G * G))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(G):
        for j in range(G):
            idx = i * G + j
            color = grid[i, j]
            # 只合并右邻与下邻，等价于四邻域
            if j + 1 < G and grid[i, j + 1] == color:
                union(idx, idx + 1)
            if i + 1 < G and grid[i + 1, j] == color:
                union(idx, idx + G)

    # 统计每个连通区域的面积
    from collections import Counter
    area = Counter()
    for idx in range(G * G):
        area[find(idx)] += 1

    areas = list(area.values())

    n_regions = len(areas)                       # 连通区域总数
    isolated = sum(1 for a in areas if a == 1)    # 孤立格子数 = 面积 1 的区域数
    small = sum(1 for a in areas if a <= 3)       # 小色块数量 = 面积 ≤ 3 的区域数
    small_ratio = small / n_regions if n_regions else 0.0

    n_colors = len(np.unique(grid))               # 实际使用颜色数

    return isolated, n_regions, small, small_ratio, n_colors


# ================= 7. 可视化渲染 =================
def render_grid(grid, G, cell):
    img = Image.new("RGB", (G * cell, G * cell), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    for i in range(G):
        for j in range(G):
            c = int(grid[i, j])
            r = (c >> 16) & 255
            g = (c >> 8) & 255
            b = c & 255
            x0 = j * cell
            y0 = i * cell
            # 每个格子填充 (cell-1)×(cell-1)，四周留 1px 白缝便于分辨格子
            draw.rectangle((x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1),
                           fill=(r, g, b))
    return img


def make_comparison(images, labels, out_path):
    """把四张渲染图拼成 2×2 对比图，顶部加标签条。"""
    w, h = images[0].size
    label_h = 18
    gap = 6
    cols = 2
    rows = (len(images) + cols - 1) // cols

    canvas_w = cols * (w + gap) + gap
    canvas_h = rows * (h + label_h + gap) + gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), (220, 220, 220))
    draw = ImageDraw.Draw(canvas)

    for idx, (im, lb) in enumerate(zip(images, labels)):
        r, c = divmod(idx, cols)
        x = gap + c * (w + gap)
        y = gap + r * (h + label_h + gap)
        draw.rectangle((x, y, x + w, y + label_h), fill=(40, 40, 40))
        draw.text((x + 4, y + 2), lb, fill=(255, 255, 255))
        canvas.paste(im, (x, y + label_h))

    canvas.save(out_path)


# ================= 8. 主流程 =================
def main():
    csv_path = OUTPUT_DIR / "拼豆可制作性评价.csv"
    rows = []

    for filename in IMAGE_FILES:
        image_path = INPUT_DIR / filename
        if not image_path.exists():
            print(f"[跳过] 找不到图片：{image_path}")
            continue

        stem = Path(filename).stem
        print(f"\n===== 处理图片：{filename} =====")

        original = load_image(image_path)
        height, width = original.shape[:2]
        pixels = original.reshape(-1, 3)

        # --- A：K-means ---
        t0 = time.perf_counter()
        a_pixels_flat, kmeans_centers = kmeans_quantize(pixels)
        A = a_pixels_flat.reshape(height, width, 3)
        t_kmeans = time.perf_counter() - t0

        # --- B：Median Cut ---
        t0 = time.perf_counter()
        b_pixels_flat, median_palette = median_cut(pixels, K)
        B = b_pixels_flat.reshape(height, width, 3)
        t_median = time.perf_counter() - t0

        # --- C：K-means + FS ---
        t0 = time.perf_counter()
        C = floyd_steinberg(original, kmeans_centers)
        t_c = time.perf_counter() - t0

        # --- D：Median Cut + FS ---
        t0 = time.perf_counter()
        D = floyd_steinberg(original, median_palette.astype(np.float64))
        t_d = time.perf_counter() - t0

        print(f"  A(Kmeans)={t_kmeans:.3f}s  B(Median)={t_median:.3f}s  "
              f"C(Kmeans+FS)={t_c:.3f}s  D(Median+FS)={t_d:.3f}s")

        algorithms = {
            "A_Kmeans": A,
            "B_MedianCut": B,
            "C_Kmeans_FS": C,
            "D_MedianCut_FS": D,
        }
        label_map = {
            "A_Kmeans": "A Kmeans",
            "B_MedianCut": "B MedianCut",
            "C_Kmeans_FS": "C Kmeans+FS",
            "D_MedianCut_FS": "D MedianCut+FS",
        }

        for G in GRID_SIZES:
            cell = CELL_SIZE[G]
            images = []
            labels = []

            for alg_name, quantized in algorithms.items():
                grid = to_grid(quantized, G)
                isolated, n_regions, small, small_ratio, n_colors = (
                    analyze_grid(grid, G)
                )

                rows.append({
                    "图片名": filename,
                    "算法": label_map[alg_name],
                    "K": K,
                    "网格尺寸": f"{G}x{G}",
                    "孤立格子数": isolated,
                    "连通区域数": n_regions,
                    "小色块数量": small,
                    "小色块比例": round(small_ratio, 6),
                    "实际颜色数": n_colors,
                })

                print(f"  G={G:<2d} {alg_name:<14s} "
                      f"孤立={isolated:<4d} 连通={n_regions:<4d} "
                      f"小色块={small:<4d} 比例={small_ratio:.4f} "
                      f"颜色={n_colors}")

                images.append(render_grid(grid, G, cell))
                labels.append(
                    f"{label_map[alg_name]}  iso={isolated} "
                    f"reg={n_regions} col={n_colors}"
                )

            out_img = OUTPUT_DIR / f"{stem}_拼豆网格_{G}.png"
            make_comparison(images, labels, out_img)

    # --- 写 CSV ---
    fieldnames = [
        "图片名", "算法", "K", "网格尺寸",
        "孤立格子数", "连通区域数", "小色块数量", "小色块比例", "实际颜色数",
    ]
    import csv
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n===== 实验完成 =====")
    print(f"CSV 结果：{csv_path}")
    print(f"可视化目录：{OUTPUT_DIR}")
    print(f"共输出 {len(rows)} 条记录（{len(IMAGE_FILES)} 图 × 4 算法 × "
          f"{len(GRID_SIZES)} 网格）")


if __name__ == "__main__":
    main()
