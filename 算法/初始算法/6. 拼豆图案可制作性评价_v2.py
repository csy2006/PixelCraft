# -*- coding: utf-8 -*-
"""
拼豆图案可制作性评价实验（第二版，独立脚本，不修改任何原有脚本与已有数据）

相比第一版的改动：
1. 网格映射改为“保持原始宽高比”的矩形网格：
   - 网格最长边固定为 32 或 64；
   - 另一边按缩放图片（最长边 256）的宽高比计算并四舍五入取整数。
     例：150×256 -> 19×32 或 38×64；171×256 -> 21×32 或 43×64；
         256×171 -> 32×21 或 64×43（宽×高）。
   因此每个格子对应原图近似正方形的区域，不拉伸图片比例。

2. 评价指标在第一版基础上新增：
   小色块覆盖格子数、小色块覆盖率、平均连通区域面积、最大连通区域面积。

四组算法（与现有算法脚本实现完全一致）：
    A = K-means；B = Median Cut；C = K-means + Floyd-Steinberg；
    D = Median Cut + Floyd-Steinberg。K=16，random_state=42。

======================== 指标精确定义 ========================
网格映射：将缩放后的量化图 Q(H×W) 按 grid_h×grid_w 均匀划分为连续、不重叠、
    覆盖全部像素的矩形块（np.array_split），每块颜色取块内像素颜色的众数
    （并列取数值最小者）。格子颜色必来自调色板，不产生新颜色。

邻域：四邻域（上/下/左/右）。

连通区域：颜色完全相同且四邻域相连的格子集；不同颜色即使相邻也不合并
    （并查集实现，只合并右邻与下邻，等价四邻域）。

孤立格子数量：四邻域无同色邻居的格子数，恒等于“面积为 1 的连通区域数”。
连通区域数量：连通区域总数。
小色块数量：面积 ≤ 3 格的连通区域数。
小色块比例 = 小色块数量 / 连通区域总数。
小色块覆盖格子数 = 所有面积 ≤ 3 格的连通区域所包含的格子总数。
小色块覆盖率 = 小色块覆盖格子数 / 网格总格子数。
平均连通区域面积 = 网格总格子数 / 连通区域总数。
最大连通区域面积 = 面积最大的连通区域的格子数。
实际颜色数 = 网格中实际出现过的不同颜色数（≤K，若颜色消失如实记录 <K）。

所有统计基于最终拼豆网格（格子），不是原始像素图。
"""

import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans

# ================= 实验参数 =================
INPUT_DIR = Path("input_images")
OUTPUT_DIR = Path("results-拼豆评价-v2")
if not OUTPUT_DIR.exists():
    OUTPUT_DIR.mkdir(parents=True)

IMAGE_SIZE = (512, 512)       # 缩放：最长边 256，保持比例
K = 16
GRID_LONG_EDGES = [32, 64]    # 网格最长边
RANDOM_SEED = 42
IMAGE_FILES = [
    "input1.jpg",
    "input2.JPG",
    "input3.jpg",
    "ZV_05657(1).jpg",
]
CELL_SIZE = {32: 8, 64: 5}    # 可视化时每个格子的像素边长


# ================= 1. 图片读取 =================
def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image.thumbnail(IMAGE_SIZE)
    return np.array(image)  # H × W × 3, uint8


# ================= 2. 网格尺寸计算（保持宽高比）=================
def compute_grid_size(height, width, long_edge):
    """
    最长边固定为 long_edge，另一边按宽高比四舍五入。
    返回 (grid_h, grid_w)。
    """
    if height >= width:
        grid_h = long_edge
        grid_w = max(1, int(round(width / height * long_edge)))
    else:
        grid_w = long_edge
        grid_h = max(1, int(round(height / width * long_edge)))
    return grid_h, grid_w


# ================= 3. K-means（A 组）=================
def kmeans_quantize(pixels):
    model = KMeans(
        n_clusters=K, init="k-means++", n_init=10, random_state=RANDOM_SEED
    )
    labels = model.fit_predict(pixels)
    centers = model.cluster_centers_  # float, K×3
    new_pixels = np.clip(centers[labels], 0, 255).astype(np.uint8)
    return new_pixels, centers


# ================= 4. Median Cut（B 组）=================
def median_cut(pixels, k):
    boxes = [np.arange(len(pixels))]
    while len(boxes) < k:
        best_index, best_range = -1, -1
        for i, indices in enumerate(boxes):
            if len(indices) < 2:
                continue
            r = int((pixels[indices].max(axis=0)
                     - pixels[indices].min(axis=0)).max())
            if r > best_range:
                best_range, best_index = r, i
        if best_index == -1:
            break
        indices = boxes.pop(best_index)
        bp = pixels[indices]
        channel = int(np.argmax(bp.max(axis=0) - bp.min(axis=0)))
        order = np.argsort(bp[:, channel])
        si = indices[order]
        middle = len(si) // 2
        boxes.append(si[:middle])
        boxes.append(si[middle:])

    palette = np.array(
        [np.rint(pixels[b].mean(axis=0)) for b in boxes], dtype=np.uint8
    )
    labels = np.empty(len(pixels), dtype=np.int32)
    for i, b in enumerate(boxes):
        labels[b] = i
    return palette[labels], palette


# ================= 5. Floyd-Steinberg =================
def floyd_steinberg(image_array, palette):
    image = image_array.astype(np.float64).copy()
    h, w = image.shape[:2]
    for y in range(h):
        for x in range(w):
            old = np.clip(image[y, x], 0, 255).copy()
            new = palette[np.argmin(np.sum((palette - old) ** 2, axis=1))]
            err = old - new
            image[y, x] = new
            if x + 1 < w:
                image[y, x + 1] += err * (7 / 16)
            if x - 1 >= 0 and y + 1 < h:
                image[y + 1, x - 1] += err * (3 / 16)
            if y + 1 < h:
                image[y + 1, x] += err * (5 / 16)
            if x + 1 < w and y + 1 < h:
                image[y + 1, x + 1] += err * (1 / 16)
    return np.clip(image, 0, 255).astype(np.uint8)


# ================= 6. 网格映射（分块众数，矩形网格）=================
def rgb_to_int(arr):
    return (arr[:, :, 0].astype(np.int32) << 16) \
        | (arr[:, :, 1].astype(np.int32) << 8) | arr[:, :, 2].astype(np.int32)


def to_grid(quantized, grid_h, grid_w):
    height, width = quantized.shape[:2]
    flat = rgb_to_int(quantized)
    row_ids = np.array_split(np.arange(height), grid_h)
    col_ids = np.array_split(np.arange(width), grid_w)
    grid = np.empty((grid_h, grid_w), dtype=np.int32)
    for i in range(grid_h):
        for j in range(grid_w):
            block = flat[np.ix_(row_ids[i], col_ids[j])]
            vals, counts = np.unique(block, return_counts=True)
            grid[i, j] = vals[np.argmax(counts)]
    return grid


# ================= 7. 连通域统计（四邻域 + 并查集）=================
def analyze_grid(grid, grid_h, grid_w):
    n = grid_h * grid_w
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(grid_h):
        for j in range(grid_w):
            idx = i * grid_w + j
            color = grid[i, j]
            if j + 1 < grid_w and grid[i, j + 1] == color:
                union(idx, idx + 1)
            if i + 1 < grid_h and grid[i + 1, j] == color:
                union(idx, idx + grid_w)

    area = Counter(find(idx) for idx in range(n))
    areas = list(area.values())

    total_cells = grid_h * grid_w
    n_regions = len(areas)
    isolated = sum(1 for a in areas if a == 1)
    small_count = sum(1 for a in areas if a <= 3)
    small_ratio = small_count / n_regions if n_regions else 0.0
    small_cells = sum(a for a in areas if a <= 3)
    small_cell_ratio = small_cells / total_cells if total_cells else 0.0
    avg_area = total_cells / n_regions if n_regions else 0.0
    max_area = max(areas) if areas else 0
    n_colors = len(np.unique(grid))

    return {
        "孤立格子数": isolated,
        "连通区域数": n_regions,
        "小色块数量": small_count,
        "小色块比例": small_ratio,
        "小色块覆盖格子数": small_cells,
        "小色块覆盖率": small_cell_ratio,
        "平均连通区域面积": avg_area,
        "最大连通区域面积": max_area,
        "实际颜色数": n_colors,
    }


# ================= 8. 可视化 =================
def render_grid(grid, grid_h, grid_w, cell):
    img = Image.new("RGB", (grid_w * cell, grid_h * cell), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for i in range(grid_h):
        for j in range(grid_w):
            c = int(grid[i, j])
            r, g, b = (c >> 16) & 255, (c >> 8) & 255, c & 255
            x0, y0 = j * cell, i * cell
            draw.rectangle((x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1),
                           fill=(r, g, b))
    return img


def make_comparison(images, labels, out_path):
    w, h = images[0].size
    label_h, gap, cols = 30, 6, 2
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
        # 两行标签：第一行算法名，第二行指标，避免文字被裁切
        draw.multiline_text((x + 4, y + 3), lb, fill=(255, 255, 255), spacing=1)
        canvas.paste(im, (x, y + label_h))
    canvas.save(out_path)


# ================= 9. 主流程 =================
def main():
    csv_path = OUTPUT_DIR / "拼豆可制作性评价_v2.csv"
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

        t0 = time.perf_counter()
        a_flat, kmeans_centers = kmeans_quantize(pixels)
        A = a_flat.reshape(height, width, 3)
        t_kmeans = time.perf_counter() - t0

        t0 = time.perf_counter()
        b_flat, median_palette = median_cut(pixels, K)
        B = b_flat.reshape(height, width, 3)
        t_median = time.perf_counter() - t0

        t0 = time.perf_counter()
        C = floyd_steinberg(original, kmeans_centers)
        t_c = time.perf_counter() - t0

        t0 = time.perf_counter()
        D = floyd_steinberg(original, median_palette.astype(np.float64))
        t_d = time.perf_counter() - t0

        print(f"  量化耗时 A={t_kmeans:.3f}s B={t_median:.3f}s "
              f"C={t_c:.3f}s D={t_d:.3f}s")

        algorithms = {
            "A Kmeans": A,
            "B MedianCut": B,
            "C Kmeans+FS": C,
            "D MedianCut+FS": D,
        }

        for long_edge in GRID_LONG_EDGES:
            grid_h, grid_w = compute_grid_size(height, width, long_edge)
            cell = CELL_SIZE[long_edge]
            # 校验：每个格子对应近似正方形的原图区域
            cell_h = height / grid_h
            cell_w = width / grid_w
            print(f"  [长边={long_edge}] 网格 {grid_w}×{grid_h} "
                  f"(原图 {width}×{height})，块高≈{cell_h:.2f} 块宽≈{cell_w:.2f}")

            images, labels = [], []
            for alg_name, quantized in algorithms.items():
                grid = to_grid(quantized, grid_h, grid_w)
                m = analyze_grid(grid, grid_h, grid_w)

                rows.append({
                    "图片名": filename,
                    "算法": alg_name,
                    "K": K,
                    "实际网格高度": grid_h,
                    "实际网格宽度": grid_w,
                    "孤立格子数": m["孤立格子数"],
                    "连通区域数": m["连通区域数"],
                    "小色块数量": m["小色块数量"],
                    "小色块比例": round(m["小色块比例"], 6),
                    "小色块覆盖格子数": m["小色块覆盖格子数"],
                    "小色块覆盖率": round(m["小色块覆盖率"], 6),
                    "平均连通区域面积": round(m["平均连通区域面积"], 4),
                    "最大连通区域面积": m["最大连通区域面积"],
                    "实际颜色数": m["实际颜色数"],
                })

                print(f"    {alg_name:<14s} 孤立={m['孤立格子数']:<4d} "
                      f"连通={m['连通区域数']:<4d} 小色块={m['小色块数量']:<4d} "
                      f"覆盖={m['小色块覆盖格子数']:<4d} "
                      f"均面积={m['平均连通区域面积']:.2f} "
                      f"最大面积={m['最大连通区域面积']} 颜色={m['实际颜色数']}")

                images.append(render_grid(grid, grid_h, grid_w, cell))
                labels.append(
                    f"{alg_name}\n"
                    f"iso={m['孤立格子数']} reg={m['连通区域数']} "
                    f"col={m['实际颜色数']}"
                )

            out_img = OUTPUT_DIR / f"{stem}_拼豆网格_{grid_w}x{grid_h}.png"
            make_comparison(images, labels, out_img)

    fieldnames = [
        "图片名", "算法", "K", "实际网格高度", "实际网格宽度",
        "孤立格子数", "连通区域数", "小色块数量", "小色块比例",
        "小色块覆盖格子数", "小色块覆盖率",
        "平均连通区域面积", "最大连通区域面积", "实际颜色数",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n===== 实验完成 =====")
    print(f"CSV 结果：{csv_path}")
    print(f"可视化目录：{OUTPUT_DIR}")
    print(f"共 {len(rows)} 条记录（{len(IMAGE_FILES)} 图 × 4 算法 × "
          f"{len(GRID_LONG_EDGES)} 网格）")


if __name__ == "__main__":
    main()
