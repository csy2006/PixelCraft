# -*- coding: utf-8 -*-
"""
统一运行时间对比实验（独立脚本，不修改任何已有脚本与数据）

实验目的：
    旧实验（K-means / Median Cut / 组合算法）的计时范围不一致，不能直接比较速度。
    本脚本用统一口径重新测量 A/B/C/D 四组算法，每图预热 5 次 + 正式 10 次，
    输出平均/中位数/标准差/最小/最大，主要比较以中位数为准。

四组算法与统一计时范围：
    A = K-means：计时包含 ①模型训练 ②像素聚类 ③按标签+中心生成量化图。
        （即 fit_predict + centers[labels] + clip/astype + reshape）
    B = Median Cut：计时包含 ①调色板生成 ②像素映射到调色板 ③生成量化图。
        （即完整 median_cut，含 boxes 切分、palette 均值、labels 赋值、palette[labels]）
    C = K-means + Floyd-Steinberg：外层计时器覆盖完整流程（调色板生成 + 误差扩散），
        内部计时器分别记录调色板耗时与 FS 耗时；CSV 总耗时取外层直接测量值。
    D = Median Cut + Floyd-Steinberg：同上，外层计时 + 内部分项计时。

重要约定：
    - 四组均从同一张预处理（最长边缩放到 256，保持比例）后的图片开始。
    - 计时【不包含】图片读取、缩放、结果保存、可视化、CSV 写入。
    - C/D 的总耗时由外层计时器直接测量得到（分项之和与外层值存在微小计时开销差异）。
    - 每次测量均重新执行完整算法，不复用上一次结果。
    - 每张图 A/B/C/D 的执行顺序按轮换排列，避免固定“先 A 后 D”引入顺序效应。
    - K-means 固定 random_state=42；FS 保持现有扫描方向与权重 7/16,3/16,5/16,1/16。
"""

import csv
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

# ================= 参数 =================
INPUT_DIR = Path("input_images")
OUTPUT_DIR = Path("results-统一计时")
if not OUTPUT_DIR.exists():
    OUTPUT_DIR.mkdir(parents=True)

IMAGE_SIZE = (256, 256)
K = 16
RANDOM_SEED = 42
WARMUP = 5
REPEAT = 10
IMAGE_FILES = [
    "input1.jpg",
    "input2.JPG",
    "input3.jpg",
    "ZV_05657(1).jpg",
]


# ================= 1. 图片读取（计时外）=================
def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image.thumbnail(IMAGE_SIZE)
    return np.array(image)  # H×W×3 uint8


# ================= 2. A 组：K-means 完整量化 =================
def kmeans_quantize(pixels, h, w):
    model = KMeans(
        n_clusters=K, init="k-means++", n_init=10, random_state=RANDOM_SEED
    )
    labels = model.fit_predict(pixels)
    centers = model.cluster_centers_
    new_pixels = np.clip(centers[labels], 0, 255).astype(np.uint8)
    return new_pixels.reshape(h, w, 3)


# ================= 3. C 组：K-means 仅生成调色板 =================
def kmeans_palette(pixels):
    model = KMeans(
        n_clusters=K, init="k-means++", n_init=10, random_state=RANDOM_SEED
    )
    model.fit(pixels)
    return model.cluster_centers_  # float, K×3


# ================= 4. Median Cut（B 完整 / D 仅调色板）=================
def _median_cut_boxes(pixels, k):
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
    return boxes


def median_cut_palette(pixels, k):
    """仅生成调色板（用于 D 组计时）。"""
    boxes = _median_cut_boxes(pixels, k)
    return np.array(
        [np.rint(pixels[b].mean(axis=0)) for b in boxes], dtype=np.uint8
    )


def median_cut_quantize(pixels, k, h, w):
    """调色板生成 + 像素映射 + 生成量化图（用于 B 组计时）。"""
    boxes = _median_cut_boxes(pixels, k)
    palette = np.array(
        [np.rint(pixels[b].mean(axis=0)) for b in boxes], dtype=np.uint8
    )
    labels = np.empty(len(pixels), dtype=np.int32)
    for i, b in enumerate(boxes):
        labels[b] = i
    return palette[labels].reshape(h, w, 3)


# ================= 5. Floyd-Steinberg（现有实现）=================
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


# ================= 5.5 C/D 组合计时（外层计时 + 分项计时）=================
def run_c(pixels, original):
    """C 组：外层计时器覆盖完整流程，内部计时器分别记录调色板与 FS 耗时。
    返回 (total_time, palette_time, fs_time)。"""
    t_outer = time.perf_counter()
    t0 = time.perf_counter()
    pal = kmeans_palette(pixels)
    t_pal = time.perf_counter() - t0
    t0 = time.perf_counter()
    floyd_steinberg(original, pal)
    t_fs = time.perf_counter() - t0
    return time.perf_counter() - t_outer, t_pal, t_fs


def run_d(pixels, original):
    """D 组：外层计时器覆盖完整流程，内部计时器分别记录调色板与 FS 耗时。
    返回 (total_time, palette_time, fs_time)。"""
    t_outer = time.perf_counter()
    t0 = time.perf_counter()
    pal = median_cut_palette(pixels, K).astype(np.float64)
    t_pal = time.perf_counter() - t0
    t0 = time.perf_counter()
    floyd_steinberg(original, pal)
    t_fs = time.perf_counter() - t0
    return time.perf_counter() - t_outer, t_pal, t_fs


# ================= 6. 统计 =================
def summarize(times):
    return {
        "mean": statistics.fmean(times),
        "median": statistics.median(times),
        "stdev": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min": min(times),
        "max": max(times),
    }


# ================= 7. 主流程 =================
def main():
    raw_rows = []      # 原始重复测量
    summary_rows = []  # 汇总统计
    algo_names = ["A K-means", "B Median Cut", "C K-means+FS", "D Median Cut+FS"]
    keys = ["A", "B", "C", "D"]
    median_by_img = {n: [] for n in algo_names}

    # 每张图使用不同的算法执行顺序（轮换），平衡 CPU 负载漂移带来的顺序效应
    order_rotations = [
        ["A", "B", "C", "D"],
        ["B", "C", "D", "A"],
        ["C", "D", "A", "B"],
        ["D", "A", "B", "C"],
    ]

    for img_idx, filename in enumerate(IMAGE_FILES):
        image_path = INPUT_DIR / filename
        if not image_path.exists():
            print(f"[跳过] 找不到图片：{image_path}")
            continue

        original = load_image(image_path)   # 读取+缩放在计时外
        h, w = original.shape[:2]
        pixels = original.reshape(-1, 3)
        order = order_rotations[img_idx % len(order_rotations)]
        print(f"\n===== {filename} ({w}×{h})，执行顺序 {order} =====")

        # 四种算法的“单次运行”函数，统一返回 (total, palette_time, fs_time)
        # A/B 无分项，palette_time/fs_time 返回 None
        def run_a():
            t0 = time.perf_counter()
            kmeans_quantize(pixels, h, w)
            return time.perf_counter() - t0, None, None

        def run_b():
            t0 = time.perf_counter()
            median_cut_quantize(pixels, K, h, w)
            return time.perf_counter() - t0, None, None

        def run_c_wrap():
            return run_c(pixels, original)

        def run_d_wrap():
            return run_d(pixels, original)

        runners = {"A": run_a, "B": run_b, "C": run_c_wrap, "D": run_d_wrap}

        times = {k: [] for k in keys}
        pal_times = {k: [] for k in keys}
        fs_times = {k: [] for k in keys}

        for key in order:
            fn = runners[key]
            # 预热（不计入）
            for _ in range(WARMUP):
                fn()
            # 正式测量（每次重新执行完整算法）
            for _ in range(REPEAT):
                total, pal, fs = fn()
                times[key].append(total)
                if pal is not None:
                    pal_times[key].append(pal)
                    fs_times[key].append(fs)

        # 记录原始测量（固定 A B C D 顺序输出）
        for key, name in zip(keys, algo_names):
            for i, t in enumerate(times[key], 1):
                if key in ("C", "D"):
                    raw_rows.append([filename, name, i, t,
                                     pal_times[key][i - 1], fs_times[key][i - 1]])
                else:
                    raw_rows.append([filename, name, i, t, "", ""])

        # 汇总统计（固定 A B C D 顺序输出）
        for key, name in zip(keys, algo_names):
            s = summarize(times[key])
            pal_med = summarize(pal_times[key])["median"] if pal_times[key] else ""
            fs_med = summarize(fs_times[key])["median"] if fs_times[key] else ""
            summary_rows.append([filename, name,
                                 s["mean"], s["median"], s["stdev"],
                                 s["min"], s["max"], pal_med, fs_med])
            median_by_img[name].append(s["median"])

            if key in ("C", "D"):
                print(f"  {name}  中位数={s['median']:.4f}s "
                      f"(外层总计时；调色板={pal_med:.4f} + FS={fs_med:.4f})")
            else:
                print(f"  {name}  中位数={s['median']:.4f}s")

    # ---------- 总体汇总：四图平均中位数 ----------
    overall_rows = []
    for name in algo_names:
        meds = median_by_img[name]
        overall_rows.append([name] + meds
                            + [statistics.fmean(meds)])

    # ---------- 正确性检查：C 组外层总计时 vs 分项之和 ----------
    orig0 = load_image(INPUT_DIR / IMAGE_FILES[0])
    p0 = orig0.reshape(-1, 3)
    t_total, t_p, t_f = run_c(p0, orig0)
    diff = abs((t_p + t_f) - t_total)
    print(f"\n[正确性检查] C组 外层总计时={t_total:.6f}s，"
          f"分项之和={t_p + t_f:.6f}s，计时开销差异={diff:.6f}s（应远小于算法耗时）")

    # ---------- 写 CSV ----------
    raw_csv = OUTPUT_DIR / "原始重复测量.csv"
    with open(raw_csv, "w", newline="", encoding="utf-8-sig") as f:
        wtr = csv.writer(f)
        wtr.writerow(["图片名", "算法", "运行次数", "总耗时(s)",
                      "调色板耗时(s)", "误差扩散耗时(s)"])
        wtr.writerows(raw_rows)

    sum_csv = OUTPUT_DIR / "汇总统计.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8-sig") as f:
        wtr = csv.writer(f)
        wtr.writerow(["图片名", "算法", "平均耗时(s)", "中位数耗时(s)",
                      "标准差(s)", "最小耗时(s)", "最大耗时(s)",
                      "调色板中位数(s)", "误差扩散中位数(s)"])
        wtr.writerows(summary_rows)

    overall_csv = OUTPUT_DIR / "总体汇总.csv"
    with open(overall_csv, "w", newline="", encoding="utf-8-sig") as f:
        wtr = csv.writer(f)
        header = ["算法", "input1中位数(s)", "input2中位数(s)",
                  "input3中位数(s)", "ZV_05657中位数(s)", "总体平均中位数(s)"]
        wtr.writerow(header)
        wtr.writerows(overall_rows)

    # ---------- 可视化柱状图 ----------
    plot_overall(overall_rows, OUTPUT_DIR / "运行时间对比_总体.png")
    plot_by_image(median_by_img, OUTPUT_DIR / "运行时间对比_分图.png")

    print("\n===== 实验完成 =====")
    print(f"原始测量 CSV：{raw_csv}")
    print(f"汇总统计 CSV：{sum_csv}")
    print(f"总体汇总 CSV：{overall_csv}")
    print(f"可视化目录：{OUTPUT_DIR}")


def plot_overall(overall_rows, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r[0] for r in overall_rows]
    overall_med = [r[-1] for r in overall_rows]

    # C/D 的构成（用汇总 CSV 重新读，简化：这里用中位数的近似构成）
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, overall_med, color=["#4C72B0", "#DD8452",
                                              "#55A868", "#C44E52"])
    ax.set_ylabel("Time (s)")
    ax.set_title("Median Runtime by Algorithm (overall mean of per-image medians)")
    for b, v in zip(bars, overall_med):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}s",
                ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_by_image(median_by_img, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    imgs = ["input1", "input2", "input3", "ZV_05657"]
    algos = ["A K-means", "B Median Cut", "C K-means+FS", "D Median Cut+FS"]
    data = np.array([median_by_img[a] for a in algos])  # 4算法 × 4图

    x = np.arange(len(algos))
    width = 0.18
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for j in range(len(imgs)):
        offset = (j - (len(imgs) - 1) / 2) * width
        bars = ax.bar(x + offset, data[:, j], width, label=imgs[j],
                      color=colors[j])
    ax.set_xticks(x)
    ax.set_xticklabels(algos, fontsize=8)
    ax.set_ylabel("Median Time (s)")
    ax.set_title("Median Runtime by Algorithm and Image")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
