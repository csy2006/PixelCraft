# -*- coding: utf-8 -*-
"""
Lab 感知色差工具与颜色量化算法模块

原文件位置：算法/pattern_generator.py 第 2 节
包含函数（逐字保留，未改算法逻辑）：
    nearest_palette_indices
    remap_to_palette
    kmeans_quantize_lab
    median_cut_lab
    floyd_steinberg_lab
    merge_similar_colors
    clean_isolated_cells
"""

import numpy as np
from skimage.color import rgb2lab, lab2rgb


def nearest_palette_indices(image_rgb, palette_rgb):
    """在 Lab 空间把每个像素映射到最近调色板颜色，返回索引数组。"""
    im = np.asarray(image_rgb, dtype=np.uint8)
    pal = np.asarray(palette_rgb, dtype=np.uint8)
    im_lab = rgb2lab(im.reshape(-1, 3))
    pal_lab = rgb2lab(pal)
    dist = np.sum(
        (im_lab[:, None, :] - pal_lab[None, :, :]) ** 2,
        axis=2,
    )
    return np.argmin(dist, axis=1)


def remap_to_palette(image_rgb, palette_rgb):
    """把图像按 Lab 最近色重新映射到调色板，返回 RGB 图。"""
    im = np.asarray(image_rgb, dtype=np.uint8)
    pal = np.asarray(palette_rgb, dtype=np.uint8)
    idx = nearest_palette_indices(im, pal)
    return pal[idx].reshape(im.shape)


def kmeans_quantize_lab(pixels_rgb, k, random_state=42):
    """在 Lab 空间做 K-means 聚类，返回 (量化RGB像素[N×3], RGB调色板[k×3])。"""
    from sklearn.cluster import KMeans
    lab = rgb2lab(np.asarray(pixels_rgb, dtype=np.uint8))
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=random_state,
    )
    labels = model.fit_predict(lab)
    centers_lab = model.cluster_centers_
    quant_rgb = (
        lab2rgb(centers_lab[labels]) * 255
    ).clip(0, 255).astype(np.uint8)
    palette_rgb = (
        lab2rgb(centers_lab) * 255
    ).clip(0, 255).astype(np.uint8)
    return quant_rgb, palette_rgb


def median_cut_lab(pixels_rgb, k):
    """在 Lab 空间做 Median Cut，返回 (量化RGB像素[N×3], RGB调色板[k×3])。"""
    lab = rgb2lab(np.asarray(pixels_rgb, dtype=np.uint8))
    boxes = [np.arange(len(lab))]
    while len(boxes) < k:
        best_index, best_range = -1, -1
        for i, indices in enumerate(boxes):
            if len(indices) < 2:
                continue
            r = float(
                (lab[indices].max(axis=0) - lab[indices].min(axis=0)).max()
            )
            if r > best_range:
                best_range, best_index = r, i
        if best_index == -1:
            break
        indices = boxes.pop(best_index)
        bp = lab[indices]
        channel = int(np.argmax(bp.max(axis=0) - bp.min(axis=0)))
        order = np.argsort(bp[:, channel])
        si = indices[order]
        middle = len(si) // 2
        boxes.append(si[:middle])
        boxes.append(si[middle:])
    palette_lab = np.array([lab[b].mean(axis=0) for b in boxes])
    labels = np.empty(len(lab), dtype=np.int32)
    for i, b in enumerate(boxes):
        labels[b] = i
    quant_rgb = (
        lab2rgb(palette_lab[labels]) * 255
    ).clip(0, 255).astype(np.uint8)
    palette_rgb = (
        lab2rgb(palette_lab) * 255
    ).clip(0, 255).astype(np.uint8)
    return quant_rgb, palette_rgb


def floyd_steinberg_lab(image_rgb, palette_rgb):
    """在 Lab 空间做 Floyd-Steinberg 误差扩散，返回 RGB 图。"""
    im = np.asarray(image_rgb, dtype=np.uint8)
    pal = np.asarray(palette_rgb, dtype=np.uint8)
    image = rgb2lab(im)
    palette_lab = rgb2lab(pal)
    h, w = image.shape[:2]
    for y in range(h):
        for x in range(w):
            old = image[y, x].copy()
            new = palette_lab[
                np.argmin(np.sum((palette_lab - old) ** 2, axis=1))
            ]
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
    image[:, :, 0] = np.clip(image[:, :, 0], 0, 100)
    image[:, :, 1] = np.clip(image[:, :, 1], -128, 127)
    image[:, :, 2] = np.clip(image[:, :, 2], -128, 127)
    return (lab2rgb(image) * 255).clip(0, 255).astype(np.uint8)


def merge_similar_colors(palette_rgb, delta_e=5.0):
    """按 Lab 空间 ΔE 阈值贪心合并相近色，返回精简后的 RGB 调色板。"""
    pal = np.asarray(palette_rgb, dtype=np.uint8)
    if len(pal) <= 1:
        return pal
    lab = rgb2lab(pal)
    groups = [[i] for i in range(len(pal))]
    while True:
        n = len(groups)
        if n <= 1:
            break
        centers = np.array(
            [np.mean([lab[g] for g in grp], axis=0) for grp in groups]
        )
        best_d, best_i, best_j = float("inf"), -1, -1
        for i in range(n):
            for j in range(i + 1, n):
                d = float(np.linalg.norm(centers[i] - centers[j]))
                if d < best_d:
                    best_d, best_i, best_j = d, i, j
        if best_d >= delta_e:
            break
        groups[best_i].extend(groups[best_j])
        groups.pop(best_j)
    new_lab = np.array(
        [np.mean([lab[g] for g in grp], axis=0) for grp in groups]
    )
    return (lab2rgb(new_lab) * 255).clip(0, 255).astype(np.uint8)


def clean_isolated_cells(bead_grid, min_area=3):
    """把面积 ≤ min_area 的连通区域（四邻域、同色）合并到相邻最大的同色区域。

    注意：不能使用 scipy.ndimage.label——它把 0 当背景、且不区分不同的非零值，
    会把不同颜色误合并成一个区域。这里改用并查集按“相同颜色 + 四邻域”标注，
    与项目评价脚本（6. 拼豆图案可制作性评价_v2.py 的 analyze_grid）口径一致。
    只把面积 ≤ min_area 的区域并入“面积 > min_area”的相邻区域（颜色取面积最大者）。
    """
    grid = np.asarray(bead_grid, dtype=np.int32)
    h, w = grid.shape
    n = h * w

    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 只合并右邻与下邻（等价四邻域）
    for i in range(h):
        for j in range(w):
            idx = i * w + j
            if j + 1 < w and grid[i, j + 1] == grid[i, j]:
                union(idx, idx + 1)
            if i + 1 < h and grid[i + 1, j] == grid[i, j]:
                union(idx, idx + w)

    root = np.array([find(i) for i in range(n)])
    area = np.bincount(root, minlength=n)
    small = area[root] <= min_area

    # 为每个小区域记录其相邻“大区域”中面积最大的颜色
    best = {}  # root -> (面积, 颜色)
    for idx in range(n):
        if not small[idx]:
            continue
        r = root[idx]
        i, j = divmod(idx, w)
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < h and 0 <= nj < w:
                nr = root[ni * w + nj]
                if nr == r:
                    continue
                a = int(area[nr])
                if a <= min_area:      # 只并入“大”区域
                    continue
                if a > best.get(r, (-1, -1))[0]:
                    best[r] = (a, int(grid[ni, nj]))

    if not best:
        return grid

    new_grid = grid.copy()
    for idx in range(n):
        r = root[idx]
        if r in best:
            new_grid[idx // w, idx % w] = best[r][1]
    return new_grid
