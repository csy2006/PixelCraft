# PixelCraft

拼豆（Perler beads）像素图案生成项目：把图片转换为适合制作的拼豆图纸，包含算法实现、实验数据与浏览器演示页。

## 目录

| 目录 | 内容 |
| :--- | :--- |
| `算法/` | 颜色量化、误差扩散、网格映射与可制作性评价的 Python 实现；`pattern_generator_modular/` 为模块化版本，`爬虫/` 为样本采集脚本 |
| `PixelCraft-demo/` | 浏览器演示页，内置样本，直接打开 `index.html` 即可运行，无需服务器和 Python |
| `input_images/` | 原始输入图片 |
| `output_patterns/` | 生成的拼豆图纸 |
| `测试结果/` | CSV 指标与对比图 |
| `运行数据/` | 运行记录 |

## 在线演示

在仓库 `Settings → Pages → Build and deployment` 中把 Source 设为 `Deploy from a branch`，选择 `main` 分支的 `/(root)` 目录并保存后，访问 https://csy2006.github.io/PixelCraft/ 即可查看演示页（页面会自动跳转到 `PixelCraft-demo/index.html`）。仓库中的 `gh-pages` 分支保留了同一份演示文件，也可作为发布源。

## 本地运行

浏览器演示：

```text
直接打开 PixelCraft-demo/index.html
```

Python 算法（需自行安装依赖，仓库不含虚拟环境 `.venv`）：

```bash
pip install numpy Pillow scikit-learn scikit-image opencv-python pandas
python 算法/pattern_generator_modular/main.py
```

详细算法口径与 Python / 浏览器实现的差异见 `算法/算法文档.md` 和 `PixelCraft-demo/README.md`。
