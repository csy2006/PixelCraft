"""
三丽鸥家族角色图片采集脚本（独立新文件，不改动原 popmart_crawler.py）

原脚本面向 Shopify 类电商站（泡泡玛特 /products/ 链接 + 滚动懒加载）。
三丽鸥 sanrio.com.cn/family.html 是静态角色介绍页：
  - 角色卡片选择器是 .cpBox（不是 a[href*="/products/"]）
  - 链接是 family_detailsN.html（不是 /products/xxx）
  - 图片是静态相对路径 images/family/N/l1.png（不是懒加载）
因此重写了收集逻辑；下载与 CSV 写法沿用原脚本结构。
"""

import asyncio
import csv
import re
import requests

from pathlib import Path
from playwright.async_api import async_playwright

# =========================
# 配置
# =========================

URL = "https://sanrio.com.cn/family.html"

BASE_DIR = Path(__file__).resolve().parent.parent
SAVE_DIR = BASE_DIR / "input_images" / "sanrio"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COUNT = 24          # family.html 页面实际只有 24 个角色卡片
CSV_NAME = "三丽鸥角色图片信息.csv"


def safe_filename(name):
    """清理文件名中的非法字符"""
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    return name[:100]


async def collect_roles(page):
    """从静态角色介绍页一次性提取角色卡片（无需滚动懒加载）"""
    await page.wait_for_selector(".cpBox", timeout=20000)

    items = await page.locator(".cpBox").evaluate_all(
        """
        boxes => boxes.map(b => {
            const img = b.querySelector('img');
            const a = b.querySelector('a');
            if (!img || !a) return null;

            const src = img.getAttribute('src') || '';
            const href = a.getAttribute('href') || '';
            if (!src || !href) return null;

            // img 无 alt，从 images/family/N/l1.png 中提取编号作为名称
            const m = src.match(/family\\/([0-9]+)\\//);

            return {
                name: (img.getAttribute('alt') || '').trim()
                      || (m ? 'sanrio_' + m[1].padStart(2, '0') : 'unknown'),
                url: new URL(href, location.href).href,
                image: new URL(src, location.href).href
            };
        }).filter(Boolean)
        """
    )

    return items[:TARGET_COUNT]


def download_image(session, role, index):
    """下载单张角色图片"""
    image_url = role["image"]
    name = role["name"]

    try:
        response = session.get(image_url, timeout=30)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")

        if "image" not in content_type:
            print(f"跳过非图片资源：{name}")
            return None

        if "png" in content_type:
            ext = ".png"
        elif "webp" in content_type:
            ext = ".webp"
        else:
            ext = ".jpg"

        filename = f"{index:03d}_{safe_filename(name)}{ext}"
        filepath = SAVE_DIR / filename

        with open(filepath, "wb") as f:
            f.write(response.content)

        print(f"下载成功：{filename}")

        return {
            "序号": index,
            "角色名称": name,
            "角色链接": role["url"],
            "图片链接": image_url,
            "本地文件": filename
        }

    except Exception as e:
        print(f"下载失败：{name}，原因：{e}")
        return None


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)

        page = await browser.new_page(
            viewport={"width": 1440, "height": 1000}
        )

        print("正在打开三丽鸥家族页面...")

        await page.goto(
            URL,
            wait_until="domcontentloaded",
            timeout=60000
        )

        roles = await collect_roles(page)

        print(f"\n共收集到 {len(roles)} 个角色卡片")

        await browser.close()

    # 下载图片
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0",
        "Referer": URL
    })

    records = []

    for index, role in enumerate(roles, start=1):
        result = download_image(session, role, index)

        if result:
            records.append(result)

    # 保存角色信息表（使用独立文件名，不覆盖原脚本产物）
    csv_path = SAVE_DIR / CSV_NAME

    with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8-sig"
    ) as f:

        if records:
            writer = csv.DictWriter(
                f,
                fieldnames=records[0].keys()
            )
            writer.writeheader()
            writer.writerows(records)

    print("\n==========================")
    print(f"任务完成！成功下载 {len(records)} 张图片")
    print(f"保存目录：{SAVE_DIR}")
    print(f"信息表：{csv_path}")
    print("==========================")


if __name__ == "__main__":
    asyncio.run(main())
