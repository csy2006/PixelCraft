import asyncio
import csv
import os
import re
import requests

from pathlib import Path
from urllib.parse import urlparse
from playwright.async_api import async_playwright

# =========================
# 配置
# =========================

URL = "https://www.popmart.com/us/collection/hacipupu"

BASE_DIR = Path(__file__).resolve().parent.parent
SAVE_DIR = BASE_DIR / "input_images" / "popmart_plush_dolls8"

TARGET_COUNT = 35

SAVE_DIR.mkdir(parents=True, exist_ok=True)


def safe_filename(name):
    """清理文件名中的非法字符"""
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    return name[:100]


async def collect_products(page):
    """滚动页面，收集商品卡片及其图片"""

    products = {}

    while len(products) < TARGET_COUNT:

        # 等待页面加载
        await page.wait_for_timeout(1500)

        # 提取商品链接、名称和图片
        items = await page.locator('a[href*="/products/"]').evaluate_all(
            """
            anchors => anchors.map(a => {
                const img = a.querySelector('img');

                if (!img) return null;

                return {
                    name: (a.innerText || img.alt || '').trim(),
                    url: a.href,
                    image: img.currentSrc || img.src || 
                           img.getAttribute('data-src') || ''
                };
            })
            """
        )

        for item in items:
            if not item:
                continue

            product_url = item["url"]
            image_url = item["image"]

            if not image_url or not image_url.startswith("http"):
                continue

            if product_url not in products:
                products[product_url] = {
                    "name": item["name"] or f"product_{len(products) + 1}",
                    "url": product_url,
                    "image": image_url
                }

            if len(products) >= TARGET_COUNT:
                break

        print(f"已发现 {len(products)} / {TARGET_COUNT} 个商品")

        if len(products) >= TARGET_COUNT:
            break

        # 向下滚动，触发懒加载
        await page.evaluate(
            "window.scrollBy(0, window.innerHeight * 0.8)"
        )

        await page.wait_for_timeout(1200)

        # 滚动到底部后检查是否还有新内容
        at_bottom = await page.evaluate(
            """
            window.innerHeight + window.scrollY
            >= document.body.scrollHeight - 50
            """
        )

        if at_bottom:
            await page.wait_for_timeout(2500)

            # 如果已经到底且数量不再增加，停止
            if len(products) == len(items) and len(products) < TARGET_COUNT:
                break

    return list(products.values())[:TARGET_COUNT]


def download_image(session, product, index):
    """下载单张商品图片"""

    image_url = product["image"]
    name = safe_filename(product["name"])

    try:
        response = session.get(
            image_url,
            timeout=30
        )
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")

        if "image" not in content_type:
            print(f"跳过非图片资源：{name}")
            return None

        # 根据响应类型确定扩展名
        if "png" in content_type:
            ext = ".png"
        elif "webp" in content_type:
            ext = ".webp"
        else:
            ext = ".jpg"

        filename = f"{index:03d}_{name}{ext}"
        filepath = SAVE_DIR / filename

        with open(filepath, "wb") as f:
            f.write(response.content)

        print(f"下载成功：{filename}")

        return {
            "序号": index,
            "商品名称": product["name"],
            "商品链接": product["url"],
            "图片链接": image_url,
            "本地文件": filename
        }

    except Exception as e:
        print(f"下载失败：{name}，原因：{e}")
        return None


async def main():
    async with async_playwright() as p:

        browser = await p.chromium.launch(
            headless=False
        )

        page = await browser.new_page(
            viewport={"width": 1440, "height": 1000}
        )

        print("正在打开 POP MART 商品页面...")

        await page.goto(
            URL,
            wait_until="domcontentloaded",
            timeout=60000
        )

        await page.wait_for_timeout(5000)

        print("开始收集商品...")

        products = await collect_products(page)

        print(f"\n共收集到 {len(products)} 个商品")

        await browser.close()

    # 下载图片
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0",
        "Referer": URL
    })

    records = []

    for index, product in enumerate(products, start=1):
        result = download_image(session, product, index)

        if result:
            records.append(result)

    # 保存商品信息
    csv_path = SAVE_DIR / "商品图片信息.csv"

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
    print("==========================")


if __name__ == "__main__":
    asyncio.run(main())
