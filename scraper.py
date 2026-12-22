"""
Web Price Scraper for E-Commerce Product URLs.

Uses BeautifulSoup and requests with browser emulation to extract:
- Product Title
- Product Price (via OpenGraph, Schema.org microdata, or DOM heuristics)
- Fallback handling for JavaScript-heavy or bot-protected sites.
"""

import re
from typing import Dict, Any, Optional
import requests
from bs4 import BeautifulSoup

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def clean_price_string(price_str: str) -> Optional[float]:
    """
    Cleans and parses a price string (e.g., '$1,499.00', '₹ 89,990', 'EUR 450.50') into a float.
    """
    if not price_str:
        return None

    # Remove currency symbols and whitespace
    clean = re.sub(r"[^\d.,]", "", price_str).strip()

    # Handle European format (e.g. 1.299,00) vs US format (1,299.00)
    if "," in clean and "." in clean:
        if clean.rfind(",") > clean.rfind("."):
            clean = clean.replace(".", "").replace(",", ".")
        else:
            clean = clean.replace(",", "")
    elif "," in clean:
        # If comma is followed by exactly 2 digits at the end, it's likely a decimal separator
        if re.search(r",\d{2}$", clean):
            clean = clean.replace(",", ".")
        else:
            clean = clean.replace(",", "")

    # Extract first valid numeric floating point sequence
    match = re.search(r"\d+(\.\d+)?", clean)
    if match:
        try:
            return round(float(match.group(0)), 2)
        except ValueError:
            return None
    return None


def extract_product_info_from_html(html_content: str) -> Dict[str, Any]:
    """
    Extracts product title and price from an HTML string using semantic heuristics.
    """
    soup = BeautifulSoup(html_content, "html.parser")

    # 1. Title Extraction
    title = None
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()
    else:
        h1 = soup.find("h1")
        if h1 and h1.text:
            title = h1.text.strip()

    # 2. Price Extraction Strategy
    price = None

    # Strategy A: OpenGraph / Twitter meta tags
    meta_price_tags = [
        soup.find("meta", property="og:price:amount"),
        soup.find("meta", property="product:price:amount"),
        soup.find("meta", attrs={"name": "twitter:data1"}),
        soup.find("meta", attrs={"property": "twitter:data1"}),
    ]
    for tag in meta_price_tags:
        if tag and tag.get("content"):
            parsed = clean_price_string(tag["content"])
            if parsed and parsed > 0:
                price = parsed
                break

    # Strategy B: Schema.org Microdata
    if price is None:
        microdata_tags = soup.find_all(attrs={"itemprop": "price"})
        for tag in microdata_tags:
            content = tag.get("content") or tag.text
            parsed = clean_price_string(content)
            if parsed and parsed > 0:
                price = parsed
                break

    # Strategy C: Common E-Commerce DOM Selectors
    if price is None:
        common_selectors = [
            ".a-price-whole",
            ".a-offscreen",
            ".product-price",
            ".price",
            "[data-price]",
            ".sale-price",
            ".current-price",
        ]
        for sel in common_selectors:
            el = soup.select_one(sel)
            if el:
                content = el.get("data-price") or el.text
                parsed = clean_price_string(content)
                if parsed and parsed > 0:
                    price = parsed
                    break

    # Strategy D: Regex scan for currency patterns in text
    if price is None:
        raw_text = soup.get_text()
        currency_pattern = re.findall(r"[\$₹€£]\s?([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?)", raw_text)
        if currency_pattern:
            for candidate in currency_pattern:
                parsed = clean_price_string(candidate)
                if parsed and parsed > 1.0:
                    price = parsed
                    break

    # Infer category from title
    inferred_cat = infer_product_category(title or "")

    return {
        "title": title or "Unknown Product",
        "price": price,
        "category": inferred_cat,
    }


def infer_product_category(title: str) -> str:
    """Infers product category from title keywords."""
    t = (title or "").lower()
    if any(k in t for k in ["headphone", "earbud", "laptop", "phone", "tv", "camera", "tablet", "oled", "gpu", "monitor", "audio", "speaker", "airpods"]):
        return "Electronics"
    if any(k in t for k in ["chair", "desk", "table", "sofa", "couch", "bed", "shelf", "cabinet", "drawer", "mat"]):
        return "Furniture"
    if any(k in t for k in ["treadmill", "dumbell", "dumbbell", "yoga", "gym", "cycling", "fitness", "workout", "protein"]):
        return "Fitness"
    if any(k in t for k in ["shirt", "shoe", "sneaker", "dress", "jacket", "jeans", "boot", "pants", "hoodie", "handbag", "perfume"]):
        return "Fashion"
    if any(k in t for k in ["refrigerator", "fridge", "microwave", "oven", "washer", "dryer", "blender", "vacuum", "purifier"]):
        return "Appliances"
    if any(k in t for k in ["car", "motorcycle", "scooter", "helmet", "tire", "auto"]):
        return "Vehicles"
    return "Hobbies"


def scrape_product_price(url: str, timeout_seconds: int = 8) -> Dict[str, Any]:
    """
    Fetches an e-commerce URL and extracts price and product name.
    Returns a structured dictionary with execution status and diagnostic feedback.
    """
    if not url or not url.startswith(("http://", "https://")):
        return {
            "success": False,
            "error": "Invalid URL provided. Please include http:// or https://",
            "title": None,
            "price": None,
        }

    try:
        response = requests.get(
            url,
            headers=DEFAULT_HEADERS,
            timeout=timeout_seconds,
            allow_redirects=True,
        )

        if response.status_code != 200:
            return {
                "success": False,
                "error": f"HTTP {response.status_code}: Access denied or page not reachable.",
                "title": None,
                "price": None,
            }

        extracted = extract_product_info_from_html(response.text)

        if extracted["price"] is None:
            return {
                "success": False,
                "title": extracted["title"],
                "price": None,
                "error": "Could not locate price in page source (site may require JavaScript rendering or CAPTCHA).",
            }

        return {
            "success": True,
            "title": extracted["title"],
            "price": extracted["price"],
            "error": None,
        }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Request timed out while connecting to the store.",
            "title": None,
            "price": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": f"Extraction error: {str(exc)}",
            "title": None,
            "price": None,
        }


if __name__ == "__main__":
    # Test with synthetic HTML containing OpenGraph and Microdata
    mock_html = """
    <html>
        <head>
            <title>Sony WH-1000XM5 Wireless Headphones</title>
            <meta property="og:title" content="Sony WH-1000XM5 Noise Cancelling Headphones" />
            <meta property="og:price:amount" content="399.99" />
        </head>
        <body>
            <h1>Sony WH-1000XM5 Noise Cancelling Headphones</h1>
            <div class="product-price">$399.99</div>
        </body>
    </html>
    """
    result = extract_product_info_from_html(mock_html)
    print("[+] Test extraction on mock HTML:", result)
