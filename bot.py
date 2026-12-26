import os
import urllib.parse
import feedparser
import requests
from google import genai

# Ortam değişkenlerinden anahtarları al
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

# Takip edilecek hisseler ve arama terimleri
STOCKS = {
    "KRDMD": "KRDMD OR Kardemir hisse OR KAP",
    "KCAER": "KCAER OR Kocaer Çelik hisse OR KAP",
}

def fetch_news(query, max_items=6):
    """Google News RSS üzerinden son Türkçe haberleri çeker."""
    encoded_query = urllib.parse.quote(f"{query} when:1d")
    rss_url = f"https://news.google.com/rss/search?q={encoded_query}&hl=tr&gl=TR&ceid=TR:tr"
    feed = feedparser.parse(rss_url)
    
    articles = []
    for entry in feed.entries[:max_items]:
        title = entry.get("title", "")
        link = entry.get("link", "")
        published = entry.get("published", "")
        articles.append(f"- {title} ({published})\n  Link: {link}")
    return articles

def summarize_with_gemini(news_data):
    """Çekilen haberleri Gemini ile BIST yatırımcısı gözüyle özetler."""
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    prompt = f"""
Sen bir Borsa İstanbul (BIST) haber analistisin. Aşağıda son 24 saatte çıkan KRDMD ve KCAER haberleri var.
Lütfen bu haberleri Telegram'da kolay okunacak şekilde, gürültüyü eleyerek özetle:
1. Her hisse için ayrı başlık kullan (<b>KRDMD - Kardemir</b> ve <b>KCAER - Kocaer Çelik</b>).
2. Eğer o hisse için kayda değer bir haber yoksa "Son 24 saatte öne çıkan yeni bir haber bulunamadı." yaz.
3. Önemli gelişmeleri (KAP, sipariş, ihracat, finansal sonuç, sektörel etki) en fazla 3 kısa madde halinde özetle.
4. Sadece verilen haberlere sadık kal, yatırım tavsiyesi verme.
5. Çıktıda sadece Telegram HTML etiketleri (<b>, <i>, <a href="...">) kullan, Markdown (** veya #) kullanma.

Haberler:
{news_data}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

def send_telegram_message(text):
    """Özetlenen bülteni Telegram'a gönderir."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    res = requests.post(url, json=payload, timeout=30)
    res.raise_for_status()

def main():
    raw_sections = []
    has_any_news = False

    for ticker, query in STOCKS.items():
        items = fetch_news(query)
        if items:
            has_any_news = True
            raw_sections.append(f"### {ticker}\n" + "\n".join(items))
        else:
            raw_sections.append(f"### {ticker}\nYeni haber yok.")

    if not has_any_news:
        send_telegram_message("<b>📊 Günlük BIST Özeti</b>\n\nSon 24 saatte KRDMD ve KCAER için yeni haber düşmedi.")
        return

    summary = summarize_with_gemini("\n\n".join(raw_sections))
    final_message = f"<b>📊 KRDMD & KCAER Haber Bülteni</b>\n\n{summary}"
    send_telegram_message(final_message)

if __name__ == "__main__":
    main()
