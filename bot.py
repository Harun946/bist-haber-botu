import os
import urllib.parse
import feedparser
import requests
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from google import genai

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

STOCKS = {
    "KRDMD": {
        "name": "Kardemir",
        "yf_symbol": "KRDMD.IS",
        "news_query": "KRDMD OR Kardemir hisse OR demir çelik",
        "kap_query": "site:kap.org.tr KRDMD OR Kardemir",
    },
    "KCAER": {
        "name": "Kocaer Çelik",
        "yf_symbol": "KCAER.IS",
        "news_query": "KCAER OR \"Kocaer Çelik\" hisse OR sipariş OR geri alım",
        "kap_query": "site:kap.org.tr KCAER OR \"Kocaer Çelik\"",
    },
}

def fetch_rss(query, max_items=5, when="1d"):
    """Google News RSS üzerinden haber veya KAP araması yapar."""
    encoded_query = urllib.parse.quote(f"{query} when:{when}")
    rss_url = f"https://news.google.com/rss/search?q={encoded_query}&hl=tr&gl=TR&ceid=TR:tr"
    feed = feedparser.parse(rss_url)
    articles = []
    for entry in feed.entries[:max_items]:
        title = entry.get("title", "")
        link = entry.get("link", "")
        published = entry.get("published", "")
        articles.append(f"- {title} ({published})\n  Link: {link}")
    return articles

def generate_monthly_chart(output_path="bist_1m_chart.png"):
    """KRDMD ve KCAER için son 1 aylık fiyat grafiğini oluşturur."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=False)
    fig.patch.set_facecolor("#0f172a")

    summary_lines = []

    for ax, (ticker, info) in zip(axes, STOCKS.items()):
        df = yf.download(info["yf_symbol"], period="1mo", interval="1d", progress=False)
        ax.set_facecolor("#1e293b")

        if df.empty:
            ax.text(0.5, 0.5, f"{ticker} verisi alinamadi", ha="center", va="center", color="white")
            continue

        # yfinance yeni sürümlerde MultiIndex sütun döndürebilir
        close_prices = df["Close"].squeeze()
        last_price = float(close_prices.iloc[-1])
        first_price = float(close_prices.iloc[0])
        monthly_pct = ((last_price - first_price) / first_price) * 100

        summary_lines.append(f"{ticker}: Son={last_price:.2f} TL | 1 Aylık={monthly_pct:+.2f}%")

        color = "#22c55e" if monthly_pct >= 0 else "#ef4444"
        ax.plot(close_prices.index, close_prices.values, color=color, linewidth=2.2, label=f"{ticker} Kapanış")
        ax.fill_between(close_prices.index, close_prices.values, float(close_prices.min()) * 0.98, color=color, alpha=0.12)

        ax.set_title(
            f"{ticker} ({info['name']})  —  Son: {last_price:.2f} TL  ({monthly_pct:+.2f}% / 1 Ay)",
            fontsize=11,
            fontweight="bold",
            color="white",
            pad=8,
        )
        ax.grid(True, linestyle="--", alpha=0.2, color="#94a3b8")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=2.0)
    plt.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path, "\n".join(summary_lines)

def summarize_with_gemini(news_data, price_summary):
    """Haber, KAP ve fiyat özetini yorumlayarak Telegram HTML formatında döner."""
    client = genai.Client(api_key=GEMINI_API_KEY)

    prompt = f"""
Sen veri odaklı bir Borsa İstanbul (BIST) haber ve KAP analistisin.
Aşağıda son 24 saatte çıkan KAP bildirimleri, haberler ve son 1 aylık fiyat verileri yer alıyor.

KURALLAR:
1. SADECE aşağıda verilen haberlere, KAP metinlerine ve fiyat verilerine sadık kal. Kesinlikle uydurma bilgi, hedef fiyat veya yatırım tavsiyesi (al/sat/tut) verme.
2. Her hisse için şu yapıyı kullan:
   <b>HİSSE - Şirket Adı</b>
   • (Varsa) KAP ve önemli haberleri en fazla 2-3 kısa maddede özetle. Yoksa "Son 24 saatte öne çıkan yeni bir KAP/haber bulunamadı." yaz.
   • <i>Fiyat Etkisi Yorumu:</i> Verilen habere dayanarak <b>Olumlu</b>, <b>Olumsuz</b> veya <b>Nötr</b> olarak etiketle ve 1-2 cümleyle sadece verilen gerekçeyi açıkla. Haber yoksa <b>Nötr</b> yaz.
3. Çıktıda sadece Telegram HTML etiketleri (<b>, <i>, <a href="...">) kullan. Markdown (** veya #) kullanma.

Son 1 Aylık Fiyat Özeti:
{price_summary}

Haber ve KAP Verileri:
{news_data}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

def send_telegram_photo(photo_path, caption):
    """Grafiği Telegram'a gönderir."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    with open(photo_path, "rb") as photo:
        files = {"photo": photo}
        data = {
            "chat_id": TELEGRAM_CHAT_ID,
            "caption": caption,
            "parse_mode": "HTML",
        }
        res = requests.post(url, data=data, files=files, timeout=30)
        res.raise_for_status()

def send_telegram_message(text):
    """Metin özetini Telegram'a gönderir."""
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
    for ticker, info in STOCKS.items():
        kap_items = fetch_rss(info["kap_query"], max_items=4, when="1d")
        news_items = fetch_rss(info["news_query"], max_items=5, when="1d")

        section = [f"### {ticker} - {info['name']}"]
        section.append("KAP Bildirimleri:\n" + ("\n".join(kap_items) if kap_items else "Yeni KAP yok."))
        section.append("Haberler:\n" + ("\n".join(news_items) if news_items else "Yeni haber yok."))
        raw_sections.append("\n".join(section))

    # 1. Son 1 aylık grafiği oluştur ve Telegram'a gönder
    chart_path, price_summary = generate_monthly_chart()
    send_telegram_photo(chart_path, "<b>📈 KRDMD & KCAER — Son 1 Aylık Fiyat Grafiği</b>")

    # 2. Gemini ile özet + etki yorumu üret ve Telegram'a gönder
    summary = summarize_with_gemini("\n\n".join(raw_sections), price_summary)
    final_message = f"<b>📊 Günlük KAP, Haber ve Etki Bülteni</b>\n\n{summary}"
    send_telegram_message(final_message)

if __name__ == "__main__":
    main()
