import os
import json
import urllib.parse
from datetime import datetime
import feedparser
import numpy as np
import requests
import yfinance as yf
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from google import genai

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

STOCKS = {
    "KRDMD": {
        "name": "Kardemir (D)",
        "sector": "Demir - Çelik",
        "yf_symbol": "KRDMD.IS",
        "buy_date": "2026-09-01",
        "buy_price": 44.56,
        "news_query": "KRDMD OR Kardemir hisse OR demir çelik",
        "kap_query": "site:kap.org.tr KRDMD OR Kardemir",
    },
    "KCAER": {
        "name": "Kocaer Çelik",
        "sector": "Demir - Çelik / Profil",
        "yf_symbol": "KCAER.IS",
        "buy_date": "2026-09-01",
        "buy_price": 15.30,
        "news_query": "KCAER OR \"Kocaer Çelik\" hisse OR sipariş OR geri alım",
        "kap_query": "site:kap.org.tr KCAER OR \"Kocaer Çelik\"",
    },
}

TR_MONTHS = {
    1: "Oca", 2: "Şub", 3: "Mar", 4: "Nis", 5: "May", 6: "Haz",
    7: "Tem", 8: "Ağu", 9: "Eyl", 10: "Eki", 11: "Kas", 12: "Ara",
}

def fmt_tr_date(dt):
    return f"{dt.day:02d} {TR_MONTHS[dt.month]} {dt.year}"

def fmt_tr_short(dt):
    return f"{dt.day:02d} {TR_MONTHS[dt.month]}"

def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def fetch_rss(query, max_items=6, when="1d"):
    encoded_query = urllib.parse.quote(f"{query} when:{when}")
    rss_url = f"https://news.google.com/rss/search?q={encoded_query}&hl=tr&gl=TR&ceid=TR:tr"
    feed = feedparser.parse(rss_url)
    articles = []
    structured = []
    for entry in feed.entries[:max_items]:
        title = entry.get("title", "")
        link = entry.get("link", "")
        published = entry.get("published", "")
        articles.append(f"- {title} ({published})\n  Link: {link}")
        structured.append({
            "title": title,
            "date": published[:16] if published else "Güncel",
            "impact": "Nötr",
            "comment": "Haber detayı için Telegram özetini ve kaynağı inceleyebilirsiniz."
        })
    return articles, structured

def _setup_corporate_frame(title_left, title_right, subtitle_line, footer_items):
    """Seçenek 2: Kurumsal Açık Tema (Bloomberg / Aracı Kurum Bülteni) ana şablonu."""
    plt.style.use("default")
    fig = plt.figure(figsize=(12.5, 7.0), facecolor="#ffffff")

    header_ax = fig.add_axes([0, 0.905, 1, 0.095], facecolor="#0f172a")
    header_ax.axis("off")
    header_ax.text(0.025, 0.50, title_left, color="white", fontsize=14, fontweight="bold", va="center")
    header_ax.text(0.975, 0.50, title_right, color="#e2e8f0", fontsize=10, fontweight="bold", va="center", ha="right")

    info_ax = fig.add_axes([0.025, 0.795, 0.95, 0.09], facecolor="white")
    info_ax.axis("off")
    info_ax.text(0.0, 0.52, subtitle_line["ticker"], color="#0f172a", fontsize=13, fontweight="bold", va="center")
    info_ax.text(subtitle_line.get("metrics_x", 0.24), 0.52, subtitle_line["metrics"], color="#1e293b", fontsize=9.5, va="center")
    info_ax.plot([0, 1], [0.05, 0.05], color="#cbd5e1", linewidth=1.0)

    ax_price = fig.add_axes([0.03, 0.27, 0.895, 0.48], facecolor="#f8fafc")
    ax_vol = fig.add_axes([0.03, 0.135, 0.895, 0.115], sharex=ax_price, facecolor="#f8fafc")

    for ax in (ax_price, ax_vol):
        ax.grid(True, axis="y", linestyle="-", alpha=0.45, color="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.yaxis.tick_right()
        ax.tick_params(colors="#334155", labelsize=8.5)

    footer_ax = fig.add_axes([0.025, 0.02, 0.95, 0.08], facecolor="white")
    footer_ax.axis("off")
    footer_ax.plot([0, 1], [0.95, 0.95], color="#cbd5e1", linewidth=0.9)
    footer_ax.text(0.0, 0.58, footer_items, color="#0f172a", fontsize=8.8, fontweight="bold", va="center")
    footer_ax.text(
        0.5, 0.12,
        "Kaynak: BIST / Yahoo Finance Verileri  •  Kişisel Portföy Takip Amaçlıdır  •  Yatırım Tavsiyesi Değildir",
        color="#64748b", fontsize=7.8, ha="center", va="center",
    )

    return fig, ax_price, ax_vol

def _draw_candles(ax_price, ax_vol, plot_df):
    x = np.arange(len(plot_df))
    opens = plot_df["Open"].values.astype(float)
    highs = plot_df["High"].values.astype(float)
    lows = plot_df["Low"].values.astype(float)
    closes = plot_df["Close"].values.astype(float)
    volumes = plot_df["Volume"].values.astype(float)

    up_color = "#15803d"
    down_color = "#dc2626"
    candle_width = 0.55 if len(plot_df) <= 35 else 0.68
    y_span = max(highs.max() - lows.min(), 0.01)

    for i in range(len(plot_df)):
        color = up_color if closes[i] >= opens[i] else down_color
        ax_price.plot([x[i], x[i]], [lows[i], highs[i]], color=color, linewidth=1.0, zorder=2)
        body_bottom = min(opens[i], closes[i])
        body_height = max(abs(closes[i] - opens[i]), y_span * 0.005)
        rect = Rectangle(
            (x[i] - candle_width / 2, body_bottom),
            candle_width,
            body_height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.5,
            zorder=3,
        )
        ax_price.add_patch(rect)
        ax_vol.bar(x[i], volumes[i] / 1e6, width=candle_width, color="#cbd5e1", edgecolor="#94a3b8", linewidth=0.4)

    return x, opens, highs, lows, closes, volumes

def generate_1m_chart(ticker, info, full_df, output_path):
    plot_df = full_df.tail(22).copy()
    last_date = plot_df.index[-1]
    last_price = float(plot_df["Close"].iloc[-1])
    prev_price = float(plot_df["Close"].iloc[-2]) if len(plot_df) >= 2 else last_price
    first_price = float(plot_df["Close"].iloc[0])
    daily_pct = ((last_price - prev_price) / prev_price) * 100
    monthly_pct = ((last_price - first_price) / first_price) * 100
    high_1m = float(plot_df["High"].max())
    low_1m = float(plot_df["Low"].min())
    vol_last = float(plot_df["Volume"].iloc[-1]) / 1e6
    sma5_last = float(plot_df["SMA5"].iloc[-1])
    sma20_last = float(plot_df["SMA20"].iloc[-1])
    rsi_last = float(plot_df["RSI14"].iloc[-1]) if not np.isnan(plot_df["RSI14"].iloc[-1]) else 50.0
    durum = "Pozitif" if last_price >= sma20_last else "Temkinli"

    arrow = "▲" if daily_pct >= 0 else "▼"
    metrics_str = (
        f"Son Fiyat: {last_price:.2f} TL   |   Günlük: {arrow} {daily_pct:+.2f}%   |   "
        f"1 Aylık: {monthly_pct:+.2f}%   |   1A En Yüksek: {high_1m:.2f} TL   |   "
        f"1A En Düşük: {low_1m:.2f} TL   |   Hacim: {vol_last:.1f} Mn"
    )
    footer_str = (
        f"Özet Veriler   |   Son Kapanış: {last_price:.2f} TL   |   Günlük: {daily_pct:+.2f}%   |   "
        f"1 Ay Getiri: {monthly_pct:+.2f}%   |   SMA 5: {sma5_last:.2f} TL   |   "
        f"SMA 20: {sma20_last:.2f} TL   |   RSI (14): {rsi_last:.1f}   |   Durum: {durum}"
    )

    fig, ax_price, ax_vol = _setup_corporate_frame(
        "BIST GÜNLÜK TEKNİK RAPOR • ŞİRKET ANALİZİ",
        f"{fmt_tr_date(last_date).upper()} • ARAŞTIRMA BÜLTENİ",
        {"ticker": f"{ticker} • {info['name']}", "metrics": metrics_str, "metrics_x": 0.21},
        footer_str,
    )

    x, opens, highs, lows, closes, volumes = _draw_candles(ax_price, ax_vol, plot_df)
    ax_price.plot(x, plot_df["SMA5"].values, color="#0284c7", linewidth=1.6, label="5 Günlük Ort. (SMA 5)", zorder=4)
    ax_price.plot(x, plot_df["SMA20"].values, color="#d97706", linewidth=1.6, label="20 Günlük Ort. (SMA 20)", zorder=4)

    ax_price.axhline(high_1m, color="#64748b", linestyle="--", linewidth=0.9)
    ax_price.axhline(low_1m, color="#64748b", linestyle="--", linewidth=0.9)
    ax_price.text(x[-1] - 0.5, high_1m, f"1A Direnç: {high_1m:.2f}", color="#1e293b", fontsize=8, va="bottom", ha="right", fontweight="bold")
    ax_price.text(x[-1] - 0.5, low_1m, f"1A Destek: {low_1m:.2f}", color="#1e293b", fontsize=8, va="top", ha="right", fontweight="bold")

    ax_price.axhline(last_price, color="#0f172a", linestyle=":", linewidth=0.8, alpha=0.6)
    ax_price.text(
        len(plot_df) - 0.2, last_price, f" {last_price:.2f} TL ",
        color="white", fontsize=8.5, fontweight="bold", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor="none"),
    )

    ax_price.legend(loc="lower left", frameon=False, fontsize=8)
    ax_price.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_price.set_xlim(-0.7, len(plot_df) + 0.3)
    ax_vol.set_ylabel("İşlem Hacmi (Mn)", fontsize=7.5, color="#475569")

    tick_step = max(1, len(plot_df) // 8)
    ax_vol.set_xticks(x[::tick_step])
    ax_vol.set_xticklabels([fmt_tr_short(d) for d in plot_df.index[::tick_step]], fontsize=8, color="#334155")

    plt.savefig(output_path, dpi=160, facecolor="#ffffff")
    plt.close(fig)

def generate_since_buy_chart(ticker, info, full_df, output_path):
    buy_dt = datetime.strptime(info["buy_date"], "%Y-%m-%d")
    buy_price = float(info["buy_price"])

    plot_df = full_df[full_df.index >= info["buy_date"]].copy()
    if plot_df.empty:
        plot_df = full_df.tail(22).copy()

    last_date = plot_df.index[-1]
    last_price = float(plot_df["Close"].iloc[-1])
    prev_price = float(plot_df["Close"].iloc[-2]) if len(plot_df) >= 2 else last_price
    daily_pct = ((last_price - prev_price) / prev_price) * 100

    diff_tl = last_price - buy_price
    pnl_pct = (diff_tl / buy_price) * 100
    days_held = (last_date.to_pydatetime().replace(tzinfo=None) - buy_dt).days
    in_profit = diff_tl >= 0
    durum_txt = "KÂRDA" if in_profit else "ZARARDA"
    pnl_color = "#15803d" if in_profit else "#dc2626"
    pnl_bg = "#dcfce7" if in_profit else "#fee2e2"
    arrow = "▲" if daily_pct >= 0 else "▼"
    pnl_arrow = "▲" if in_profit else "▼"

    period_high = float(plot_df["High"].max())
    period_low = float(plot_df["Low"].min())

    metrics_str = (
        f"Son Fiyat: {last_price:.2f} TL ({arrow} {daily_pct:+.2f}%)   |   "
        f"Maliyet: {buy_price:.2f} TL ({buy_dt.strftime('%d.%m.%Y')})   |   "
        f"Süre: {days_held} Gün   |   Getiri: {pnl_arrow} {pnl_pct:+.2f}% ({diff_tl:+.2f} TL)   |   Durum: {durum_txt}"
    )
    footer_str = (
        f"Özet Portföy Verileri   |   Alım Fiyatı: {buy_price:.2f} TL   |   "
        f"Güncel Fiyat: {last_price:.2f} TL   |   Net Değişim: {diff_tl:+.2f} TL ({pnl_pct:+.2f}%)   |   "
        f"Pozisyon Süresi: {days_held} Gün   |   Durum: {durum_txt}"
    )

    fig, ax_price, ax_vol = _setup_corporate_frame(
        "BIST GÜNLÜK TEKNİK RAPOR • PORTFÖY ALIMDAN BUGÜNE TREND ANALİZİ",
        f"{fmt_tr_date(last_date).upper()} • KİŞİSEL PORTFÖY BÜLTENİ",
        {"ticker": f"{ticker} • {info['name']}", "metrics": metrics_str, "metrics_x": 0.21},
        footer_str,
    )

    x, opens, highs, lows, closes, volumes = _draw_candles(ax_price, ax_vol, plot_df)
    ax_price.plot(x, plot_df["SMA5"].values, color="#0284c7", linewidth=1.3, alpha=0.85, label="SMA 5", zorder=4)
    ax_price.plot(x, plot_df["SMA20"].values, color="#d97706", linewidth=1.3, alpha=0.85, label="SMA 20", zorder=4)

    if len(x) >= 3:
        slope, intercept = np.polyfit(x, closes, 1)
        trend_y = slope * x + intercept
        std_err = np.std(closes - trend_y)
        ax_price.plot(x, trend_y, color=pnl_color, linewidth=1.8, alpha=0.8, label="Trend Yönü", zorder=4)
        ax_price.fill_between(x, trend_y - std_err, trend_y + std_err, color=pnl_color, alpha=0.09, zorder=1)

    ax_price.axhline(buy_price, color="#b45309", linestyle="--", linewidth=1.3, zorder=3)
    ax_price.text(x[-1] - 0.5, buy_price, f"Maliyet: {buy_price:.2f} TL", color="#92400e", fontsize=8, va="bottom", ha="right", fontweight="bold")
    ax_price.scatter([0], [buy_price], color="#0f172a", s=65, zorder=5)
    ax_price.annotate(
        f"ALIM: {buy_price:.2f} TL\n({buy_dt.strftime('%d.%m.%Y')})",
        xy=(0, buy_price),
        xytext=(max(1, len(x) * 0.04), buy_price + (max(period_high, buy_price) - min(period_low, buy_price)) * 0.14),
        fontsize=7.8,
        fontweight="bold",
        color="#0f172a",
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef3c7", edgecolor="#d97706", lw=0.8),
        zorder=6,
    )

    ax_price.axhline(period_high, color="#64748b", linestyle=":", linewidth=0.9)
    ax_price.axhline(period_low, color="#64748b", linestyle=":", linewidth=0.9)
    ax_price.text(x[-1] - 0.5, period_high, f"Direnç: {period_high:.2f} TL", color="#334155", fontsize=7.8, va="bottom", ha="right")
    ax_price.text(x[-1] - 0.5, period_low, f"Destek: {period_low:.2f} TL", color="#334155", fontsize=7.8, va="top", ha="right")

    ax_price.text(
        0.5, 0.88,
        f"{pnl_arrow} {pnl_pct:+.2f}% ({diff_tl:+.2f} TL)  •  {durum_txt}",
        transform=ax_price.transAxes,
        color=pnl_color,
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=pnl_bg, edgecolor=pnl_color, lw=1.0),
        zorder=6,
    )

    ax_price.text(
        len(plot_df) - 0.2, last_price, f" {last_price:.2f} TL ",
        color="white", fontsize=8.5, fontweight="bold", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor="none"),
    )

    ax_price.set_title(
        f"ALIM TARİHİNDEN BUGÜNE TREND ({fmt_tr_date(buy_dt)} – {fmt_tr_date(last_date)} • {days_held} Günlük Süre)",
        loc="left", fontsize=9.2, fontweight="bold", color="#0f172a", pad=6,
    )
    ax_price.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_price.set_xlim(-0.9, len(plot_df) + 0.5)
    ax_vol.set_ylabel("İşlem Hacmi (Mn)", fontsize=7.5, color="#475569")

    tick_step = max(1, len(plot_df) // 8)
    ax_vol.set_xticks(x[::tick_step])
    ax_vol.set_xticklabels([fmt_tr_short(d) for d in plot_df.index[::tick_step]], fontsize=8, color="#334155")

    plt.savefig(output_path, dpi=160, facecolor="#ffffff")
    plt.close(fig)

    return f"{ticker}: Alım={buy_price:.2f} TL ({info['buy_date']}) | Son={last_price:.2f} TL | K/Z={pnl_pct:+.2f}% ({durum_txt}) | Günlük={daily_pct:+.2f}%"

def generate_html_dashboard(stock_data_dict, portfolio_meta, output_path):
    """template.html şablonunu okuyup gerçek verileri güvenli şekilde içine yerleştirir."""
    today_str = fmt_tr_date(datetime.now())
    # Tek tırnak (') ve ters eğik çizgi kaynaklı JS çökmesini önlemek için <script type="application/json"> veya escape kullanıyoruz
    portfolio_json = json.dumps(portfolio_meta, ensure_ascii=False)
    stock_data_json = json.dumps(stock_data_dict, ensure_ascii=False)

    with open("template.html", "r", encoding="utf-8") as f:
        html = f.read()

    html = (
        html.replace("{{TODAY_STR}}", today_str)
            .replace("{{PORTFOLIO_JSON}}", portfolio_json)
            .replace("{{STOCK_DATA_JSON}}", stock_data_json)
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

def summarize_with_gemini(news_data, portfolio_summary):
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
Sen veri odaklı bir Borsa İstanbul (BIST) haber ve KAP analistisin.
Aşağıda son 24 saatte çıkan KAP bildirimleri, haberler ve kullanıcının kişisel portföy özeti yer alıyor.

KURALLAR:
1. SADECE aşağıda verilen haberlere, KAP metinlerine ve fiyat verilerine sadık kal. Kesinlikle uydurma bilgi, hedef fiyat veya yatırım tavsiyesi (al/sat/tut) verme.
2. Her hisse için şu yapıyı kullan:
   <b>HİSSE - Şirket Adı</b>
   • (Varsa) KAP ve önemli haberleri en fazla 2-3 kısa maddede özetle. Yoksa "Son 24 saatte öne çıkan yeni bir KAP/haber bulunamadı." yaz.
   • <i>Fiyat Etkisi Yorumu:</i> Verilen habere dayanarak <b>Olumlu</b>, <b>Olumsuz</b> veya <b>Nötr</b> olarak etiketle ve 1-2 cümleyle sadece verilen gerekçeyi açıkla. Haber yoksa <b>Nötr</b> yaz.
   • <i>Portföy Durumu:</i> Verilen maliyet, güncel fiyat ve kâr/zarar oranını 1 kısa cümlede özetle.
3. Çıktıda sadece Telegram HTML etiketleri (<b>, <i>, <a href="...">) kullan. Markdown (** veya #) kullanma.

Kişisel Portföy Özeti:
{portfolio_summary}

Haber ve KAP Verileri:
{news_data}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

def send_telegram_photo(photo_path, caption):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    with open(photo_path, "rb") as photo:
        files = {"photo": photo}
        data = {"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"}
        res = requests.post(url, data=data, files=files, timeout=30)
        res.raise_for_status()

def send_telegram_document(doc_path, caption):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendDocument"
    with open(doc_path, "rb") as doc:
        files = {"document": doc}
        data = {"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"}
        res = requests.post(url, data=data, files=files, timeout=30)
        res.raise_for_status()

def send_telegram_message(text):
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
    portfolio_lines = []
    html_stock_data = {}
    html_portfolio_meta = {}

    for ticker, info in STOCKS.items():
        # Tüm zamanlar gerçek veriyi çek (start="2000-01-01" en garanti yöntemdir)
        df = yf.download(info["yf_symbol"], start="2000-01-01", interval="1d", progress=False)
        if not df.empty:
            if hasattr(df.columns, "levels"):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Open", "High", "Low", "Close"])
            df["SMA5"] = df["Close"].rolling(5).mean()
            df["SMA20"] = df["Close"].rolling(20).mean()
            df["RSI14"] = calc_rsi(df["Close"], 14)

            # PNG grafikleri oluştur ve gönder
            p1 = f"{ticker}_1m.png"
            p2 = f"{ticker}_since_buy.png"

            generate_1m_chart(ticker, info, df, p1)
            send_telegram_photo(p1, f"<b>📊 {ticker} ({info['name']}) — Son 1 Aylık Teknik Görünüm</b>")

            p_summary = generate_since_buy_chart(ticker, info, df, p2)
            portfolio_lines.append(p_summary)
            send_telegram_photo(p2, f"<b>📈 {ticker} ({info['name']}) — Alımdan Bugüne Trend & Kâr/Zarar</b>")

            # HTML Dashboard için tüm zamanlar günlük veri listesi
            rows = []
            for dt, row in df.iterrows():
                rows.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "open": round(float(row["Open"]), 2),
                    "high": round(float(row["High"]), 2),
                    "low": round(float(row["Low"]), 2),
                    "close": round(float(row["Close"]), 2),
                    "volume": int(row["Volume"]) if not np.isnan(row["Volume"]) else 0,
                })
            html_stock_data[ticker] = rows
        else:
            portfolio_lines.append(f"{ticker}: Fiyat verisi alınamadı.")
            html_stock_data[ticker] = []

        kap_items, kap_struct = fetch_rss(info["kap_query"], max_items=4, when="1d")
        news_items, news_struct = fetch_rss(info["news_query"], max_items=6, when="1d")

        html_portfolio_meta[ticker] = {
            "ticker": ticker,
            "name": info["name"],
            "sector": info["sector"],
            "buyDate": info["buy_date"],
            "buyPrice": info["buy_price"],
            "news": (kap_struct + news_struct)[:5] or [{
                "title": "Son 24 saatte öne çıkan yeni bir KAP/haber bulunamadı.",
                "date": "Güncel",
                "impact": "Nötr",
                "comment": ""
            }],
        }

        section = [f"### {ticker} - {info['name']}"]
        section.append("KAP Bildirimleri:\n" + ("\n".join(kap_items) if kap_items else "Yeni KAP yok."))
        section.append("Haberler:\n" + ("\n".join(news_items) if news_items else "Yeni haber yok."))
        raw_sections.append("\n".join(section))
    # İnteraktif HTML Dashboard dosyasını üret ve GitHub Pages için index.html olarak kaydet
    if all(len(html_stock_data.get(t, [])) > 0 for t in STOCKS):
        html_path = "index.html"
        generate_html_dashboard(html_stock_data, html_portfolio_meta, html_path)
        pages_url = os.environ.get("PAGES_URL", "")
        if pages_url:
            send_telegram_message(
                f"<b>📱 İnteraktif Portföy & Sepet Dashboard</b>\n"
                f"👉 <a href=\"{pages_url}\">Raporu Safari'de / Tarayıcıda Aç</a>"
            )

    summary = summarize_with_gemini("\n\n".join(raw_sections), "\n".join(portfolio_lines))
    final_message = f"<b>📰 Günlük KAP, Haber ve Portföy Bülteni</b>\n\n{summary}"
    send_telegram_message(final_message)

if __name__ == "__main__":
    main()
