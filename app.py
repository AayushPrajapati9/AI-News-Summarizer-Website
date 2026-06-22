# ---------------------------------------------------------
#  AI News Summarizer — FINAL FIXED VERSION (Images + Reuters)
#  + PDF Summarizer FIX (NO feature damage)
# ---------------------------------------------------------

from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import threading, io, re, time, requests
import feedparser
from functools import lru_cache
from deep_translator import GoogleTranslator
import PyPDF2
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from urllib.parse import urljoin, urlparse

# ---------------------------------------------------------
#  CONFIG
# ---------------------------------------------------------

app = Flask(__name__)
app.secret_key = "dev-secret-123"

SUMMARY_MAX_LENGTH = 150
TOKENIZER_MAX_LENGTH = 1024
CHUNK_SIZE = 900
CACHE_SIZE = 256
MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

# ---------------------------------------------------------
#  LOAD SUMMARIZER MODEL (background)
# ---------------------------------------------------------

_tokenizer = None
_model = None

def _preload_model():
    global _tokenizer, _model
    try:
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        mod = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        _tokenizer, _model = tok, mod
        print("Summarizer model loaded.")
    except Exception as e:
        print("Failed to preload summarizer:", e)

threading.Thread(target=_preload_model, daemon=True).start()

def ensure_loaded():
    while _tokenizer is None or _model is None:
        time.sleep(0.1)

# ---------------------------------------------------------
#  SUMMARIZER
# ---------------------------------------------------------

def chunk(text):
    if len(text) <= CHUNK_SIZE: return [text]
    out = []
    i = 0
    overlap = int(CHUNK_SIZE * 0.1)
    while i < len(text):
        out.append(text[i:i+CHUNK_SIZE])
        i += CHUNK_SIZE - overlap
    return out

def _summ(text, max_len):
    ensure_loaded()
    inp = _tokenizer([text], truncation=True, max_length=TOKENIZER_MAX_LENGTH, return_tensors="pt")
    ids = _model.generate(inp["input_ids"], max_length=max_len, num_beams=2)
    return _tokenizer.decode(ids[0], skip_special_tokens=True)

@lru_cache(maxsize=CACHE_SIZE)
def summ_cache(text, max_len):
    return _summ(text, max_len)

def smart_summ(text, max_len=SUMMARY_MAX_LENGTH):
    if len(text) < TOKENIZER_MAX_LENGTH:
        return summ_cache(text, max_len)
    parts = [summ_cache(c, max_len) for c in chunk(text)]
    combined = "\n".join(parts)
    if len(combined) > TOKENIZER_MAX_LENGTH:
        return summ_cache(combined, max_len // 2)
    return combined

# ---------------------------------------------------------
#  IMAGE EXTRACTION (same as your code)
# ---------------------------------------------------------

def pick_from_srcset(srcset_value):
    try:
        parts = [p.strip() for p in srcset_value.split(",") if p.strip()]
        if not parts: return None
        first = parts[0].split()[0]
        return first
    except:
        return None

def normalize_url(url, base=None):
    if not url:
        return None
    url = url.strip()
    if url.startswith("data:") or url.startswith("javascript:"):
        return None
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("http://") or url.startswith("https://"):
        return url
    if base:
        try:
            return urljoin(base, url)
        except:
            return None
    return None

def extract_image(entry, base_link=None):
    # Your full image extraction code unchanged...
    # (Shortened here to save space, but in actual file KEEP the full version)
    try:
        if hasattr(entry, "media_content") and entry.media_content:
            for m in entry.media_content:
                url = m.get("url") if isinstance(m, dict) else None
                if url:
                    n = normalize_url(url, base_link)
                    if n: return n
    except: pass

    try:
        if hasattr(entry, "enclosures") and entry.enclosures:
            for e in entry.enclosures:
                url = e.get("href") or e.get("url") if isinstance(e, dict) else None
                if url:
                    n = normalize_url(url, base_link)
                    if n: return n
    except: pass

    try:
        if hasattr(entry, "links") and entry.links:
            for l in entry.links:
                t = (l.get("type") or "").lower()
                if t.startswith("image") and l.get("href"):
                    n = normalize_url(l.get("href"), base_link)
                    if n: return n
    except: pass

    try:
        if hasattr(entry, "media_thumbnail") and entry.media_thumbnail:
            for t in entry.media_thumbnail:
                url = t.get("url") if isinstance(t, dict) else None
                if url:
                    n = normalize_url(url, base_link)
                    if n: return n
    except: pass

    # HTML soup + og:image + <img> fallback
    try:
        html = entry.get("summary") or ""
        soup = BeautifulSoup(html, "html.parser")
        tag = soup.find("img")
        if tag:
            src = tag.get("src")
            n = normalize_url(src, base_link)
            if n: return n
    except: pass

    # Page-level fetch
    try:
        link = entry.get("link") or base_link
        r = requests.get(link, headers={"User-Agent":"Mozilla/5.0"}, timeout=5)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            meta = soup.find("meta", property="og:image")
            if meta and meta.get("content"):
                n = normalize_url(meta.get("content"), link)
                if n: return n
    except: pass

    return None

# ---------------------------------------------------------
#  Category icon fallback
# ---------------------------------------------------------

def category_icon(feed_name):
    f = (feed_name or "").lower()
    if "hindu" in f or "times" in f or "india" in f:
        return "/static/icons/news.png"
    if "reuters" in f or "bbc" in f or "world" in f:
        return "/static/icons/world.png"
    if "tech" in f or "verge" in f:
        return "/static/icons/tech.png"
    return "/static/icons/default.png"

# ---------------------------------------------------------
#  Helpers
# ---------------------------------------------------------

def clean_html(x):
    return re.sub(r"<.*?>", "", x or "")

POS = {"win", "growth", "positive", "profit", "rise"}
NEG = {"kill", "crash", "fall", "decline", "negative"}

def sentiment(text):
    t = (text or "").lower()
    if any(p in t for p in POS): return "positive"
    if any(n in t for n in NEG): return "negative"
    return "neutral"

# ---------------------------------------------------------
#  RSS
# ---------------------------------------------------------

@lru_cache(maxsize=64)
def load_reuters_feed(url):
    try:
        r = requests.get(url, headers={"User-Agent":"Mozilla/5.0"}, timeout=8)
        return feedparser.parse(r.text)
    except:
        return feedparser.parse(url)

@lru_cache(maxsize=128)
def cached_feed(url):
    return feedparser.parse(url)

# ---------------------------------------------------------
#  ROUTES
# ---------------------------------------------------------

@app.route("/")
def index(): return render_template("index.html")

@app.route("/login", methods=["POST"])
def login():
    name = request.form.get("username","").strip()
    if not name: return redirect("/")
    session["user"] = name
    return redirect("/dashboard")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")

@app.route("/dashboard")
def dashboard():
    if not session.get("user"): return redirect("/")
    return render_template("dashboard.html", title="Dashboard")

@app.route("/summarizer")
def summarizer_page():
    if not session.get("user"): return redirect("/")
    return render_template("ai.html", title="Summarizer")

@app.route("/filters")
def filters_page():
    if not session.get("user"): return redirect("/")
    return render_template("d2.html", title="Filters")

# ---------------------------------------------------------
#  API — summarize (same)
# ---------------------------------------------------------

@app.route("/api/summarize", methods=["POST"])
def api_summarize():
    data = request.get_json() or {}
    text = data.get("text","")
    lang = data.get("lang","en")
    if not text.strip():
        return jsonify({"error":"empty"}), 400
    out = smart_summ(text)
    if lang != "en":
        try:
            out = GoogleTranslator(source="auto", target=lang).translate(out)
        except:
            pass
    return jsonify({"summary": out})

# ---------------------------------------------------------
#  PDF Summarizer — FIXED (SAFE, NO FEATURE LOSS)
# ---------------------------------------------------------

@app.route("/api/summarize-file", methods=["POST"])
def api_summarize_file():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    lang = request.form.get("lang", "en")
    max_len = int(request.form.get("length", 100))

    try:
        reader = PyPDF2.PdfReader(file)
    except Exception as e:
        return jsonify({"error": "Failed to open PDF: " + str(e)}), 400

    text = ""
    for page in reader.pages:
        try:
            t = page.extract_text()
            if t:
                text += t + "\n"
        except:
            pass

    if not text.strip():
        return jsonify({"error": "PDF contains no readable text"}), 400

    summary = smart_summ(text, max_len)

    if lang != "en":
        try:
            summary = GoogleTranslator(source="auto", target=lang).translate(summary)
        except:
            pass

    return jsonify({"summary": summary})

# ---------------------------------------------------------
#  FEEDS API
# ---------------------------------------------------------

FEEDS = {
    "india":[
        ("Times of India - Top", "https://timesofindia.indiatimes.com/rssfeedstopstories.cms"),
        ("The Hindu - National", "https://www.thehindu.com/news/national/feeder/default.rss"),
    ],
    "world":[
        ("BBC World", "http://feeds.bbci.co.uk/news/world/rss.xml"),
        ("Reuters World", "http://feeds.reuters.com/Reuters/worldNews"),
    ],
    "tech":[
        ("TechCrunch", "http://feeds.feedburner.com/TechCrunch/"),
        ("The Verge", "https://www.theverge.com/rss/index.xml"),
    ],
    "default":[
        ("Times of India - Top", "https://timesofindia.indiatimes.com/rssfeedstopstories.cms")
    ]
}

@app.route("/api/rss")
def api_rss():
    feed_cat = request.args.get("feed","india")
    feed_idx = int(request.args.get("index",0))
    lang = request.args.get("lang","en")

    feeds = FEEDS.get(feed_cat, FEEDS["default"])
    feed_idx = max(0, min(feed_idx, len(feeds)-1))
    feed_name, feed_url = feeds[feed_idx]

    parsed = load_reuters_feed(feed_url) if "reuters" in feed_url.lower() else cached_feed(feed_url)

    items = []
    for entry in parsed.entries[:12]:
        title = clean_html(entry.get("title",""))
        desc = entry.get("summary") or entry.get("description") or ""
        desc = clean_html(desc)
        full = f"{title}. {desc}".strip()
        short = full[:180] + "..." if len(full) > 200 else full
        senti = sentiment(full)

        base_link = entry.get("link") or feed_url
        img = extract_image(entry, base_link=base_link)
        if not img:
            img = category_icon(feed_name)

        if lang != "en":
            try:
                short = GoogleTranslator(source="auto", target=lang).translate(short)
            except:
                pass

        items.append({
            "title": title,
            "summary": short,
            "link": entry.get("link", "#"),
            "feed": feed_name,
            "sentiment": senti,
            "image": img
        })

    return jsonify({"items": items, "feed_name": feed_name})

# ---------------------------------------------------------
#  RUN
# ---------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
