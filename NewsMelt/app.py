# app.py
from flask import Flask, render_template, request, redirect, url_for, session, make_response, jsonify
from datetime import datetime, timedelta
import os
import csv
import requests
import random
import re
import time
from functools import wraps
from newspaper import Article
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from docx import Document

from openai import OpenAI

load_dotenv()

# ---------- CONFIG ----------
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "NewsMelt_secret_key")
app.permanent_session_lifetime = timedelta(hours=3)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", None)

USERNAME = os.getenv("INFO_USERNAME", "admin")
PASSWORD = os.getenv("INFO_PASSWORD", "admin")

UPLOAD_FOLDER = "static"
HISTORY_FILE = os.path.join("static", "history.csv")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static", exist_ok=True)

# --- Rate Limiting Config ---
LAST_REQUEST_TIME = 0
MIN_INTERVAL = 3  # seconds between requests

# OpenRouter Configuration
OPENROUTER_MODEL = "google/gemma-3-27b-it:free"  # Free model on OpenRouter

def get_openrouter_client():
    """Returns an OpenAI-compatible client pointed at OpenRouter."""
    if not OPENROUTER_API_KEY:
        return None
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )

# -------------------------------
# No-cache decorator
# -------------------------------
def nocache(view):
    @wraps(view)
    def no_cache(*args, **kwargs):
        resp = make_response(view(*args, **kwargs))
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, public, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"
        return resp
    return no_cache

# -------------------------------
# SMART SUMMARY GENERATION (Enhanced - fallback)
# -------------------------------
def generate_smart_summary(text, length="short"):
    """
    Rule-based fallback summarizer (optimized for short summaries).
    Always returns a short 3-sentence summary even for long input text.
    """
    import heapq
    from collections import Counter

    if not text or not text.strip():
        return ""

    # Clean and split into sentences
    # Collapse all whitespace to single spaces to help regex splitting
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Simple but robust splitting: split on punctuation followed by any whitespace or end-of-string
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
    
    if len(sentences) <= 3:
        return text.strip()

    # Score sentences by word frequency
    words = re.findall(r'\b[A-Za-z]{4,}\b', text.lower())
    stopwords = {"that", "with", "from", "this", "they", "their", "will", "would", "which", "there", "about", "could", "should", "than", "been"}
    freq = Counter(w for w in words if w not in stopwords)
    
    if not freq:
        return " ".join(sentences[:3])

    max_f = max(freq.values())
    for w in freq: freq[w] /= max_f

    # Score sentences by word relevance + position preference
    scores = {}
    for i, sent in enumerate(sentences):
        s_words = re.findall(r'\b[A-Za-z]{4,}\b', sent.lower())
        if not s_words:
            scores[sent] = 0
            continue
        
        # Base score from word weight
        score = sum(freq.get(w, 0) for w in s_words) / (len(s_words) ** 0.5)
        
        # Position bias: prefer the very beginning and very end
        if i == 0: score *= 1.8
        elif i == 1: score *= 1.3
        elif i == len(sentences) - 1: score *= 1.5
        
        # Topic keyword bonus
        if any(k in sent.lower() for k in ["summary", "concluded", "released", "important", "key", "main", "feature"]):
            score += 1.0
            
        scores[sent] = score

    # Pick top sentences and sort them by original order to keep flow
    top_sentences = heapq.nlargest(3, scores, key=scores.get)
    final_sentences = [s for s in sentences if s in top_sentences]
    
    # SAFETY: If for some reason we still have too much text, just take first 3 sentences
    if len(final_sentences) > 3:
        final_sentences = final_sentences[:3]
    
    result = " ".join(final_sentences).strip()
    
    # Final check: if result is still identical to original or too long, force slice
    if len(result) > len(text) * 0.8 or len(final_sentences) < 1:
        return " ".join(sentences[:3])

    return result

# -------------------------------
# AI summarization (uses OpenRouter if available, else fallback)
# -------------------------------
def generate_ai_summary(text, length="Medium"):
    """
    Summarize text using OpenRouter API (OpenAI-compatible).
    Produces a proper, structured summary based on the selected length.
    Fallback to rule-based summarizer only if OpenRouter fails.
    """
    if not text or not text.strip():
        return ""

    global LAST_REQUEST_TIME

    # Rate limit protection
    if time.time() - LAST_REQUEST_TIME < MIN_INTERVAL:
        print("[AI] Waiting to avoid rate limit...")
        time.sleep(MIN_INTERVAL)

    LAST_REQUEST_TIME = time.time()

    client = get_openrouter_client()
    if not client:
        print("[AI] OpenRouter client unavailable. Falling back to rule-based summary.")
        return generate_smart_summary(text, "short")

    # Increase input limit for better context (8000 chars gives more to summarize)
    if len(text) > 8000:
        print(f"[AI] Input text too long ({len(text)} chars). Truncating to 8000 chars.")
        text = text[:8000]

    # Map length selection to specific instructions
    length_lower = length.lower() if length else "medium"
    if length_lower == "short":
        length_instruction = (
            "Write a SHORT, concise summary of 2 to 3 complete sentences. "
            "Focus strictly on the core message: what happened, who was involved, and why it matters. Omit minor details."
        )
        max_tokens = 150
    elif length_lower == "long":
        length_instruction = (
            "Write a COMPREHENSIVE summary of 5 to 7 complete sentences. "
            "Cover major points, key figures, and events, but keep it concise and strictly relevant. Do not include unnecessary filler."
        )
        max_tokens = 500
    else:  # Medium (default)
        length_instruction = (
            "Write a MEDIUM-length summary of 1 to 2 complete sentences. "
            "Highlight the main topic, key entities, and the overall outcome, keeping the summary focused and direct."
        )
        max_tokens = 80

    # Abstractive summarization prompt — forces rephrasing, not copying
    prompt = f"""You are a professional text summarizer. Your task is to extract the core ideas from the given text and write a highly concise summary IN YOUR OWN WORDS.

STRICT RULES:
- {length_instruction}
- CRITICAL: Do NOT copy or paste any sentence from the original text. Every sentence in your summary must be freshly written.
- CRITICAL: Synthesize and compress the key points — do NOT lift phrases verbatim. Be abstractive.
- Keep it punchy and direct. Eliminate unnecessary fluff, minor specific details (like secondary locations or exact timestamps), and filler words.
- Accurately capture: WHO is involved, WHAT happened, and what the OUTCOME or significance is.
- Include important names, numbers, and key facts only if they are central to the main story.
- Do NOT use vague phrases like "various events occurred" or "the article talks about." State the facts directly.
- Every sentence must be complete and grammatically correct.

TEXT TO SUMMARIZE:
{text.strip()}

SUMMARY (write in your own words, highly concise, do NOT copy from the text above):"""

    try:
        print(f"[AI] Sending request to OpenRouter | model: {OPENROUTER_MODEL} | length: {length} | max_tokens: {max_tokens}")
        response = client.chat.completions.create(
            model=OPENROUTER_MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.3,  # Lower temperature = more factual, less creative hallucination
        )

        summary = response.choices[0].message.content.strip()

        # Strip any stray "SUMMARY:" prefix the model might echo
        if summary.lower().startswith("summary:"):
            summary = summary[8:].strip()

        print(f"[AI] Summary generated: {len(summary)} chars")

        if len(summary) < 40:
            print(f"[AI] Warning: Summary is suspiciously short ({len(summary)} chars). Using fallback.")
            return generate_smart_summary(text, "short")

        return summary

    except Exception as e:
        error_msg = str(e).lower()
        if "429" in error_msg or "quota" in error_msg or "rate" in error_msg:
            print(f"[AI] Rate limit hit: {e}. Using rule-based fallback.")
            return "[Rate Limit — Please wait a moment] " + generate_smart_summary(text, "short")

        print(f"[AI] OpenRouter summarization failed: {e}. Falling back to rule-based summary.")
        return generate_smart_summary(text, "short")

# -------------------------------
# LOGIN
# -------------------------------
@app.route("/", methods=["GET", "POST"])
@nocache
def login():
    if "user" in session:
        return redirect(url_for("input_screen", action="upload"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == USERNAME and password == PASSWORD:
            session.permanent = True
            session["user"] = username
            return redirect(url_for("input_screen", action="upload"))

        else:
            error = "Invalid username or password!"
    return render_template("login.html", error=error)

# -------------------------------
# SUMMARIZE FROM URL (AI preferred but FALLBACK allowed)
# -------------------------------
@app.route("/summarize_url", methods=["POST"])
@nocache
def summarize_url():
    if "user" not in session:
        return redirect(url_for("login"))

    url = request.form.get("article_url", "").strip()
    if not url:
        return jsonify({"error": "Please enter a valid article URL."}), 400

    try:
        from newspaper import Article
        import requests, re

        article = Article(url)

        # --- Add User-Agent header to bypass 403 ---
        response = requests.get(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"
                )
            },
            timeout=10
        )

        # Pass HTML content to newspaper
        article.download(input_html=response.text)
        article.parse()

        text = article.text.strip()
        title = article.title or "Web Article"

        # Fallback if too short
        if len(text) < 200:
            print(f"[WARN] Short article text ({len(text)} chars). Attempting HTML fallback for:", url)
            clean_text = re.sub(r'<[^>]+>', ' ', response.text)
            clean_text = re.sub(r'\s+', ' ', clean_text)
            text = clean_text[:5000]

            if len(text) < 100:
                return jsonify({"error": "Article content could not be extracted. Try another URL."}), 400

        # Generate summary using user-selected length
        selected_length = session.get("summary_length", "Medium")
        summary = generate_ai_summary(text, selected_length)

        # Save session data
        session["original_text"] = f"{title}\n\n{text}"
        session["summary_text"] = summary
        session["summary_length"] = selected_length
        session["summary_percent"] = "50"

        print(f"[INFO] Summarized article: {title[:70]}... ({len(text)} chars)")
        return jsonify({"summary": summary, "title": title})

    except Exception as e:
        print(f"[ERROR] summarize_url failed: {e}")
        return jsonify({"error": f"Failed to extract article: {e}"}), 500

# -------------------------------
# INPUT SCREEN
# -------------------------------
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/input/<action>", methods=["GET", "POST"])
@nocache
def input_screen(action=None):
    if "user" not in session:
        return redirect(url_for("login"))

    referrer = request.headers.get('Referer', '')
    is_from_summarization_or_history = 'summarization' in referrer or 'history' in referrer

    should_clear = action == 'clear' or (request.method == "GET" and not is_from_summarization_or_history)

    if should_clear:
        session.pop("original_text", None)
        session.pop("summary_text", None)
        session.pop("summary_length", None)
        session.pop("summary_percent", None)
        text = ""
        selected_length = "Medium"
        preview_summary = ""
        summary_percent = "50"
    else:
        text = session.get("original_text", "")
        selected_length = session.get("summary_length", "Medium")
        preview_summary = session.get("summary_text", "")
        summary_percent = session.get("summary_percent", "50")

    if request.method == "POST":
        # Get input data
        text = request.form.get("article_text", "").strip()
        selected_length = request.form.get("summary_length", "Medium")
        summary_percent = request.form.get("summary_percent", "50")
        file = request.files.get("upload_file")

        # --- File Upload and Text Extraction ---
        if file and file.filename:
            filename = file.filename
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            ext = filename.lower().split('.')[-1]

            extracted_text = ""
            try:
                if ext == "txt":
                    with open(filepath, "r", encoding="utf-8") as f:
                        extracted_text = f.read()

                elif ext == "pdf":
                    with open(filepath, "rb") as f:
                        reader = PdfReader(f)
                        extracted_text = " ".join([page.extract_text() or "" for page in reader.pages])

                elif ext == "docx":
                    doc = Document(filepath)
                    extracted_text = "\n".join([p.text for p in doc.paragraphs])

                else:
                    extracted_text = ""

            except Exception as e:
                print(f"Error reading uploaded file: {e}")
                extracted_text = ""

            # If file had text, overwrite form text
            if extracted_text.strip():
                text = extracted_text.strip()

        # --- Validation: Ensure text exists ---
        if not text.strip():
            return render_template("inputScreen.html", user=session["user"],
                                   article_text="", summary="",
                                   selected_length=selected_length,
                                   summary_percent=summary_percent,
                                   alert="Please enter or upload some text before summarizing!")

        # --- Generate Summary using AI ---
        preview_summary = generate_ai_summary(text, selected_length)

        # --- Save to session ---
        session["original_text"] = text
        session["summary_text"] = preview_summary
        session["summary_length"] = selected_length
        session["summary_percent"] = summary_percent

        return redirect(url_for("summarization"))

    # --- Render Input Screen ---
    return render_template("inputScreen.html", user=session["user"],
                           article_text=text, summary=preview_summary,
                           selected_length=selected_length,
                           summary_percent=summary_percent)

# -------------------------------
# SUMMARIZATION SCREEN
# -------------------------------
@app.route("/summarization")
@nocache
def summarization():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("summarization.html",
                           original_text=session.get("original_text", ""),
                           summary_text=session.get("summary_text", ""),
                           summary_length=session.get("summary_length", "Medium"),
                           summary_percent=session.get("summary_percent", "50"))

# -------------------------------
# SAVE SUMMARY
# -------------------------------
@app.route("/save_summary", methods=["POST"])
@nocache
def save_summary():
    if "user" not in session:
        return redirect(url_for("login"))

    original_text = session.get("original_text", "")
    summary_text = session.get("summary_text", "")
    summary_length = session.get("summary_length", "Medium")

    if not original_text.strip() or not summary_text.strip():
        return "No summary available to save.", 400

    file_exists = os.path.isfile(HISTORY_FILE)
    fieldnames = ["Date", "Length", "Original", "Summary"]

    with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Length": summary_length,
            "Original": original_text,
            "Summary": summary_text
        })

    return redirect(url_for("history"))

# -------------------------------
# FETCH NEWS
# -------------------------------
@app.route("/fetch_news")
@nocache
def fetch_news():
    if "user" not in session:
        return redirect(url_for("login"))

    API_KEY = NEWSAPI_KEY or "4c4d3ee2d0b8437ba170b11cb87fff72"
    if not API_KEY:
        # If no key provided, we can attempt the older hard-coded fallback but it's better to require a key.
        return "No NEWSAPI_KEY configured. Please set NEWSAPI_KEY in environment.", 500

    endpoints = [
        f"https://newsapi.org/v2/top-headlines?country=us&language=en&pageSize=20&apiKey={API_KEY}",
        f"https://newsapi.org/v2/everything?q=world news&language=en&sortBy=publishedAt&pageSize=20&apiKey={API_KEY}",
        f"https://newsapi.org/v2/everything?q=politics&language=en&sortBy=publishedAt&pageSize=20&apiKey={API_KEY}"
    ]

    for url in endpoints:
        try:
            res = requests.get(url, timeout=10)
            data = res.json()

            if data.get("status") == "ok" and data.get("articles"):
                articles = data["articles"]
                random.shuffle(articles)

                for article in articles:
                    if not article.get("url"):
                        continue

                    full_text = ""
                    try:
                        news_article = Article(article["url"])
                        news_article.download()
                        news_article.parse()
                        full_text = news_article.text.strip()
                        full_text = re.sub(r'\s+', ' ', full_text)
                    except Exception as e:
                        print(f"Error fetching article: {e}")
                        continue

                    if len(full_text) < 400:
                        continue

                    title = article.get("title", "").strip()
                    selected_length = session.get("summary_length", "Medium")
                    summary = generate_ai_summary(full_text, selected_length)  # uses user-selected length

                    formatted_text = f"{title}\n\n{full_text}"

                    session["original_text"] = formatted_text
                    session["summary_text"] = summary
                    session["summary_length"] = selected_length
                    session["summary_percent"] = "50"

                    print(f"Fetched: {title[:60]}...")
                    return redirect(url_for("summarization"))

        except Exception as e:
            print(f"Error in fetch_news: {e}")
            continue

    return "No valid news articles available. Try again later.", 500

# -------------------------------
# HISTORY
# -------------------------------
@app.route("/history")
@nocache
def history():
    if "user" not in session:
        return redirect(url_for("login"))
    history_data = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            history_data = list(reader)
    # reverse to show newest first
    history_data.reverse()
    return render_template("historyScreen.html", history_data=history_data)

# -------------------------------
# LOGOUT
# -------------------------------
@app.route("/logout")
@nocache
def logout():
    session.clear()
    return redirect(url_for("login"))

# -------------------------------
# TEST AI (Verification)
# -------------------------------
@app.route("/test_ai")
def test_ai():
    """Simple route to test OpenRouter connectivity."""
    test_text = "The earth orbits the sun every 365 days. It is the third planet from the sun. It has one moon."
    summary = generate_ai_summary(test_text)
    
    status = "SUCCESS" if OPENROUTER_API_KEY and len(summary) > 30 else "FAILED"
    message = f"OpenRouter Status: {status}<br>Model: {OPENROUTER_MODEL}<br>Summary: {summary}"
    
    if not OPENROUTER_API_KEY:
        message += "<br><b>Error: OPENROUTER_API_KEY is missing from .env</b>"
        
    return message

# -------------------------------
# RUN APP
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
