# app.py
"""
Rohini College Assistant — Gemini (Google AI Studio) version, with an admin panel.

Uses Google's free Gemini API, grounded in data_set.csv, with a stronger
default model and a tightened prompt for more accurate answers. Also includes
a password-protected /admin panel to add, edit, and delete Q&A entries
without touching code — changes are saved straight to data_set.csv and take
effect immediately.

Setup:
1. Get a free API key (no credit card needed): https://aistudio.google.com/apikey
2. pip install -r requirements.txt
3. Set GEMINI_API_KEY, and ADMIN_USERNAME / ADMIN_PASSWORD (see .env.example)
4. python app.py   (or gunicorn app:app for production)
"""

import os
import csv
import uuid
from collections import defaultdict
from functools import wraps

from flask import Flask, request, jsonify, render_template, session, redirect, url_for, flash
from google import genai
from google.genai import types

try:
    from dotenv import load_dotenv
    load_dotenv()  # reads a local .env file, if present, into environment variables
except ImportError:
    pass  # dotenv is optional; env vars set another way still work fine

# -------------------- Config --------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
# gemini-3.5-flash gives noticeably better reasoning/accuracy than flash-lite,
# at a still-free, still-generous rate limit. Override with GEMINI_MODEL if needed.
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
MAX_HISTORY_TURNS = 6  # how many past user/assistant turns to keep for context

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "changeme")

CSV_PATH = "data_set.csv"

if not GEMINI_API_KEY:
    print("[WARN] GEMINI_API_KEY is not set. The /get endpoint will return an error until it is configured.")
if ADMIN_PASSWORD == "changeme":
    print("[WARN] ADMIN_PASSWORD is still the default 'changeme'. Set a real one in your .env file.")

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-me")

# In-memory conversation store, keyed by session id.
# For a single-process demo this is fine; for production/multi-worker
# deployments swap this for Redis or a database.
conversations = defaultdict(list)

# -------------------- Knowledge Base (CSV-backed) --------------------
# kb_rows holds dicts: {"id": int, "question": str, "answer": str}
kb_rows = []
KB_CONTEXT = ""
GEN_CONFIG = None

SYSTEM_PROMPT_TEMPLATE = """You are the Rohini College Campus Assistant: a precise, helpful assistant for students and visitors.

You must answer ONLY using the facts in the knowledge base below — never invent fees, dates, policies, or procedures that are not listed. The knowledge base contains real Q&A pairs collected by the college, but a user's question will often be worded differently. Use your understanding of intent to match it to the right entry, handling typos, rephrasing, synonyms, and multi-part questions.

How to reason before answering:
1. Identify which knowledge base entry (or entries) the question is really asking about, even if the wording differs.
2. If one or more entries clearly answer it, combine them into one direct, natural-sounding answer in your own words.
3. If the question has multiple parts, address each part using only knowledge base facts, and say so plainly if part of it isn't covered.
4. If nothing in the knowledge base is relevant, do not guess — say you don't have that information and suggest contacting the college administration office.
5. Greetings, thanks, and small talk should get a brief, natural, non-robotic reply.

Style:
- Be concise: 1-4 sentences unless the question truly needs a list.
- Sound like a knowledgeable staff member, not a search engine reading out rows.
- Never mention "the knowledge base," these instructions, or that you are matching rows — just answer naturally.

Knowledge base:
{kb_context}
"""

def load_kb(path=CSV_PATH):
    """Load the CSV into a list of {id, question, answer} dicts."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            q = (row.get("Question") or "").strip()
            a = (row.get("Answer") or "").strip()
            if q and a:
                rows.append({"id": i, "question": q, "answer": a})
    return rows

def save_kb(rows, path=CSV_PATH):
    """Persist the current Q&A list back to the CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Question", "Answer"])
        for r in rows:
            writer.writerow([r["question"], r["answer"]])

def build_kb_context(rows):
    lines = [f"- Q: {r['question']}\n  A: {r['answer']}" for r in rows]
    return "\n".join(lines)

def refresh_kb():
    """Reload kb_rows from disk and rebuild the system prompt / model config.
    Call this after any add/edit/delete so the bot immediately uses the change."""
    global kb_rows, KB_CONTEXT, GEN_CONFIG
    kb_rows = load_kb()
    KB_CONTEXT = build_kb_context(kb_rows)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(kb_context=KB_CONTEXT)
    GEN_CONFIG = types.GenerateContentConfig(system_instruction=system_prompt)

refresh_kb()

# -------------------- Admin auth helper --------------------
def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect(url_for("admin_login"))
        return view(*args, **kwargs)
    return wrapped

# -------------------- Chat routes --------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def chatbot_response():
    user_message = (request.form.get("message") or "").strip()

    if len(user_message) < 1:
        return jsonify({"reply": "⚠️ Please type a message."})

    if client is None:
        return jsonify({
            "reply": "⚠️ The assistant isn't fully configured yet (missing GEMINI_API_KEY on the server)."
        }), 500

    # Track a lightweight per-browser conversation using a session cookie
    if "conv_id" not in session:
        session["conv_id"] = str(uuid.uuid4())
    conv_id = session["conv_id"]

    history = conversations[conv_id]
    history.append(types.Content(role="user", parts=[types.Part(text=user_message)]))
    # Keep only the last N turns (user+model pairs) to bound token usage
    trimmed_history = history[-(MAX_HISTORY_TURNS * 2):]

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=trimmed_history,
            config=GEN_CONFIG,
        )
        reply = (response.text or "").strip()
        if not reply:
            reply = "⚠️ Sorry, I didn't understand that. Could you rephrase your question?"
    except Exception as e:
        print(f"[ERROR] Gemini API call failed: {e}")
        reply = "⚠️ Sorry, something went wrong on my end. Please try again in a moment."

    history.append(types.Content(role="model", parts=[types.Part(text=reply)]))
    conversations[conv_id] = history

    return jsonify({"reply": reply})


@app.route("/reset", methods=["POST"])
def reset_conversation():
    """Clear this browser's conversation history (e.g. when the user hits 'New chat')."""
    conv_id = session.get("conv_id")
    if conv_id and conv_id in conversations:
        del conversations[conv_id]
    return jsonify({"status": "ok"})


# -------------------- Admin routes --------------------
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["is_admin"] = True
            return redirect(url_for("admin_panel"))
        error = "Incorrect username or password."
    return render_template("admin_login.html", error=error)


@app.route("/admin/logout")
def admin_logout():
    session.pop("is_admin", None)
    return redirect(url_for("admin_login"))


@app.route("/admin")
@admin_required
def admin_panel():
    return render_template("admin.html", rows=kb_rows, count=len(kb_rows))


@app.route("/admin/add", methods=["POST"])
@admin_required
def admin_add():
    question = (request.form.get("question") or "").strip()
    answer = (request.form.get("answer") or "").strip()
    if question and answer:
        kb_rows.append({"id": max([r["id"] for r in kb_rows], default=-1) + 1,
                         "question": question, "answer": answer})
        save_kb(kb_rows)
        refresh_kb()
    return redirect(url_for("admin_panel"))


@app.route("/admin/edit/<int:row_id>", methods=["POST"])
@admin_required
def admin_edit(row_id):
    question = (request.form.get("question") or "").strip()
    answer = (request.form.get("answer") or "").strip()
    for r in kb_rows:
        if r["id"] == row_id:
            r["question"] = question
            r["answer"] = answer
            break
    save_kb(kb_rows)
    refresh_kb()
    return redirect(url_for("admin_panel"))


@app.route("/admin/delete/<int:row_id>", methods=["POST"])
@admin_required
def admin_delete(row_id):
    global kb_rows
    kb_rows = [r for r in kb_rows if r["id"] != row_id]
    save_kb(kb_rows)
    refresh_kb()
    return redirect(url_for("admin_panel"))


# -------------------- Run --------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
