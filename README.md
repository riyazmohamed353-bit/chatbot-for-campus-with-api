# Rohini College Assistant

A campus Q&A chatbot backed by the Google Gemini API. Instead of exact keyword
matching, it uses Gemini to semantically understand student questions and
answers grounded only in `data_set.csv`.

## Setup

1. Clone this repo and open the folder.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Get a free Gemini API key (no credit card needed): https://aistudio.google.com/apikey
4. Set it as an environment variable:

   **Windows (Command Prompt)**
   ```
   set GEMINI_API_KEY=your-actual-key-here
   ```
   **Windows (PowerShell)**
   ```
   $env:GEMINI_API_KEY="your-actual-key-here"
   ```
   **macOS/Linux**
   ```
   export GEMINI_API_KEY=your-actual-key-here
   ```

5. Run it:
   ```
   python app.py
   ```
   Then open http://127.0.0.1:5000

## Deploying

This includes a `Procfile`, so it deploys as-is to Render, Heroku, or similar
platforms with `gunicorn app:app`. Set `GEMINI_API_KEY` as an environment
variable in your hosting provider's dashboard — never commit it to the repo.

## Admin panel

Visit `/admin` to add, edit, or delete Q&A entries without touching code.
Changes save straight to `data_set.csv` and the chatbot picks them up
immediately — no restart needed.

Set your own login in `.env` before deploying:
```
ADMIN_USERNAME=admin
ADMIN_PASSWORD=a-real-password-not-the-default
```

## Project structure

```
app.py                # Flask app + Gemini API integration
data_set.csv           # College Q&A knowledge base
templates/index.html   # Chat UI
requirements.txt
Procfile
.env.example           # Template for local environment variables
```
