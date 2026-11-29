# AI Trading Research Lab — Vercel Hobby Deployment & Architecture Guide

## 1. Architecture Overview (Target Cost: ₹0 / Month)

- **Frontend:** Next.js 15 (App Router), React 19, TypeScript, Tailwind CSS (`app/`, `components/`, `lib/`).
- **Backend API:** Python FastAPI (`api/index.py`) deployed as a Vercel Python Serverless Function (`/api/*`), reusing all existing trading, backtesting, SMC, calculator, analytics, and report modules in `src/`.
- **Legacy Streamlit App:** Preserved untouched (`app.py`) for local full-power research.
- **Authentication:** Single-user (`APP_USER_ID=Pankaj Kushwah`) with Argon2id/bcrypt password verification, HMAC-SHA256 signed `HttpOnly` + `SameSite=Lax` + `Secure` cookies (`api/auth.py`), per-IP failure rate limiting, and zero public registration.

---

## 2. Updated Folder Structure

```
E:\trade back\
├── api/                     # Vercel Python FastAPI backend
│   ├── __init__.py
│   ├── auth.py              # Single-user Argon2id + HMAC HttpOnly cookie auth
│   ├── index.py             # FastAPI endpoints reusing src/
│   └── storage.py           # Local vs Vercel /tmp storage resolver
├── app/                     # Next.js App Router frontend
│   ├── globals.css
│   ├── layout.tsx
│   └── page.tsx
├── components/              # Responsive Next.js UI & TradingView Canvas Replay
│   ├── LabWorkspace.tsx
│   ├── LoginGate.tsx
│   └── TradingViewReplay.tsx
├── lib/api.ts
├── src/                     # Existing Python trading engine & Streamlit UI (preserved)
├── app.py                   # Existing Streamlit app (preserved)
├── vercel.json              # Vercel routing & serverless excludeFiles config
├── next.config.ts           # Local dev API proxy (/api -> 127.0.0.1:8000)
├── package.json
├── requirements.txt
├── .env.example
└── VERCEL_DEPLOYMENT.md
```

---

## 3. Local Testing Instructions

### A. Run Python + Next.js Tests & Production Build
```powershell
# 1. Python backend, auth, backtesting, calculator, and UI tests
Set-Location "E:\trade back"
& ".venv\Scripts\python.exe" -m pytest -v

# 2. Next.js TypeScript & production build
npm.cmd run build
```

### B. Run Both Servers Locally
Terminal 1 (FastAPI backend on port 8000):
```powershell
Set-Location "E:\trade back"
& ".venv\Scripts\python.exe" -m uvicorn api.index:app --host 127.0.0.1 --port 8000 --reload
```
Terminal 2 (Next.js frontend on port 3000):
```powershell
Set-Location "E:\trade back"
npm.cmd run dev
```
Open `http://127.0.0.1:3000` and sign in as `Pankaj Kushwah`.

---

## 4. Vercel Hobby Deployment Steps (Manual — Never Auto-Deployed)

1. **Create a Private GitHub Repository** and push your code (`.gitignore` excludes `.env`, `data_store/`, `backups/`, `logs/`, `reports/`, `node_modules/`, `.next/`).
2. **Import into Vercel:**
   - Go to **vercel.com → Add New Project → Import Git Repository** (select your private repo).
   - Framework Preset: **Next.js** (auto-detected).
3. **Set Environment Variables in Vercel Project Settings** (copy values from your local `.env`, never commit `.env`):
   - `APP_USER_ID` = `Pankaj Kushwah`
   - `APP_PASSWORD_HASH` = *(your Argon2id hash from local `.env`)*
   - `SESSION_SECRET` = *(your 64-hex secret from local `.env`)*
   - `APP_ENV` = `production`
   - `SESSION_TIMEOUT_SECS` = `28800`
   - `GEMINI_API_KEY` = *(optional, for Gemini AI Analyst & Strategy Lab)*
4. **Deploy.** Vercel serves the Next.js frontend and `/api/*` FastAPI routes over HTTPS automatically.

---

## 5. Free-Tier Limitations & Cost Breakdown (₹0 Target)

| Resource | Vercel Hobby (₹0) Limit | Impact & Free Workaround |
|---|---|---|
| **Serverless Bundle Size** | 250 MB unzipped per Python function | `vercel.json` excludes `data_store/`, `backups/`, `logs/`, `reports/`, `.venv/`. Note: if full scientific stack (`pandas` + `scipy` + `pyarrow` + `reportlab` + `openpyxl`) exceeds 250 MB during Vercel build, move `plotly`/`streamlit` to a separate `requirements-streamlit.txt` before deploying. |
| **Function Timeout** | 10s default / up to 60s (`maxDuration: 60`) | Single-instrument backtests, calculators, Chart Replay, AI Lab, Prop Simulator, and reports fit inside 60s. Multi-year M5 grid optimizations (>60s) should run locally or on a free **Hugging Face Spaces** / **Oracle Always Free** worker. |
| **Ephemeral Filesystem** | `/tmp` resets on cold starts | `api/storage.py` uses `/tmp/trade_lab_store` on Vercel so it never crashes. For permanent free-tier cloud persistence: **Turso (libSQL, 9 GB free)** for DB + **Cloudflare R2 (10 GB free, $0 egress)** for private Parquet datasets. |
| **Request Payload** | 4.5 MB max body | Screenshot uploads are capped at 4 MB in `/api/strategies/screenshot`. |
