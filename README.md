# NEXSTOCK AI (IGNITE 2026, PS3)

AI Demand Forecasting, Inventory Management (Supabase PostgreSQL), and Constrained Replenishment Optimization (Google OR-Tools SCIP).

## Live App
- Production: https://nexstock-ai-five.vercel.app
- Repository: https://github.com/nb98430-hub/nexstock-ai

## Architecture
- **Frontend:** `public/index.html` (synced with `static/index.html` for local runs) — zero external CDNs, dark/light themes, 4 languages (`EN`, `HI`, `TE`, `TA`).
- **Backend:** FastAPI (`app.py`) — Supabase Auth & PostgREST proxy (using ONLY `SUPABASE_URL` + `SUPABASE_PUBLISHABLE_KEY`, enforcing RLS with the signed-in user's JWT), Poisson `HistGradientBoostingRegressor` demand model, and OR-Tools SCIP MILP optimizer.
- **Database:** Supabase PostgreSQL 17 with Row-Level Security (`public.products`, `public.daily_sales`, `public.saved_scenarios`).

## Environment Variables
Copy `.env.example` to `.env` for local runs, or configure in Vercel Project Settings:
```
SUPABASE_URL=https://<your-project-ref>.supabase.co
SUPABASE_PUBLISHABLE_KEY=sb_publishable_...
```
Never commit `.env`, secret keys, or `service_role` keys.

## Local Run
Run `./run.sh` (Windows: `run.bat`), then open http://localhost:8000 (Python 3.10+).

## Notes & Next Steps
- Inventory catalog (`products`), quantities, prices, costs, margins, volumes, and saved scenarios are read/written live in Supabase PostgreSQL with RLS.
- The 28-day Poisson demand model trains on a 730-day historical corpus (`daily_sales` currently holds a 7-day sample window); newly added custom products use category-average forecasts until historical POS rows are uploaded.
- Next steps: CSV sales upload into `daily_sales`, multi-tenant `owner_id` RLS on `products`, holding/expiry costs, and open POs.
