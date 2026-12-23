# NEXSTOCK AI — Project Documentation

**Event:** IGNITE 2026 — Problem Statement 3  
**Tagline:** AI Demand Forecasting, Live Inventory Management & Constrained Replenishment Optimization

---

## 1. Quick Links
| Resource | URL |
|---|---|
| **Live Web App (Production)** | https://nexstock-ai-five.vercel.app |
| **Alternate Production URL** | https://nexstock-ai-nb98430-4408.vercel.app |
| **Interactive Backend API Docs (Swagger)** | https://nexstock-ai-five.vercel.app/docs |
| **Live Health Check** | https://nexstock-ai-five.vercel.app/api/health |
| **GitHub Repository** | https://github.com/nb98430-hub/nexstock-ai |

> **Demo Login:** Supplied separately on the submission portal. (You can also create a new account via the **Register** tab.)

---

## 2. Problem Statement & Solution

### Problem
Retailers lose profit in two opposite ways:
1. **Stockouts** — fast-moving, high-margin items run empty and sales are lost.
2. **Overstock** — excess inventory traps working capital and fills up warehouse space.

Traditional ordering rules fill needs in list order until budget or space runs out, ignoring profit margins, forecast uncertainty, and supplier lead-time shocks.

### Solution
**NEXSTOCK AI** connects **Prediction → Risk Sizing → Constrained Optimization → Live Execution** in a single full-stack web application:
1. **Predicts** the next 28 days of demand per SKU using Poisson Gradient Boosting.
2. **Sizes safety stock** dynamically based on holdout forecast error, service level, and lead time.
3. **Optimizes purchase orders** using Google OR-Tools (SCIP MILP) to maximize margin protected under live budget and warehouse volume limits.
4. **Manages real inventory** directly in **Supabase PostgreSQL 17** with full Add / Edit / Delete CRUD, Email/Password Auth, and Row-Level Security (RLS).

---

## 3. System Architecture

| Layer | Technology | Role |
|---|---|---|
| **Frontend** | HTML5, CSS3, Vanilla JS (`public/index.html`, synced to `static/index.html`) | Dark/light obsidian-emerald SaaS UI, 6 views, SVG charts, animations, sound/vibration auth feedback, 4 languages (`EN`, `HI`, `TE`, `TA`). Zero external CDNs. |
| **Backend** | Python 3.12 + **FastAPI** (`app.py`) | REST API, Supabase Auth & PostgREST proxy (stdlib `urllib`), ML demand engine, OR-Tools optimization solver. |
| **ML & Optimization** | `pandas`, `NumPy`, **`scikit-learn`**, **`Google OR-Tools` (SCIP)** | Demand forecasting, statistical safety stock, MILP optimizer, holdout backtesting. |
| **Database & Auth** | **Supabase PostgreSQL 17** + **Supabase Auth** | Live tables (`products`, `daily_sales`, `saved_scenarios`), JWT sessions, strict RLS policies. |
| **Hosting & VCS** | **Vercel Serverless** + **GitHub** | 24/7 public cloud deployment (`iad1`) and version control (`main`). |

### Data Flow
```text
Browser (public/index.html)
   │  Cookie (HttpOnly) / Bearer JWT
   ▼
FastAPI Backend (app.py on Vercel)
   ├──► Supabase Auth (/auth/v1/*)           ── Login, Register, Refresh, Logout, Verify JWT
   ├──► Supabase PostgREST (/rest/v1/*)      ── Publishable key + User JWT (RLS enforced)
   │       ├── public.products                  (Live CRUD catalog, qty, price, cost, margin, volume)
   │       ├── public.daily_sales               (Historical sales sample + FK to products)
   │       └── public.saved_scenarios           (User-owned scenarios via auth.uid())
   └──► Forecasting + OR-Tools SCIP Engine   ── 28d demand, safety stock, MILP plan & backtest
```

---

## 4. Machine Learning & Optimization Method

### 4.1 Demand Forecasting (`HistGradientBoostingRegressor`)
- **Loss function:** `poisson` (suited for non-negative daily unit count sales).
- **Hyperparameters:** `max_iter = 200`, `learning_rate = 0.06`, `random_state = 0`.
- **Features (7):** `pid`, `dow` (day of week), `doy` (day of year), `t` (trend), `promo` (planned promotion), `lag7`, `lag28`.
- **Leakage prevention:** Rolling lag features (`lag7`, `lag28`) are shifted back by the full forecast horizon (`H = 28` days) before averaging.
- **Validation:** Last 28 days of history held out and scored against a 28-day seasonal naive baseline using **WAPE**, **MAPE** (non-zero days), and **RMSE**.
- **Custom SKUs:** Newly added products not present in the historical training corpus automatically receive a category-average forecast (`forecast_source: "category_avg"`) so they immediately appear in KPIs, charts, risk alerts, and optimization.

### 4.2 Safety Stock & Risk Classification
$$\text{Safety Stock}_i = z(\text{service}) \times \sigma_i \times \sqrt{L_i + 7}$$
- `z(service)`: inverse normal CDF for target service level (`50%–99.9%`).
- `σᵢ`: holdout residual standard deviation per SKU.
- `Lᵢ + 7`: adjusted supplier lead time (`lead_days + lead_change`) plus 7-day review cycle.
- **Risk tags:** `Stockout` (stock < lead-time demand), `Reorder` (total need > 0), `Overstock` (stock > 28d demand + safety stock), `Healthy` (otherwise).

### 4.3 Constrained MILP Optimizer (Google OR-Tools SCIP)
Splits each SKU's order into expected-demand units (`aᵢ`) and safety-stock units (`bᵢ`):
- **Objective:** Maximize $\sum_i m_i \cdot (a_i + 0.3\,b_i)$ (prioritizing expected demand over extra buffer).
- **Budget constraint:** $\sum_i \text{cost}_i \cdot (a_i + b_i) \le \text{Budget}$
- **Space constraint:** $\sum_i \text{volume}_i \cdot (a_i + b_i) \le \text{Capacity} - \sum_i \text{stock}_i \cdot \text{volume}_i$
- **Integer bounds:** `aᵢ ∈ [0, coreᵢ]`, `bᵢ ∈ [0, SSᵢ]`, `3,000 ms` solver time limit.
- **Baseline comparison:** Scored side-by-side against a traditional list-order baseline on both forward forecast and holdout backtest.

---

## 5. Database Schema & Security (Supabase PostgreSQL 17)

### Tables
1. **`public.products`** (seeded with 100 SKUs across *Grocery, Dairy, Beverage, Household, Snacks* and 3 suppliers)
   - `id` (bigint PK), `sku` (text unique), `name` (text), `category` (text), `supplier` (text), `lead_days` (int), `quantity` (int), `price` (numeric), `cost` (numeric), `margin` (numeric), `volume` (numeric), `pid` (int unique nullable), `created_at` (timestamptz).
2. **`public.daily_sales`** (700 recent history rows across all 100 SKUs)
   - `id` (bigint PK), `product_id` (FK → `products.id`), `sale_date` (date), `t` (int), `promo` (bool), `sales` (numeric nullable), `UNIQUE (product_id, sale_date)`.
3. **`public.saved_scenarios`** (user-owned what-if runs)
   - `id` (bigint PK), `user_id` (uuid FK → `auth.users.id`), `name`, `budget`, `capacity`, `service_level`, `lead_change`, `demand_change`, `fill_rate`, `spend`, `lost_profit_avoided`, `created_at`.

### Security Model
- **Zero secret or `service_role` keys** in frontend or backend code; only `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` (`sb_publishable_...`) are used.
- **RLS enabled** on all 3 exposed tables; **`anon` role revoked** (`401 / 42501 permission denied`).
- `products` and `daily_sales`: authenticated access (`products`: full CRUD for signed-in users; `daily_sales`: read-only `SELECT`).
- `saved_scenarios`: strict per-user ownership enforced by `(select auth.uid()) = user_id` on `SELECT`, `INSERT`, `UPDATE`, and `DELETE`.
- **Auth cookies:** `HttpOnly`, `SameSite=Lax`, `Secure` (HTTPS), plus Bearer JWT support and live `/auth/v1/user` verification.

---

## 6. REST API Endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/health` | Public | Health & Supabase configuration check |
| `POST` | `/api/register` | Public | Register user via Supabase Auth |
| `POST` | `/api/login` | Public | Email/password sign-in, sets cookies & returns tokens |
| `POST` | `/api/refresh` | Cookie/Body | Refreshes Supabase access token |
| `POST` | `/api/logout` | Optional | Signs out of Supabase Auth & clears cookies |
| `GET` | `/api/me` | Required | Returns authenticated user ID & email |
| `GET` | `/api/products` | Required | Lists all products + live inventory stats |
| `POST` | `/api/products` | Required | Creates product (`409` on duplicate SKU) |
| `PUT` | `/api/products/{id}` | Required | Updates product fields in Supabase |
| `DELETE` | `/api/products/{id}` | Required | Deletes product from Supabase |
| `GET` | `/api/scenarios` | Required | Lists current user's saved scenarios |
| `POST` | `/api/scenarios` | Required | Saves scenario under `auth.uid()` |
| `DELETE` | `/api/scenarios/{id}` | Required | Deletes current user's scenario |
| `POST` | `/api/optimize` | Required | Runs SCIP MILP optimization on live `products` |

Full interactive OpenAPI schema: https://nexstock-ai-five.vercel.app/docs

---

## 7. Dashboard Features
- **6 Views:** *Overview*, *Products* (full Supabase CRUD), *Forecasts* (28-day daily demand & depletion curves), *Order Plan* (sortable/filterable table + print PO), *Scenarios* (Supabase-persisted comparisons), and *Model & Backtest*.
- **Constraint Studio:** Live sliders & numeric inputs for Budget, Capacity, Service Level, Lead Time Shift (`-2d` to `+7d`), and Demand Change (`-50%` to `+100%`), plus 5 presets (*Default*, *Tight Budget*, *Peak +30%*, *Delay +4d*, *99% Service*).
- **UX Polish:** Dark/light theme switch, animated KPI count-ups, CSV export, SKU detail drawer, responsive desktop/tablet/mobile layout, loading skeletons, empty/error states, **4 languages** (`English`, `हिन्दी`, `తెలుగు`, `தமிழ்`), and **sound + haptic vibration + shake animation** on invalid login.

---

## 8. Verification & Test Summary
Verified live against https://nexstock-ai-five.vercel.app and Supabase Postgres (`23 / 23` automated checks passed, `0` Vercel runtime errors):
- Unauthenticated requests to `/api/me`, `/api/products`, `/api/scenarios`, `/api/optimize` return `401`.
- Unauthenticated direct Supabase REST query returns `401` (`42501 permission denied`).
- Validation checks pass: invalid login (`401`), duplicate SKU (`409`), negative quantity (`422`), out-of-range service level (`422`).
- Live CRUD cycle (`POST` → `PUT` → `POST /api/optimize` on 101 live SKUs → `DELETE`) and scenario CRUD (`POST` → `GET` → `DELETE`) verified and cleaned back to `100` products.
- Sample live optimization outputs (with 101 SKUs including test SKU):
  - **Default** (`₹5L` budget): spend `₹4,99,999`, fill rate `72.71%`.
  - **Tight Budget** (`₹2L` budget): spend `₹1,99,989`, fill rate `65.54%`.
  - **Peak +30%** (`₹7.5L` budget): spend `₹7,49,935`, fill rate `66.78%`.
- Public UI (`Login`, `Register` toggle, Hindi/English language switch, `/docs`) verified in browser with `0` console errors.

---

## 9. Local Setup (VS Code / Windows)
1. Clone or download ZIP from https://github.com/nb98430-hub/nexstock-ai.
2. Copy `.env.example` to `.env` and fill in `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY`.
3. Run in terminal (Python 3.10+):
   ```powershell
   python -m venv .venv_run
   .\.venv_run\Scripts\Activate.ps1
   pip install -r requirements.txt
   uvicorn app:app --reload --port 8000
   ```
4. Open http://localhost:8000 (API docs: http://localhost:8000/docs).

---

## 10. Current Limitations & Next Steps
- **Training corpus vs DB history:** Product catalog, quantities, prices, costs, margins, volumes, and scenarios live in Supabase Postgres; the Poisson demand model trains on a reproducible 730-day synthetic corpus (`seed 42`) while `daily_sales` currently stores a 7-day sample window. Next: bulk CSV sales upload directly into `daily_sales`.
- **Shared product catalog RLS:** Any authenticated user can manage `public.products`. Next: add `owner_id uuid` (or `org_id`) for multi-tenant isolation.
- **Supply chain depth:** Currently 1 supplier per SKU, single-cycle backtest, and no open POs, expiry, or holding costs. Next: multi-supplier sourcing, rolling-origin backtests, separate validation/test splits, holding/expiry costs, and full i18n coverage across sub-tables.
