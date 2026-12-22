"""NEXSTOCK AI: Supabase-backed inventory management, demand forecasting & MILP optimization."""
from pathlib import Path
from statistics import NormalDist
from typing import Any
import json, os, urllib.error, urllib.parse, urllib.request
import numpy as np, pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.ensemble import HistGradientBoostingRegressor
from ortools.linear_solver import pywraplp

ROOT = Path(__file__).parent


def _load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    try:
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except OSError:
        pass


_load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_PUBLISHABLE_KEY") or os.environ.get("SUPABASE_ANON_KEY", "")
ACCESS_COOKIE = "sb_access_token"
REFRESH_COOKIE = "sb_refresh_token"
COOKIE_TTL = 60 * 60 * 24 * 7  # 7 days for refresh cookie


def _sb_configured() -> None:
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise HTTPException(status_code=500, detail="Supabase environment variables are not configured.")


def _sb_request(
    method: str,
    path: str,
    *,
    token: str | None = None,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    """Call Supabase Auth or PostgREST using ONLY the publishable key + user JWT (RLS enforced)."""
    _sb_configured()
    url = f"{SUPABASE_URL}{path}"
    req_headers: dict[str, str] = {
        "apikey": SUPABASE_KEY,
        "Accept": "application/json",
    }
    if token:
        req_headers["Authorization"] = f"Bearer {token}"
    if headers:
        req_headers.update(headers)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            payload = {"message": raw}
        return exc.code, payload
    except urllib.error.URLError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach Supabase: {exc.reason}")


def _sb_err_msg(payload: Any, fallback: str) -> str:
    if isinstance(payload, dict):
        return str(
            payload.get("msg")
            or payload.get("error_description")
            or payload.get("message")
            or payload.get("error")
            or fallback
        )
    return fallback


def _is_https(request: Request) -> bool:
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"


def _set_auth_cookies(response: Response, request: Request, access: str, refresh: str | None = None, max_age: int = 3600) -> None:
    secure = _is_https(request)
    response.set_cookie(
        ACCESS_COOKIE, access, max_age=max_age,
        httponly=True, samesite="lax", secure=secure, path="/"
    )
    if refresh:
        response.set_cookie(
            REFRESH_COOKIE, refresh, max_age=COOKIE_TTL,
            httponly=True, samesite="lax", secure=secure, path="/"
        )


def _clear_auth_cookies(response: Response) -> None:
    response.delete_cookie(ACCESS_COOKIE, path="/")
    response.delete_cookie(REFRESH_COOKIE, path="/")


def _extract_token(request: Request) -> str | None:
    tok = request.cookies.get(ACCESS_COOKIE)
    if not tok:
        auth_h = request.headers.get("authorization", "")
        if auth_h.lower().startswith("bearer "):
            tok = auth_h[7:].strip()
    return tok or None


def require_session(request: Request) -> dict[str, Any]:
    token = _extract_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required")
    status, data = _sb_request("GET", "/auth/v1/user", token=token)
    if status != 200 or not isinstance(data, dict) or not data.get("id"):
        raise HTTPException(status_code=401, detail="Session expired or invalid. Please sign in again.")
    return {
        "id": str(data["id"]),
        "email": str(data.get("email") or ""),
        "token": token,
    }


def _fetch_db_products(token: str) -> list[dict[str, Any]]:
    status, data = _sb_request(
        "GET",
        "/rest/v1/products?select=*&order=id.asc",
        token=token,
    )
    if status == 401 or status == 403:
        raise HTTPException(status_code=status, detail=_sb_err_msg(data, "Not authorized to read products."))
    if status != 200 or not isinstance(data, list):
        raise HTTPException(status_code=502, detail=_sb_err_msg(data, "Failed to load products from Supabase."))
    return data


# ---- Historical Demand Forecasting Engine (Poisson Gradient Boosting) ----
# Used to produce 28-day demand forecasts and holdout backtest metrics for SKUs.
# Product catalog, stock quantities, prices, costs, margins, volumes, and scenarios
# are fetched live from Supabase PostgreSQL on every request.
H, DAYS, N, REVIEW = 28, 730, 100, 7
FEATS = ["pid", "dow", "doy", "t", "promo", "lag7", "lag28"]


def _make_training_corpus():
    r = np.random.default_rng(42)
    cats = ["Grocery", "Dairy", "Beverage", "Household", "Snacks"]
    suppliers = [("Andhra Traders", 3), ("Coastal Supply", 7), ("Deccan Wholesale", 14)]
    dates = pd.date_range("2024-12-22", periods=DAYS + H)
    t = np.arange(DAYS + H)
    prods, rows = [], []
    for i in range(N):
        base, phase = r.uniform(4, 40), r.uniform(0, 6.28)
        sup, lead = suppliers[r.integers(3)]
        cost = int(r.integers(20, 300))
        prods.append(dict(pid=i, category=cats[i % 5], supplier=sup, lead=lead,
                          cost=cost, margin=round(cost * r.uniform(.12, .4), 1),
                          volume=round(r.uniform(.5, 4), 2)))
        promo = (r.random(DAYS + H) < .08).astype(int)
        mean = base * (1 + .3 * np.sin(2 * np.pi * t / 365 + phase)) * np.where(dates.dayofweek >= 5, 1.3, 1) * (1 + .6 * promo)
        sales = r.poisson(mean).astype(float)
        sales[DAYS:] = np.nan
        rows.append(pd.DataFrame(dict(pid=i, date=dates, t=t, promo=promo, sales=sales)))
    return pd.DataFrame(prods), pd.concat(rows, ignore_index=True)


_META, _S = _make_training_corpus()
_g = _S.groupby("pid").sales
_S["dow"], _S["doy"] = _S.date.dt.dayofweek, _S.date.dt.dayofyear
for _w in (7, 28):
    _S[f"lag{_w}"] = _g.transform(lambda s: s.shift(H).rolling(_w).mean())


def _fit_predict(cut: int):
    train = _S[(_S.t < cut) & _S.lag28.notna()]
    test = _S[(_S.t >= cut) & (_S.t < cut + H)]
    m = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=.06, random_state=0)
    m.fit(train[FEATS], train.sales)
    return test, m.predict(test[FEATS]).reshape(N, H)


_, HOLD = _fit_predict(DAYS - H)
ACT = _S[(_S.t >= DAYS - H) & (_S.t < DAYS)].sales.to_numpy().reshape(N, H)
NAIVE = _S[(_S.t >= DAYS - 2 * H) & (_S.t < DAYS - H)].sales.to_numpy().reshape(N, H)
SIGMA = (ACT - HOLD).std(axis=1)
_, FUT = _fit_predict(DAYS)
_GLOBAL_FUT = FUT.mean(axis=0)
_GLOBAL_SIGMA = float(SIGMA.mean())
_CAT_FUT: dict[str, np.ndarray] = {}
_CAT_SIGMA: dict[str, float] = {}
for _cat in _META["category"].unique():
    _idxs = _META.index[_META["category"] == _cat].to_numpy()
    _CAT_FUT[_cat.lower()] = FUT[_idxs].mean(axis=0)
    _CAT_SIGMA[_cat.lower()] = float(SIGMA[_idxs].mean())


def _err(f):
    nz = ACT > 0
    return dict(
        wape=round(float(np.abs(ACT - f).sum() / ACT.sum() * 100), 2),
        mape=round(float((np.abs(ACT - f)[nz] / ACT[nz]).mean() * 100), 2),
        rmse=round(float(np.sqrt(((ACT - f) ** 2).mean())), 2),
    )


METRICS = dict(model=_err(HOLD), seasonal_naive=_err(NAIVE))


# ---- Pydantic Models ----
class AuthBody(BaseModel):
    email: str | None = Field(default=None, max_length=200)
    username: str | None = Field(default=None, max_length=200)
    password: str = Field(..., min_length=1, max_length=200)

    def resolved_email(self) -> str:
        val = (self.email or self.username or "").strip()
        if not val or "@" not in val:
            raise HTTPException(status_code=400, detail="Please enter a valid email address.")
        return val


class RefreshBody(BaseModel):
    refresh_token: str | None = None


class ProductCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=160)
    sku: str = Field(..., min_length=1, max_length=80)
    category: str = Field(default="General", min_length=1, max_length=80)
    supplier: str = Field(default="Unassigned", min_length=1, max_length=120)
    lead_days: int = Field(default=7, ge=1, le=90)
    quantity: int = Field(default=0, ge=0, le=1_000_000)
    price: float = Field(default=0, ge=0)
    cost: float | None = Field(default=None, ge=0)
    margin: float | None = None
    volume: float = Field(default=1.0, ge=0.01, le=1000)


class ProductUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    sku: str | None = Field(default=None, min_length=1, max_length=80)
    category: str | None = Field(default=None, min_length=1, max_length=80)
    supplier: str | None = Field(default=None, min_length=1, max_length=120)
    lead_days: int | None = Field(default=None, ge=1, le=90)
    quantity: int | None = Field(default=None, ge=0, le=1_000_000)
    price: float | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0)
    margin: float | None = None
    volume: float | None = Field(default=None, ge=0.01, le=1000)


class ScenarioCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    budget: float = Field(..., ge=0)
    capacity: float = Field(..., ge=0)
    service_level: float = Field(..., ge=50, le=99.9)
    lead_change: int = Field(..., ge=-2, le=7)
    demand_change: float = Field(..., ge=-50, le=100)
    fill_rate: float | None = None
    spend: float | None = None
    lost_profit_avoided: float | None = None


class Params(BaseModel):
    budget: float = Field(500000, ge=0)
    capacity: float = Field(91000, ge=0)
    service: float = Field(95, ge=50, le=99.9)
    lead_change: int = Field(0, ge=-2, le=7)
    demand_change: float = Field(0, ge=-50, le=100)


def _normalize_product(row: dict[str, Any]) -> dict[str, Any]:
    price = float(row.get("price") or 0)
    raw_cost = row.get("cost")
    cost = float(raw_cost) if raw_cost is not None else round(price * 0.78, 2)
    raw_margin = row.get("margin")
    margin = float(raw_margin) if raw_margin is not None else round(max(0.0, price - cost), 2)
    qty = int(row.get("quantity") or 0)
    lead = max(1, int(row.get("lead_days") or 7))
    vol = max(0.01, float(row.get("volume") or 1.0))
    cat = str(row.get("category") or "General").strip() or "General"
    sup = str(row.get("supplier") or "Unassigned").strip() or "Unassigned"
    pid = row.get("pid")
    return {
        "id": int(row["id"]),
        "pid": int(pid) if pid is not None else None,
        "sku": str(row.get("sku") or ""),
        "name": str(row.get("name") or ""),
        "category": cat,
        "supplier": sup,
        "lead_days": lead,
        "quantity": qty,
        "price": round(price, 2),
        "cost": round(max(0.0, cost), 2),
        "margin": round(max(0.0, margin), 2),
        "volume": round(vol, 2),
        "created_at": row.get("created_at"),
    }


def _solve_plan(fc: np.ndarray, sig: np.ndarray, costs: np.ndarray, margins: np.ndarray,
                vols: np.ndarray, stocks: np.ndarray, base_leads: np.ndarray, p: Params):
    m = len(stocks)
    if m == 0:
        z_empty = np.zeros(0, dtype=int)
        f_empty = np.zeros(0, dtype=float)
        return z_empty, z_empty, f_empty, f_empty, z_empty
    z = NormalDist().inv_cdf(p.service / 100)
    L = np.maximum(1, base_leads + p.lead_change)
    fcf = fc * (1 + p.demand_change / 100)
    D = np.array([fcf[i, : min(H, int(L[i]) + REVIEW)].sum() for i in range(m)], dtype=float)
    SS = z * sig * np.sqrt(L + REVIEW)
    core = np.ceil(np.maximum(0, D - stocks)).astype(int)
    total = np.ceil(np.maximum(0, D + SS - stocks)).astype(int)
    free = max(0.0, p.capacity - float((stocks * vols).sum()))
    s = pywraplp.Solver.CreateSolver("SCIP")
    s.SetTimeLimit(3000)
    a = [s.IntVar(0, int(c), f"a{i}") for i, c in enumerate(core)]
    b = [s.IntVar(0, int(t - c), f"b{i}") for i, (t, c) in enumerate(zip(total, core))]
    s.Add(sum(float(costs[i]) * (a[i] + b[i]) for i in range(m)) <= p.budget)
    s.Add(sum(float(vols[i]) * (a[i] + b[i]) for i in range(m)) <= free)
    s.Maximize(sum(float(margins[i]) * (a[i] + 0.3 * b[i]) for i in range(m)))
    status = s.Solve()
    if status not in (s.OPTIMAL, s.FEASIBLE):
        raise HTTPException(status_code=500, detail="Optimizer solver failed to find a feasible plan.")
    q = np.array([round(a[i].solution_value() + b[i].solution_value()) for i in range(m)], dtype=int)
    return q, L, D, SS, total


def _traditional(total: np.ndarray, costs: np.ndarray, vols: np.ndarray, stocks: np.ndarray, p: Params) -> np.ndarray:
    m = len(stocks)
    q = np.zeros(m, dtype=int)
    money = p.budget
    space = max(0.0, p.capacity - float((stocks * vols).sum()))
    for i in range(m):
        max_by_money = int(money // costs[i]) if costs[i] > 0 else int(total[i])
        max_by_space = int(space // vols[i]) if vols[i] > 0 else int(total[i])
        q[i] = max(0, min(int(total[i]), max_by_money, max_by_space))
        money -= q[i] * costs[i]
        space -= q[i] * vols[i]
    return q


def _score(q: np.ndarray, demand: np.ndarray, stocks: np.ndarray, costs: np.ndarray, margins: np.ndarray) -> dict[str, Any]:
    if len(stocks) == 0:
        return dict(spend=0, units=0, fill_rate=0.0, lost_profit=0)
    have = stocks + q
    sold = np.minimum(have, demand)
    denom = float(demand.sum())
    fr = round(float(sold.sum() / denom * 100), 2) if denom > 0 else 100.0
    return dict(
        spend=int(round(float((q * costs).sum()))),
        units=int(q.sum()),
        fill_rate=fr,
        lost_profit=int(round(float(((demand - sold) * margins).sum()))),
    )


def _compute_inventory_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    total_units = sum(x["quantity"] for x in items)
    total_value = round(sum(x["quantity"] * x["price"] for x in items), 2)
    total_cost = round(sum(x["quantity"] * x["cost"] for x in items), 2)
    low_stock = sum(1 for x in items if 0 < x["quantity"] < 50)
    out_of_stock = sum(1 for x in items if x["quantity"] == 0)
    return dict(
        total_skus=len(items),
        total_units=total_units,
        inventory_value=total_value,
        inventory_cost=total_cost,
        low_stock_count=low_stock,
        out_of_stock_count=out_of_stock,
    )


app = FastAPI(title="NEXSTOCK AI")


@app.get("/")
def home():
    pub = ROOT / "public/index.html"
    return FileResponse(pub if pub.exists() else ROOT / "static/index.html")


@app.get("/api/health")
def health():
    return dict(ok=True, supabase_configured=bool(SUPABASE_URL and SUPABASE_KEY))


# ---- Supabase Email/Password Authentication ----
@app.post("/api/register")
def register(body: AuthBody, request: Request, response: Response):
    email = body.resolved_email()
    if len(body.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    status, data = _sb_request(
        "POST",
        "/auth/v1/signup",
        body={"email": email, "password": body.password},
    )
    if status >= 400:
        raise HTTPException(status_code=400 if status < 500 else 502, detail=_sb_err_msg(data, "Registration failed."))
    access = data.get("access_token") if isinstance(data, dict) else None
    refresh = data.get("refresh_token") if isinstance(data, dict) else None
    user = data.get("user") if isinstance(data, dict) else None
    if access and user:
        _set_auth_cookies(response, request, access, refresh, int(data.get("expires_in", 3600)))
        return dict(
            ok=True,
            email_confirmation_required=False,
            user=dict(id=user.get("id"), email=user.get("email") or email),
            access_token=access,
            refresh_token=refresh,
        )
    return dict(
        ok=True,
        email_confirmation_required=True,
        user=dict(id=(user or {}).get("id"), email=(user or {}).get("email") or email),
        message="Account created. Please check your email to confirm your address before signing in.",
    )


@app.post("/api/login")
def login(body: AuthBody, request: Request, response: Response):
    email = body.resolved_email()
    status, data = _sb_request(
        "POST",
        "/auth/v1/token?grant_type=password",
        body={"email": email, "password": body.password},
    )
    if status != 200 or not isinstance(data, dict) or not data.get("access_token"):
        msg = _sb_err_msg(data, "Invalid email or password.")
        raise HTTPException(status_code=401, detail=msg)
    access = data["access_token"]
    refresh = data.get("refresh_token")
    user = data.get("user") or {}
    _set_auth_cookies(response, request, access, refresh, int(data.get("expires_in", 3600)))
    return dict(
        ok=True,
        user=dict(id=user.get("id"), email=user.get("email") or email),
        access_token=access,
        refresh_token=refresh,
    )


@app.post("/api/refresh")
def refresh_session(body: RefreshBody, request: Request, response: Response):
    rt = body.refresh_token or request.cookies.get(REFRESH_COOKIE)
    if not rt:
        raise HTTPException(status_code=401, detail="No refresh token available.")
    status, data = _sb_request(
        "POST",
        "/auth/v1/token?grant_type=refresh_token",
        body={"refresh_token": rt},
    )
    if status != 200 or not isinstance(data, dict) or not data.get("access_token"):
        _clear_auth_cookies(response)
        raise HTTPException(status_code=401, detail="Session expired.")
    access = data["access_token"]
    refresh = data.get("refresh_token") or rt
    user = data.get("user") or {}
    _set_auth_cookies(response, request, access, refresh, int(data.get("expires_in", 3600)))
    return dict(
        ok=True,
        user=dict(id=user.get("id"), email=user.get("email")),
        access_token=access,
    )


@app.post("/api/logout")
def logout(request: Request, response: Response):
    tok = _extract_token(request)
    if tok:
        try:
            _sb_request("POST", "/auth/v1/logout", token=tok)
        except HTTPException:
            pass
    _clear_auth_cookies(response)
    return dict(ok=True)


@app.get("/api/me")
def me(session: dict[str, Any] = Depends(require_session)):
    return dict(authenticated=True, user=dict(id=session["id"], email=session["email"]))


# ---- Supabase Products CRUD (RLS enforced with user JWT) ----
@app.get("/api/products")
def list_products(session: dict[str, Any] = Depends(require_session)):
    raw = _fetch_db_products(session["token"])
    items = [_normalize_product(r) for r in raw]
    return dict(products=items, count=len(items), stats=_compute_inventory_stats(items))


@app.post("/api/products", status_code=201)
def create_product(body: ProductCreate, session: dict[str, Any] = Depends(require_session)):
    cost = body.cost if body.cost is not None else round(body.price * 0.78, 2)
    margin = body.margin if body.margin is not None else round(max(0.0, body.price - cost), 2)
    price = body.price if body.price > 0 else round(cost + margin, 2)
    payload = dict(
        name=body.name.strip(),
        sku=body.sku.strip(),
        category=body.category.strip(),
        supplier=body.supplier.strip(),
        lead_days=body.lead_days,
        quantity=body.quantity,
        price=round(price, 2),
        cost=round(cost, 2),
        margin=round(margin, 2),
        volume=round(body.volume, 2),
    )
    status, data = _sb_request(
        "POST",
        "/rest/v1/products",
        token=session["token"],
        body=payload,
        headers={"Prefer": "return=representation"},
    )
    if status == 409 or (isinstance(data, dict) and data.get("code") == "23505"):
        raise HTTPException(status_code=409, detail="A product with this SKU already exists.")
    if status not in (200, 201) or not isinstance(data, list) or not data:
        raise HTTPException(status_code=status if 400 <= status < 500 else 502,
                            detail=_sb_err_msg(data, "Failed to create product."))
    return _normalize_product(data[0])


@app.put("/api/products/{product_id}")
def update_product(product_id: int, body: ProductUpdate, session: dict[str, Any] = Depends(require_session)):
    patch = {k: v for k, v in body.model_dump(exclude_unset=True).items()}
    if not patch:
        raise HTTPException(status_code=400, detail="No fields provided to update.")
    for k in ("name", "sku", "category", "supplier"):
        if k in patch and isinstance(patch[k], str):
            patch[k] = patch[k].strip()
    if "price" in patch and "cost" in patch and "margin" not in patch:
        patch["margin"] = round(max(0.0, float(patch["price"]) - float(patch["cost"])), 2)
    status, data = _sb_request(
        "PATCH",
        f"/rest/v1/products?id=eq.{product_id}",
        token=session["token"],
        body=patch,
        headers={"Prefer": "return=representation"},
    )
    if status == 409 or (isinstance(data, dict) and data.get("code") == "23505"):
        raise HTTPException(status_code=409, detail="Another product already uses that SKU.")
    if status != 200 or not isinstance(data, list):
        raise HTTPException(status_code=status if 400 <= status < 500 else 502,
                            detail=_sb_err_msg(data, "Failed to update product."))
    if not data:
        raise HTTPException(status_code=404, detail="Product not found or not permitted by RLS.")
    return _normalize_product(data[0])


@app.delete("/api/products/{product_id}")
def delete_product(product_id: int, session: dict[str, Any] = Depends(require_session)):
    status, data = _sb_request(
        "DELETE",
        f"/rest/v1/products?id=eq.{product_id}",
        token=session["token"],
        headers={"Prefer": "return=representation"},
    )
    if status != 200 or not isinstance(data, list):
        raise HTTPException(status_code=status if 400 <= status < 500 else 502,
                            detail=_sb_err_msg(data, "Failed to delete product."))
    if not data:
        raise HTTPException(status_code=404, detail="Product not found or not permitted by RLS.")
    return dict(ok=True, deleted=_normalize_product(data[0]))


# ---- Supabase Saved Scenarios CRUD (User-owned via auth.uid() RLS) ----
@app.get("/api/scenarios")
def list_scenarios(session: dict[str, Any] = Depends(require_session)):
    status, data = _sb_request(
        "GET",
        "/rest/v1/saved_scenarios?select=*&order=created_at.desc",
        token=session["token"],
    )
    if status != 200 or not isinstance(data, list):
        raise HTTPException(status_code=status if 400 <= status < 500 else 502,
                            detail=_sb_err_msg(data, "Failed to load saved scenarios."))
    return dict(scenarios=data)


@app.post("/api/scenarios", status_code=201)
def create_scenario(body: ScenarioCreate, session: dict[str, Any] = Depends(require_session)):
    payload = body.model_dump()
    payload["user_id"] = session["id"]
    status, data = _sb_request(
        "POST",
        "/rest/v1/saved_scenarios",
        token=session["token"],
        body=payload,
        headers={"Prefer": "return=representation"},
    )
    if status not in (200, 201) or not isinstance(data, list) or not data:
        raise HTTPException(status_code=status if 400 <= status < 500 else 502,
                            detail=_sb_err_msg(data, "Failed to save scenario."))
    return data[0]


@app.delete("/api/scenarios/{scenario_id}")
def delete_scenario(scenario_id: int, session: dict[str, Any] = Depends(require_session)):
    status, data = _sb_request(
        "DELETE",
        f"/rest/v1/saved_scenarios?id=eq.{scenario_id}",
        token=session["token"],
        headers={"Prefer": "return=representation"},
    )
    if status != 200 or not isinstance(data, list):
        raise HTTPException(status_code=status if 400 <= status < 500 else 502,
                            detail=_sb_err_msg(data, "Failed to delete scenario."))
    return dict(ok=True, count=len(data))


# ---- Live MILP Optimization driven by real Supabase products ----
@app.post("/api/optimize")
def optimize(p: Params, session: dict[str, Any] = Depends(require_session)):
    raw = _fetch_db_products(session["token"])
    items = [_normalize_product(r) for r in raw]
    inv_stats = _compute_inventory_stats(items)

    if not items:
        empty_score = dict(spend=0, units=0, fill_rate=0.0, lost_profit=0)
        return dict(
            rows=[],
            metrics=METRICS,
            optimized=empty_score,
            traditional=empty_score,
            backtest=dict(optimized=empty_score, traditional=empty_score),
            inventory_stats=inv_stats,
            data_source="supabase",
        )

    m = len(items)
    costs = np.array([x["cost"] for x in items], dtype=float)
    margins = np.array([x["margin"] for x in items], dtype=float)
    vols = np.array([x["volume"] for x in items], dtype=float)
    stocks = np.array([x["quantity"] for x in items], dtype=float)
    base_leads = np.array([x["lead_days"] for x in items], dtype=int)

    fc = np.zeros((m, H), dtype=float)
    sig = np.zeros(m, dtype=float)
    fc_src: list[str] = []
    for i, x in enumerate(items):
        pid = x["pid"]
        if pid is not None and 0 <= pid < N:
            fc[i] = FUT[pid]
            sig[i] = SIGMA[pid]
            fc_src.append("ml_model")
        else:
            ck = x["category"].lower()
            fc[i] = _CAT_FUT.get(ck, _GLOBAL_FUT)
            sig[i] = _CAT_SIGMA.get(ck, _GLOBAL_SIGMA)
            fc_src.append("category_avg")

    q, L, D, SS, total = _solve_plan(fc, sig, costs, margins, vols, stocks, base_leads, p)
    base = _traditional(total, costs, vols, stocks, p)
    f = 1 + p.demand_change / 100

    rows = []
    for i, x in enumerate(items):
        month = float(fc[i].sum() * f)
        lead_dem = float(fc[i, : min(H, int(L[i]))].sum() * f)
        risk = (
            "Stockout" if x["quantity"] < lead_dem else
            "Reorder" if total[i] > 0 else
            "Overstock" if x["quantity"] > month + SS[i] else "Healthy"
        )
        rows.append(dict(
            id=x["id"],
            sku=x["sku"],
            name=x["name"],
            category=x["category"],
            supplier=x["supplier"],
            lead=int(L[i]),
            stock=int(x["quantity"]),
            price=x["price"],
            unit_cost=x["cost"],
            margin=x["margin"],
            volume=x["volume"],
            week=round(float(fc[i, :7].sum() * f)),
            safety=round(float(SS[i])),
            reorder_point=round(lead_dem + float(SS[i])),
            need=int(total[i]),
            order=int(q[i]),
            cost=int(round(float(q[i]) * x["cost"])),
            risk=risk,
            forecast_source=fc_src[i],
            forecast=[round(float(v * f), 1) for v in fc[i]],
        ))

    # Backtest on SKUs linked to the historical demand corpus (pid 0..99)
    bt_idx = [i for i, x in enumerate(items) if x["pid"] is not None and 0 <= x["pid"] < N]
    if bt_idx:
        bt_pids = [items[i]["pid"] for i in bt_idx]
        bt_costs = costs[bt_idx]
        bt_margins = margins[bt_idx]
        bt_vols = vols[bt_idx]
        bt_stocks = stocks[bt_idx]
        bt_leads = base_leads[bt_idx]
        bt_sig = sig[bt_idx]
        hq, hL, _, _, _ = _solve_plan(HOLD[bt_pids], bt_sig, bt_costs, bt_margins, bt_vols, bt_stocks, bt_leads, p)
        _, _, _, _, ntot = _solve_plan(NAIVE[bt_pids], bt_sig, bt_costs, bt_margins, bt_vols, bt_stocks, bt_leads, p)
        actual = np.array([ACT[pid, : min(H, int(hL[j]) + REVIEW)].sum() for j, pid in enumerate(bt_pids)]) * f
        bt_opt = _score(hq, actual, bt_stocks, bt_costs, bt_margins)
        bt_trad = _score(_traditional(ntot, bt_costs, bt_vols, bt_stocks, p), actual, bt_stocks, bt_costs, bt_margins)
    else:
        bt_opt = dict(spend=0, units=0, fill_rate=0.0, lost_profit=0)
        bt_trad = dict(spend=0, units=0, fill_rate=0.0, lost_profit=0)

    return dict(
        rows=rows,
        metrics=METRICS,
        optimized=_score(q, D, stocks, costs, margins),
        traditional=_score(base, D, stocks, costs, margins),
        backtest=dict(optimized=bt_opt, traditional=bt_trad),
        inventory_stats=inv_stats,
        data_source="supabase",
    )
