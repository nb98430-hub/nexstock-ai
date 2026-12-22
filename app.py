"""NEXSTOCK AI: demand forecasting + constrained replenishment (IGNITE 2026 PS3)."""
from pathlib import Path
from statistics import NormalDist
import base64, hashlib, hmac, json, os, time
import numpy as np, pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.ensemble import HistGradientBoostingRegressor
from ortools.linear_solver import pywraplp

AUTH_USER = os.environ.get("NEXSTOCK_USER", "admin")
AUTH_PASS = os.environ.get("NEXSTOCK_PASSWORD", "nexstock2026")
_SECRET = os.environ.get("NEXSTOCK_SECRET") or hashlib.sha256(
    f"{AUTH_USER}:{AUTH_PASS}:nexstock-2026".encode()
).hexdigest()
SESSION_COOKIE = "nexstock_session"
SESSION_TTL = 86400

def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()

def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))

def make_token(username: str) -> str:
    payload = _b64e(json.dumps({"u": username, "exp": int(time.time()) + SESSION_TTL}).encode())
    sig = _b64e(hmac.new(_SECRET.encode(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"

def verify_token(token: str | None) -> str | None:
    if not token or "." not in token:
        return None
    try:
        payload, sig = token.split(".", 1)
        expected = _b64e(hmac.new(_SECRET.encode(), payload.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected):
            return None
        data = json.loads(_b64d(payload))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        return str(data.get("u"))
    except Exception:
        return None

def require_auth(request: Request) -> str:
    tok = request.cookies.get(SESSION_COOKIE)
    if not tok:
        auth_h = request.headers.get("authorization", "")
        if auth_h.lower().startswith("bearer "):
            tok = auth_h[7:].strip()
    user = verify_token(tok)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user

class LoginBody(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=1, max_length=200)

ROOT = Path(__file__).parent
H, DAYS, N, REVIEW = 28, 730, 100, 7   # horizon, history, products, review days
FEATS = ["pid", "dow", "doy", "t", "promo", "lag7", "lag28"]

def make_data():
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
        prods.append(dict(pid=i, name=f"{cats[i%5]} item {i+1:03}", supplier=sup, lead=lead,
            cost=cost, margin=round(cost*r.uniform(.12,.4),1), volume=round(r.uniform(.5,4),2),
            stock=int(base*r.uniform(1,35))))
        promo = (r.random(DAYS+H) < .08).astype(int)   # future values = planned promotions
        mean = base*(1+.3*np.sin(2*np.pi*t/365+phase))*np.where(dates.dayofweek>=5,1.3,1)*(1+.6*promo)
        sales = r.poisson(mean).astype(float); sales[DAYS:] = np.nan
        rows.append(pd.DataFrame(dict(pid=i, date=dates, t=t, promo=promo, sales=sales)))
    return pd.DataFrame(prods), pd.concat(rows, ignore_index=True)

P, S = make_data()
try:
    (ROOT/"data").mkdir(exist_ok=True)
    P.to_csv(ROOT/"data/products.csv", index=False)
    S.to_csv(ROOT/"data/sales.csv", index=False)
except OSError:
    pass  # read-only filesystem on serverless platforms (e.g. Vercel)
g = S.groupby("pid").sales
S["dow"], S["doy"] = S.date.dt.dayofweek, S.date.dt.dayofyear
for w in (7, 28):   # shifted by H so no future sales leak into features
    S[f"lag{w}"] = g.transform(lambda s: s.shift(H).rolling(w).mean())

def fit_predict(cut):
    train = S[(S.t < cut) & S.lag28.notna()]
    test = S[(S.t >= cut) & (S.t < cut+H)]
    m = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=.06, random_state=0)
    m.fit(train[FEATS], train.sales)
    return test, m.predict(test[FEATS]).reshape(N, H)

test, HOLD = fit_predict(DAYS-H)
ACT = test.sales.to_numpy().reshape(N, H)
NAIVE = S[(S.t >= DAYS-2*H) & (S.t < DAYS-H)].sales.to_numpy().reshape(N, H)
SIGMA = (ACT-HOLD).std(axis=1)
_, FUT = fit_predict(DAYS)

def err(f):
    nz = ACT > 0
    return dict(wape=round(float(np.abs(ACT-f).sum()/ACT.sum()*100),2),
                mape=round(float((np.abs(ACT-f)[nz]/ACT[nz]).mean()*100),2),
                rmse=round(float(np.sqrt(((ACT-f)**2).mean())),2))
METRICS = dict(model=err(HOLD), seasonal_naive=err(NAIVE))

class Params(BaseModel):
    budget: float = Field(500000, ge=0)
    capacity: float = Field(91000, ge=0)
    service: float = Field(95, ge=50, le=99.9)
    lead_change: int = Field(0, ge=-2, le=7)
    demand_change: float = Field(0, ge=-50, le=100)

def plan(fc, p):
    """Return order units per product (MILP), plus lead time, demand and safety stock."""
    z = NormalDist().inv_cdf(p.service/100)
    L = np.maximum(1, P.lead.to_numpy()+p.lead_change)
    fc = fc*(1+p.demand_change/100)
    D = np.array([fc[i,:L[i]+REVIEW].sum() for i in range(N)])
    SS = z*SIGMA*np.sqrt(L+REVIEW)
    core = np.ceil(np.maximum(0, D-P.stock)).astype(int)
    total = np.ceil(np.maximum(0, D+SS-P.stock)).astype(int)
    free = max(0, p.capacity-float((P.stock*P.volume).sum()))
    s = pywraplp.Solver.CreateSolver("SCIP"); s.SetTimeLimit(3000)
    a = [s.IntVar(0, int(c), f"a{i}") for i,c in enumerate(core)]           # expected demand
    b = [s.IntVar(0, int(t-c), f"b{i}") for i,(t,c) in enumerate(zip(total,core))]  # safety
    s.Add(sum(float(P.cost[i])*(a[i]+b[i]) for i in range(N)) <= p.budget)
    s.Add(sum(float(P.volume[i])*(a[i]+b[i]) for i in range(N)) <= free)
    s.Maximize(sum(float(P.margin[i])*(a[i]+.3*b[i]) for i in range(N)))
    if s.Solve() not in (s.OPTIMAL, s.FEASIBLE): raise RuntimeError("solver failed")
    q = np.array([round(a[i].solution_value()+b[i].solution_value()) for i in range(N)])
    return q, L, D, SS, total

def traditional(total, p):
    """Baseline: fill each product's need in list order until money or space runs out."""
    q = np.zeros(N, int); money = p.budget
    space = max(0, p.capacity-float((P.stock*P.volume).sum()))
    for i in range(N):
        q[i] = max(0, min(total[i], int(money//P.cost[i]), int(space//P.volume[i])))
        money -= q[i]*P.cost[i]; space -= q[i]*P.volume[i]
    return q

def score(q, demand):
    have = P.stock.to_numpy()+q
    sold = np.minimum(have, demand)
    return dict(spend=int((q*P.cost).sum()), units=int(q.sum()),
                fill_rate=round(float(sold.sum()/demand.sum()*100),2),
                lost_profit=int(((demand-sold)*P.margin).sum()))

app = FastAPI(title="NEXSTOCK AI")

@app.get("/")
def home(): return FileResponse(ROOT/"static/index.html")

@app.post("/api/login")
def login(body: LoginBody, request: Request, response: Response):
    u_ok = hmac.compare_digest(body.username.strip(), AUTH_USER)
    p_ok = hmac.compare_digest(body.password, AUTH_PASS)
    if not (u_ok and p_ok):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = make_token(AUTH_USER)
    is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(
        SESSION_COOKIE, token, max_age=SESSION_TTL,
        httponly=True, samesite="lax", secure=is_https, path="/"
    )
    return dict(ok=True, user=AUTH_USER, token=token)

@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie(SESSION_COOKIE, path="/")
    return dict(ok=True)

@app.get("/api/me")
def me(user: str = Depends(require_auth)):
    return dict(authenticated=True, user=user)

@app.post("/api/optimize")
def optimize(p: Params, user: str = Depends(require_auth)):
    q, L, D, SS, total = plan(FUT, p)
    base = traditional(total, p)
    f = 1+p.demand_change/100
    rows = []
    for i, x in P.iterrows():
        month = FUT[i].sum()*f
        risk = ("Stockout" if x.stock < FUT[i,:L[i]].sum()*f else
                "Reorder" if total[i] > 0 else
                "Overstock" if x.stock > month+SS[i] else "Healthy")
        rows.append(dict(name=x["name"], supplier=x.supplier, lead=int(L[i]), stock=int(x.stock),
            week=round(float(FUT[i,:7].sum()*f)), safety=round(float(SS[i])),
            reorder_point=round(float(FUT[i,:L[i]].sum()*f+SS[i])), need=int(total[i]),
            order=int(q[i]), cost=int(q[i]*x.cost), risk=risk,
            forecast=[round(float(v*f),1) for v in FUT[i]]))
    # Backtest: plan from data before the holdout, score against what actually sold.
    hq, hL, _, _, htot = plan(HOLD, p)
    nq, _, _, _, ntot = plan(NAIVE, p)
    actual = np.array([ACT[i,:hL[i]+REVIEW].sum() for i in range(N)])*f
    return dict(rows=rows, metrics=METRICS,
        optimized=score(q, D), traditional=score(base, D),
        backtest=dict(optimized=score(hq, actual), traditional=score(traditional(ntot,p), actual)))
