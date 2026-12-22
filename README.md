# NEXSTOCK AI (IGNITE 2026, PS3)
Run: `./run.sh` (Windows: `run.bat`), then open http://localhost:8000. Python 3.10+.

## Architecture
static/index.html -> FastAPI (app.py) -> forecast model + OR-Tools optimizer. Data is in data/ (generated, seed 42).

## Method
- Forecast: gradient boosting (Poisson loss), features: product, weekday, season, trend, promotion, lagged sales. Last 28 days held out.
- Safety stock = z(service) * holdout error std * sqrt(lead + 7). Need = demand over (lead + 7) + safety - stock.
- Optimizer: integer program maximizing margin covered (safety units weighted 0.3), within budget and free space.
- Baseline: fills needs in product-list order. Backtest scores plans against actual holdout sales.

## Limitations and next steps
Synthetic data; one supplier per product; no open purchase orders, expiry or holding cost; simplified one-cycle backtest;
safety-stock error estimate uses the same holdout as the reported accuracy. Next: CSV upload, real data (M5), PostgreSQL.
