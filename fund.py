#!/usr/bin/env python3
"""
Biotech Quant Fund - v1
=======================
A quant screen for biotech stocks that blends:
  - momentum      (stocks that have been going up keep going up, on average)
  - low volatility (calmer stocks get a small boost)
  - value         (net cash vs market cap, and sales vs enterprise value)
  - cash runway   (years of cash left before the company must raise money)
plus a catalyst calendar (FDA dates, trial readouts) that caps position size
before binary events.

Commands
--------
  python fund.py screen               # rank the universe, propose a portfolio
  python fund.py backtest             # test the price-based strategy on history
  python fund.py events               # how stocks moved around past catalysts
  python fund.py paper                # PREVIEW paper trades (no changes made)
  python fund.py paper --approve      # execute the paper trades you reviewed
  python fund.py status               # paper portfolio value and P&L vs XBI
  python fund.py dashboard            # write docs/index.html (phone dashboard)

Add --demo to any command to run on fake data (no internet needed).

Paper trading only. Nothing here places real orders. Not financial advice.
"""
import argparse
import datetime as dt
import json
import math
import os
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
UNIVERSE = [
    # large / profitable
    "VRTX", "REGN", "AMGN", "GILD", "BIIB", "ALNY", "INCY", "EXEL", "NBIX",
    "BMRN", "UTHR", "HALO", "ARGX", "ASND",
    # mid / growth
    "MRNA", "BNTX", "IONS", "SRPT", "INSM", "ACAD", "ARWR", "PTCT", "RARE",
    "MDGL", "CYTK", "KRYS", "AXSM", "BBIO", "TGTX", "RYTM", "CRNX", "PCVX",
    "LEGN", "NUVL", "RVMD", "ROIV", "IMVT",
    # small / higher risk
    "CRSP", "BEAM", "NTLA", "VKTX", "APLS", "IOVA", "RCKT", "VERA", "XENE",
    "DNLI",
]
BENCHMARK = "XBI"  # S&P Biotech ETF

CONFIG = {
    "max_positions": 15,
    "max_weight": 0.08,              # no stock above 8% of the fund
    "catalyst_max_weight": 0.04,     # 4% cap if a binary event is coming
    "catalyst_window_days": 90,      # "coming" = within this many days
    "require_positive_momentum": True,  # hold cash instead of falling knives
    "min_price": 5.0,
    "min_dollar_volume": 5e6,        # avg daily $ traded (liquidity filter)
    "lookback": 126,                 # ~6 months of trading days
    "skip_recent": 21,               # ignore the last month (reversal noise)
    "vol_window": 63,                # ~3 months for volatility
    "rebalance_every": 21,           # ~monthly
    "cost_bps": 10,                  # trading cost per $ traded (0.10%)
    "min_trade_pct": 0.005,          # skip paper trades under 0.5% of the fund
    "start_capital": 100_000,
    # factor weights for the live screen (must sum to 1)
    "weights": {"momentum": 0.35, "low_vol": 0.15, "value": 0.30, "runway": 0.20},
}

CATALYST_FILE = "catalysts.csv"


# ---------------------------------------------------------------- data
def _yf():
    try:
        import yfinance as yf
        return yf
    except ImportError:
        sys.exit("yfinance is missing. Run:  pip install yfinance pandas numpy matplotlib")


def load_prices(tickers, years, demo=False):
    """Daily adjusted close and volume, one column per ticker."""
    if demo:
        return demo_prices(tickers, years)
    yf = _yf()
    start = (dt.date.today() - dt.timedelta(days=int(365.25 * years) + 30)).isoformat()
    print(f"Downloading {len(tickers)} tickers since {start} ...")
    df = yf.download(sorted(set(tickers)), start=start, auto_adjust=True,
                     progress=False, threads=True)
    close, volume = df["Close"], df["Volume"]
    missing = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
    if missing:
        print(f"  no data for: {', '.join(missing)} (skipped)")
    keep = [c for c in close.columns if c not in missing]
    return close[keep].dropna(how="all"), volume[keep]


def load_fundamentals(tickers, demo=False):
    """Market cap, cash, debt, revenue, free cash flow from Yahoo (latest only)."""
    if demo:
        return demo_fundamentals(tickers)
    yf = _yf()
    rows = []
    for i, t in enumerate(tickers, 1):
        print(f"\r  fundamentals {i}/{len(tickers)} {t:<6}", end="", flush=True)
        try:
            info = yf.Ticker(t).info
        except Exception:
            info = {}
        rows.append({
            "ticker": t,
            "mcap": info.get("marketCap"),
            "cash": info.get("totalCash"),
            "debt": info.get("totalDebt") or 0,
            "revenue": info.get("totalRevenue") or 0,
            "fcf": info.get("freeCashflow"),
        })
    print()
    return pd.DataFrame(rows).set_index("ticker").astype(float)


def load_catalysts(path=CATALYST_FILE, demo=False, tickers=None, dates=None):
    """CSV with columns: ticker,date,event. Lines starting with # are ignored."""
    if demo:
        return demo_catalysts(tickers, dates)
    empty = pd.DataFrame({"ticker": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                          "event": pd.Series(dtype=str)})
    if not os.path.exists(path):
        return empty
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    if df.empty:
        return empty
    df["ticker"] = df["ticker"].str.upper().str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date"])


# ---------------------------------------------------------------- demo data
def demo_prices(tickers, years):
    rng = np.random.default_rng(7)
    n = int(252 * years)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    market = rng.normal(0.0003, 0.015, n)
    close, vol = {}, {}
    for t in tickers:
        beta = 0.6 if t == BENCHMARK else rng.uniform(0.6, 1.4)
        idio = 0.0 if t == BENCHMARK else rng.uniform(0.01, 0.035)
        drift = rng.normal(0.0002, 0.0004)
        r = beta * market + rng.normal(drift, idio, n)
        if t != BENCHMARK:  # occasional binary-event jumps
            jumps = rng.random(n) < 0.004
            r[jumps] += rng.choice([-0.5, -0.3, 0.3, 0.6], jumps.sum())
        p = 50 * np.exp(np.cumsum(np.clip(r, -0.9, 2)))
        close[t] = p
        vol[t] = rng.uniform(2e5, 3e6, n)
    return pd.DataFrame(close, index=idx), pd.DataFrame(vol, index=idx)


def demo_fundamentals(tickers):
    rng = np.random.default_rng(11)
    rows = []
    for t in tickers:
        mcap = rng.uniform(1e9, 1e11)
        rows.append({"ticker": t, "mcap": mcap, "cash": mcap * rng.uniform(0.05, 0.7),
                     "debt": mcap * rng.uniform(0, 0.2),
                     "revenue": mcap * rng.choice([0, 0, rng.uniform(0.05, 0.4)]),
                     "fcf": mcap * rng.uniform(-0.15, 0.08)})
    return pd.DataFrame(rows).set_index("ticker")


def demo_catalysts(tickers, dates):
    rng = np.random.default_rng(3)
    rows = []
    for t in tickers or []:
        for d in rng.choice(dates[130:], 2, replace=False):
            rows.append({"ticker": t, "date": pd.Timestamp(d), "event": "Demo readout"})
        if rng.random() < 0.3:
            rows.append({"ticker": t, "date": pd.Timestamp.today() + pd.Timedelta(days=int(rng.integers(5, 80))),
                         "event": "Demo PDUFA"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- signals
def price_signals(close, volume, cfg):
    """Momentum, volatility and liquidity as of the last row of `close`."""
    L, S, V = cfg["lookback"], cfg["skip_recent"], cfg["vol_window"]
    if len(close) < L + 1:
        return pd.DataFrame()
    mom = close.iloc[-1 - S] / close.iloc[-1 - L] - 1
    vol = close.pct_change(fill_method=None).iloc[-V:].std() * math.sqrt(252)
    dollar_vol = (close.iloc[-21:] * volume.reindex(close.index).iloc[-21:]).mean()
    sig = pd.DataFrame({"price": close.iloc[-1], "momentum": mom, "volatility": vol,
                        "dollar_volume": dollar_vol})
    ok = (sig["price"] >= cfg["min_price"]) & (sig["dollar_volume"] >= cfg["min_dollar_volume"])
    return sig[ok].dropna(subset=["momentum", "volatility"])


def value_signals(fund):
    f = fund.copy()
    f["net_cash_to_mcap"] = (f["cash"] - f["debt"]) / f["mcap"]
    ev = (f["mcap"] - f["cash"] + f["debt"]).clip(lower=0.05 * f["mcap"])
    f["sales_to_ev"] = f["revenue"] / ev
    burn = (-f["fcf"]).where(f["fcf"] < 0)
    runway = (f["cash"] / burn).where(burn.notna(), 10.0)          # profitable -> 10y+
    f["runway_years"] = runway.where(f["fcf"].notna() & f["cash"].notna()).clip(upper=10)
    return f[["net_cash_to_mcap", "sales_to_ev", "runway_years"]]


def rank(s):
    """Percentile rank 0..1, missing = neutral 0.5."""
    return s.rank(pct=True).fillna(0.5)


def cap_weights(raw, caps):
    """Normalise to 1, enforce per-name caps, push excess to uncapped names.
    If everything is capped the remainder stays in cash."""
    w = raw / raw.sum()
    for _ in range(100):
        over = w > caps + 1e-12
        if not over.any():
            break
        excess = (w[over] - caps[over]).sum()
        w[over] = caps[over]
        free = w < caps - 1e-12
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w


def build_portfolio(scored, cfg, catalyst_flag=None):
    """Top-N by score, inverse-volatility weights, capped."""
    pool = scored
    if cfg["require_positive_momentum"]:
        pool = pool[pool["momentum"] > 0]
    top = pool.sort_values("score", ascending=False).head(cfg["max_positions"])
    if top.empty:
        return pd.Series(dtype=float)
    caps = pd.Series(cfg["max_weight"], index=top.index)
    if catalyst_flag is not None:
        flagged = catalyst_flag.reindex(top.index).fillna(False).astype(bool)
        caps[flagged] = cfg["catalyst_max_weight"]
    return cap_weights(1 / top["volatility"], caps)


# ---------------------------------------------------------------- screen
def screen(args, cfg=CONFIG, quiet=False):
    tickers = UNIVERSE + [BENCHMARK]
    close, volume = load_prices(tickers, 1.5, args.demo)
    names = [t for t in close.columns if t != BENCHMARK]
    sig = price_signals(close[names], volume[names], cfg)
    val = value_signals(load_fundamentals(list(sig.index), args.demo))
    df = sig.join(val)

    cats = load_catalysts(demo=args.demo, tickers=names, dates=close.index)
    today = pd.Timestamp.today().normalize()
    upcoming = cats[(cats["date"] >= today) &
                    (cats["date"] <= today + pd.Timedelta(days=cfg["catalyst_window_days"]))]
    nxt = upcoming.sort_values("date").groupby("ticker").first()
    df["next_catalyst"] = nxt["date"].dt.strftime("%Y-%m-%d").reindex(df.index)
    df["catalyst_event"] = nxt["event"].reindex(df.index)

    w = cfg["weights"]
    value_rank = (rank(df["net_cash_to_mcap"]) + rank(df["sales_to_ev"])) / 2
    df["score"] = (w["momentum"] * rank(df["momentum"]) + w["low_vol"] * rank(-df["volatility"])
                   + w["value"] * value_rank + w["runway"] * rank(df["runway_years"]))
    target = build_portfolio(df, cfg, df["next_catalyst"].notna())
    df["target_weight"] = target.reindex(df.index).fillna(0)
    df = df.sort_values("score", ascending=False)

    if not quiet:
        show = df[["price", "momentum", "volatility", "net_cash_to_mcap", "runway_years",
                   "next_catalyst", "score", "target_weight"]].copy()
        print(f"\nBIOTECH SCREEN  {today.date()}  ({len(df)} stocks passed filters)\n")
        print(show.to_string(formatters={
            "price": "{:,.2f}".format, "momentum": "{:+.0%}".format,
            "volatility": "{:.0%}".format, "net_cash_to_mcap": "{:+.0%}".format,
            "runway_years": "{:.1f}".format, "score": "{:.2f}".format,
            "target_weight": lambda x: f"{x:.1%}" if x else "-"}, na_rep="-"))
        print(f"\nInvested: {target.sum():.0%}   Cash: {1 - target.sum():.0%}")
        os.makedirs("screens", exist_ok=True)
        out = f"screens/screen_{today.date()}.csv"
        df.to_csv(out)
        print(f"Saved full table to {out}")
    return df, close


# ---------------------------------------------------------------- backtest
def stats(r):
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = len(r) / 252
    dd = (eq / eq.cummax() - 1).min()
    sd = r.std() * math.sqrt(252)
    return {"Total return": eq.iloc[-1] - 1,
            "CAGR": eq.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
            "Volatility": sd,
            "Sharpe (rf=0)": r.mean() * 252 / sd if sd else np.nan,
            "Max drawdown": dd}


def backtest(args, cfg=CONFIG):
    tickers = UNIVERSE + [BENCHMARK]
    close, volume = load_prices(tickers, args.years, args.demo)
    names = [t for t in close.columns if t != BENCHMARK]
    px, vlm = close[names], volume[names]
    rets = px.pct_change(fill_method=None)
    # price-only score: momentum + low vol, renormalised
    wm, wv = cfg["weights"]["momentum"], cfg["weights"]["low_vol"]
    wm, wv = wm / (wm + wv), wv / (wm + wv)

    start = cfg["lookback"] + 5
    rebal = list(range(start, len(px) - 1, cfg["rebalance_every"]))
    held = pd.Series(0.0, index=names)
    pieces, turnovers = [], []
    for k, i in enumerate(rebal):
        sig = price_signals(px.iloc[:i + 1], vlm.iloc[:i + 1], cfg)
        if not sig.empty:
            sig["score"] = wm * rank(sig["momentum"]) + wv * rank(-sig["volatility"])
        target = build_portfolio(sig, cfg) if not sig.empty else pd.Series(dtype=float)
        tgt = target.reindex(names).fillna(0)
        turnover = (tgt - held).abs().sum()
        turnovers.append(turnover)
        end = rebal[k + 1] if k + 1 < len(rebal) else len(px) - 1
        period = rets.iloc[i + 1:end + 1][target.index].fillna(0)
        growth = (1 + period).cumprod()
        value = (growth * target).sum(axis=1) + (1 - target.sum())
        daily = value.pct_change()
        daily.iloc[0] = value.iloc[0] - 1
        daily.iloc[0] -= turnover * cfg["cost_bps"] / 1e4
        pieces.append(daily)
        held = ((growth.iloc[-1] * target) / value.iloc[-1]).reindex(names).fillna(0) \
            if len(target) else pd.Series(0.0, index=names)

    strat = pd.concat(pieces)
    bench = close[BENCHMARK].pct_change(fill_method=None).reindex(strat.index)
    eqw = rets.reindex(strat.index).mean(axis=1)
    table = pd.DataFrame({"Strategy": stats(strat), "XBI": stats(bench),
                          "Equal-weight universe": stats(eqw)})
    print(f"\nBACKTEST  {strat.index[0].date()} -> {strat.index[-1].date()}  "
          f"(monthly rebalance, {cfg['cost_bps']} bps costs)\n")
    shown = table.copy().astype(object)
    for row in shown.index:
        fmt = "{:.2f}" if row.startswith("Sharpe") else "{:+.1%}"
        shown.loc[row] = [fmt.format(x) for x in table.loc[row]]
    print(shown.to_string())
    print(f"\nAvg monthly turnover: {np.mean(turnovers):.0%}")
    print("\nCaveats:\n"
          " - Only the price factors (momentum, low vol) are tested. Free data has no\n"
          "   point-in-time fundamentals, so testing the value factor would cheat.\n"
          " - Survivorship bias: the universe is today's survivors, which flatters\n"
          "   results. Real out-of-sample performance will likely be worse.")

    curves = pd.DataFrame({"Strategy": (1 + strat).cumprod(), "XBI": (1 + bench.fillna(0)).cumprod(),
                           "Equal-weight": (1 + eqw.fillna(0)).cumprod()})
    curves.to_csv("backtest_equity.csv")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = curves.plot(figsize=(9, 5), title="Growth of $1")
        ax.set_ylabel("$")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("backtest.png", dpi=120)
        print("Saved backtest.png and backtest_equity.csv")
    except ImportError:
        print("Saved backtest_equity.csv")
    return table


# ---------------------------------------------------------------- event study
def events(args):
    tickers = UNIVERSE + [BENCHMARK]
    close, _ = load_prices(tickers, args.years, args.demo)
    cats = load_catalysts(demo=args.demo, tickers=[c for c in close.columns if c != BENCHMARK],
                          dates=close.index)
    rows = []
    for _, c in cats.iterrows():
        if c["ticker"] not in close.columns:
            continue
        s, b = close[c["ticker"]].dropna(), close[BENCHMARK]
        pos = s.index.searchsorted(c["date"])
        if pos < 5 or pos + 5 >= len(s):
            continue
        before, after = s.index[pos - 5], s.index[pos + 5]
        r = s[after] / s[before] - 1
        rb = b.get(after, np.nan) / b.get(before, np.nan) - 1
        rows.append({"ticker": c["ticker"], "date": c["date"].date(), "event": c["event"],
                     "return": r, "vs_XBI": r - rb})
    if not rows:
        print("No past catalysts with price data. Add past events to catalysts.csv first.")
        return
    df = pd.DataFrame(rows)
    print(f"\nCATALYST EVENT STUDY  ({len(df)} events, 5 days before -> 5 days after)\n")
    print(f"  Average move vs XBI : {df['vs_XBI'].mean():+.1%}")
    print(f"  Median move vs XBI  : {df['vs_XBI'].median():+.1%}")
    print(f"  Moves bigger than +/-30%: {(df['return'].abs() > 0.3).mean():.0%} of events")
    print(f"  Worst: {df['return'].min():+.0%}   Best: {df['return'].max():+.0%}\n")
    print(df.sort_values("date").tail(20).to_string(
        index=False, formatters={"return": "{:+.1%}".format, "vs_XBI": "{:+.1%}".format}))


# ---------------------------------------------------------------- paper trading
def ledger_path(demo):
    return "paper_ledger_demo.json" if demo else "paper_ledger.json"


def load_ledger(demo):
    p = ledger_path(demo)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def save_ledger(ledger, demo):
    with open(ledger_path(demo), "w") as f:
        json.dump(ledger, f, indent=2)


def portfolio_value(ledger, prices):
    return ledger["cash"] + sum(sh * prices.get(t, 0) for t, sh in ledger["positions"].items())


def new_ledger(prices, cfg):
    return {"start_date": str(dt.date.today()), "start_capital": cfg["start_capital"],
            "cash": float(cfg["start_capital"]), "positions": {},
            "bench_start": float(prices[BENCHMARK]), "history": []}


def plan_orders(df, prices, ledger, cfg):
    """Trades needed to move the paper portfolio to the screen's targets."""
    value = portfolio_value(ledger, prices)
    target_w = df["target_weight"][df["target_weight"] > 0]
    target_sh = {t: int(value * w // prices[t]) for t, w in target_w.items()}
    orders = []
    for t in sorted(set(target_sh) | set(ledger["positions"])):
        qty = target_sh.get(t, 0) - ledger["positions"].get(t, 0)
        closing = target_sh.get(t, 0) == 0
        if qty and (closing or abs(qty) * prices[t] >= cfg["min_trade_pct"] * value):
            orders.append((t, qty, float(prices[t])))
    return value, orders


def paper(args, cfg=CONFIG):
    df, close = screen(args, cfg)
    prices = close.ffill().iloc[-1]
    ledger = load_ledger(args.demo) or new_ledger(prices, cfg)
    value, orders = plan_orders(df, prices, ledger, cfg)

    print(f"\nPAPER PORTFOLIO VALUE: ${value:,.0f}\n")
    if not orders:
        print("No trades needed. Portfolio already matches the screen.")
        return
    print(f"{'Action':<6}{'Ticker':<8}{'Shares':>8}{'Price':>10}{'Amount':>12}")
    for t, q, p in orders:
        print(f"{'BUY' if q > 0 else 'SELL':<6}{t:<8}{abs(q):>8}{p:>10.2f}{abs(q) * p:>12,.0f}")

    if not args.approve:
        print("\nPREVIEW ONLY. Nothing changed. Review these with your partner,\n"
              "then run again with --approve to execute them on paper.")
        return
    for t, q, p in orders:
        ledger["cash"] -= q * p + abs(q * p) * cfg["cost_bps"] / 1e4
        new = ledger["positions"].get(t, 0) + q
        if new:
            ledger["positions"][t] = new
        else:
            ledger["positions"].pop(t, None)
        ledger["history"].append({"date": str(dt.date.today()), "ticker": t, "qty": q, "price": p})
    save_ledger(ledger, args.demo)
    print(f"\nExecuted {len(orders)} paper trades. Cash left: ${ledger['cash']:,.0f}")


def status(args):
    ledger = load_ledger(args.demo)
    if not ledger:
        sys.exit("No paper portfolio yet. Run:  python fund.py paper --approve")
    tickers = list(dict.fromkeys(UNIVERSE + list(ledger["positions"]) + [BENCHMARK]))
    close, _ = load_prices(tickers, 1.5, args.demo)
    prices = close.ffill().iloc[-1]
    value = portfolio_value(ledger, prices)
    ret = value / ledger["start_capital"] - 1
    bench = prices[BENCHMARK] / ledger["bench_start"] - 1
    print(f"\nPAPER FUND since {ledger['start_date']}")
    print(f"  Value: ${value:,.0f}   Return: {ret:+.1%}   XBI: {bench:+.1%}   "
          f"Edge: {ret - bench:+.1%}\n")
    for t, sh in sorted(ledger["positions"].items()):
        print(f"  {t:<6}{sh:>6} sh  ${sh * prices[t]:>10,.0f}  ({sh * prices[t] / value:.1%})")
    print(f"  {'CASH':<6}{'':>9}${ledger['cash']:>10,.0f}  ({ledger['cash'] / value:.1%})")


# ---------------------------------------------------------------- dashboard
def dashboard(args, cfg=CONFIG):
    """Write docs/index.html: a phone-friendly page with the fund's state."""
    import html
    df, close = screen(args, cfg, quiet=True)
    prices = close.ffill().iloc[-1]
    ledger = load_ledger(args.demo)
    started = ledger is not None
    ledger = ledger or new_ledger(prices, cfg)
    value, orders = plan_orders(df, prices, ledger, cfg)
    ret = value / ledger["start_capital"] - 1
    bench = prices[BENCHMARK] / ledger["bench_start"] - 1
    asof = close.index[-1].strftime("%b %d, %Y")
    e = html.escape

    def pct(x, sign=True):
        return f"{x:+.1%}" if sign else f"{x:.1%}"

    def cls(x):
        return "up" if x > 0 else "down" if x < 0 else ""

    pos_rows = "".join(
        f"<tr><td>{e(t)}</td><td>{sh}</td><td>${sh * prices[t]:,.0f}</td>"
        f"<td>{sh * prices[t] / value:.1%}</td></tr>"
        for t, sh in sorted(ledger["positions"].items(), key=lambda kv: -kv[1] * prices[kv[0]]))
    pos_rows += f"<tr class='muted'><td>Cash</td><td></td><td>${ledger['cash']:,.0f}</td>" \
                f"<td>{ledger['cash'] / value:.1%}</td></tr>"

    if orders:
        order_rows = "".join(
            f"<tr><td class='{'up' if q > 0 else 'down'}'>{'BUY' if q > 0 else 'SELL'}</td>"
            f"<td>{e(t)}</td><td>{abs(q)}</td><td>${abs(q) * p:,.0f}</td></tr>"
            for t, q, p in orders)
        orders_html = (f"<table><tr><th>Action</th><th>Ticker</th><th>Shares</th><th>Amount</th></tr>"
                       f"{order_rows}</table><p class='note'>Review together, then run "
                       f"<b>Approve trades</b> in the repo's Actions tab.</p>")
    else:
        orders_html = "<p class='note'>No trades needed. The portfolio matches the screen.</p>"

    scr_rows = "".join(
        f"<tr><td>{e(t)}</td><td>{r.score:.2f}</td><td class='{cls(r.momentum)}'>{pct(r.momentum)}</td>"
        f"<td>{'?' if pd.isna(r.runway_years) else '10y+' if r.runway_years >= 10 else f'{r.runway_years:.1f}y'}</td>"
        f"<td>{pd.Timestamp(r.next_catalyst).strftime('%b %d') if isinstance(r.next_catalyst, str) else ''}</td>"
        f"<td>{pct(r.target_weight, False) if r.target_weight else '–'}</td></tr>"
        for t, r in df.head(25).iterrows())

    history = ledger["history"][-15:][::-1]
    hist_rows = "".join(
        f"<tr><td>{e(h['date'])}</td><td class='{'up' if h['qty'] > 0 else 'down'}'>"
        f"{'BUY' if h['qty'] > 0 else 'SELL'}</td><td>{e(h['ticker'])}</td><td>{abs(h['qty'])}</td></tr>"
        for h in history) or "<tr><td colspan='4' class='muted'>No trades yet</td></tr>"

    banner = "" if started else ("<p class='banner'>The paper fund hasn't started. "
                                 "Approve the first trades to begin with $"
                                 f"{cfg['start_capital']:,}.</p>")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="Fund">
<title>Biotech Fund</title>
<style>
:root{{--bg:#0d1117;--card:#161b22;--line:#2a313c;--text:#e6edf3;--muted:#8b949e;--up:#3fb950;--down:#f85149;--accent:#58a6ff}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);
font:15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:16px;padding-top:max(16px,env(safe-area-inset-top))}}
main{{max-width:720px;margin:0 auto}}h1{{font-size:20px;margin:4px 0 2px}}
.asof{{color:var(--muted);font-size:13px;margin-bottom:14px}}
.hero{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px}}
.stat{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}}
.stat .l{{color:var(--muted);font-size:12px}}.stat .v{{font-size:20px;font-weight:600;margin-top:2px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 12px 6px;margin-bottom:14px}}
h2{{font-size:15px;margin:0 0 8px}}table{{width:100%;border-collapse:collapse;font-size:14px}}
th{{text-align:left;color:var(--muted);font-weight:500;font-size:12px;padding:4px 4px}}
td{{padding:7px 4px;border-top:1px solid var(--line);font-variant-numeric:tabular-nums}}
.up{{color:var(--up)}}.down{{color:var(--down)}}.muted{{color:var(--muted)}}
.note{{color:var(--muted);font-size:13px}}.banner{{background:#1f2a3a;border:1px solid var(--accent);
border-radius:12px;padding:10px 12px;font-size:14px}}
.scroll{{overflow-x:auto}}footer{{color:var(--muted);font-size:12px;text-align:center;margin:18px 0}}
</style></head><body><main>
<h1>Biotech Quant Fund</h1>
<div class="asof">Prices as of {asof} · paper trading only</div>
{banner}
<div class="hero">
 <div class="stat"><div class="l">Value</div><div class="v">${value:,.0f}</div></div>
 <div class="stat"><div class="l">Return</div><div class="v {cls(ret)}">{pct(ret)}</div></div>
 <div class="stat"><div class="l">vs XBI</div><div class="v {cls(ret - bench)}">{pct(ret - bench)}</div></div>
</div>
<section><h2>Proposed trades</h2>{orders_html}</section>
<section><h2>Holdings</h2><table><tr><th>Ticker</th><th>Shares</th><th>Value</th><th>Weight</th></tr>{pos_rows}</table></section>
<section><h2>Screen · top 25</h2><div class="scroll"><table>
<tr><th>Ticker</th><th>Score</th><th>6m mom.</th><th>Runway</th><th>Catalyst</th><th>Target</th></tr>{scr_rows}</table></div></section>
<section><h2>Recent trades</h2><table><tr><th>Date</th><th>Action</th><th>Ticker</th><th>Shares</th></tr>{hist_rows}</table></section>
<footer>Started {e(ledger['start_date'])} with ${ledger['start_capital']:,} · not financial advice</footer>
</main></body></html>"""
    os.makedirs("docs", exist_ok=True)
    with open("docs/index.html", "w") as f:
        f.write(page)
    print(f"Dashboard written to docs/index.html (value ${value:,.0f}, {len(orders)} proposed trades)")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Biotech quant fund v1 (paper trading only)")
    ap.add_argument("command", choices=["screen", "backtest", "events", "paper", "status", "dashboard"])
    ap.add_argument("--demo", action="store_true", help="use fake data, no internet")
    ap.add_argument("--years", type=float, default=5, help="history for backtest/events")
    ap.add_argument("--approve", action="store_true", help="execute paper trades")
    args = ap.parse_args()
    {"screen": screen, "backtest": backtest, "events": events,
     "paper": paper, "status": status, "dashboard": dashboard}[args.command](args)


if __name__ == "__main__":
    main()
