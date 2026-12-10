# Biotech Quant Fund v1

A quant engine for a biotech fund: it screens about 50 biotech stocks, proposes a portfolio, backtests the strategy, and paper-trades it. Nothing it does uses real money.

## How it picks stocks

Each stock gets a score from 0 to 1, built from four factors:

| Factor | Weight | Idea |
|---|---|---|
| Momentum | 35% | 6-month winners tend to keep winning (the last month is skipped) |
| Value | 30% | Net cash vs. market cap, and sales vs. enterprise value |
| Cash runway | 20% | Years of cash before the company has to raise money and dilute shareholders |
| Low volatility | 15% | Calmer stocks get a small boost |

**Risk rules:**

- The fund holds the top 15 stocks.
- Size is set by inverse volatility, so wilder stocks get smaller positions.
- No stock can be more than 8% of the fund.
- Any stock with an FDA date or trial readout within 90 days is capped at 4%.
- Stocks with falling momentum are skipped. Their share of the money stays in cash.

## How it runs (phone only, free)

- **Every weekday after the close**, GitHub runs the screen and updates the dashboard. The fund's value, proposed trades and holdings show up there.
- **Dashboard:** `https://angelor3747.github.io/biotech-fund/`. In Safari, tap Share, then Add to Home Screen, and it opens like an app.
- **To approve trades:** open the repo in Safari, go to Actions, pick **Approve trades**, tap **Run workflow**, type `YES` and run it. A few minutes later the dashboard shows the new holdings. Either partner can do this, and GitHub logs who approved each batch.
- **To refresh right away:** go to Actions, pick **Daily update**, then **Run workflow**.
- **To edit catalysts:** open `catalysts.csv` on github.com and tap the pencil icon.

Trades are re-priced at the latest price when you approve, so the amounts can differ a little from the preview.

### One-time setup

1. In Settings, go to Pages. Set Source to "Deploy from a branch", choose `main`, then the `/docs` folder, and Save.
2. In Settings, go to Actions, then General, then Workflow permissions. Choose "Read and write permissions" and Save.
3. Go to Actions, pick **Daily update**, then **Run workflow** to build the first dashboard.

Free GitHub Pages only works on public repos, so anyone with the link can see the code and the paper holdings. That's fine for paper trading. Before real money is involved, switch the repo to private and upgrade to GitHub Pro (about $4/month).

## Commands

| Command | What it does |
|---|---|
| `python fund.py screen` | Ranks every stock and shows the proposed portfolio |
| `python fund.py backtest` | Tests the strategy on 5 years of history against XBI |
| `python fund.py events` | Shows how stocks moved around past catalysts in your CSV |
| `python fund.py paper` | Previews paper trades. Nothing changes yet. |
| `python fund.py paper --approve` | Executes the trades you reviewed, on paper |
| `python fund.py status` | Shows the paper fund's value and return vs. XBI |
| `python fund.py dashboard` | Rebuilds the phone dashboard (`docs/index.html`) |

Add `--demo` to any command to try it on fake data.

## Working with your partner

The code proposes trades and the two of you decide. A sensible split:

- **Research:** keeps `catalysts.csv` up to date and digs into any flagged stock before approving.
- **Risk:** checks the proposed trades and position sizes on the dashboard, then runs **Approve trades**.

## Read before trusting the backtest

- **Only momentum and volatility are tested.** Free data doesn't show what a company's fundamentals looked like in the past, so backtesting the value factor would quietly cheat.
- **Survivorship bias.** The stock list is made of companies that still exist today, and the ones that went bust are missing. Expect real results to be worse than the backtest.
- **Paper trade for at least 3 to 6 months** before considering real money.

Not financial advice. This is a research and learning project.

## Next versions

- v2: an AI research agent that reads trial results and SEC filings and writes a one-page note on each flagged stock
- v3: automatic catalyst dates and options hedges around binary events
