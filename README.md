# Long-term trading bot (Kriti '26)

A long-only strategy for Indian equities, built by team 2617 for the Kriti '26 quant finance problem at IIT Guwahati.

It holds up to 100 stocks, rebalances every quarter, and pulls back to a smaller, safer basket when market breadth turns weak. Backtest results for 2010–2020, against the Nifty 500, from `docs/performance_report.pdf`:

| | Strategy | Nifty 500 |
|---|---:|---:|
| CAGR | 24.4% | 9.4% |
| Volatility (annualised) | 15.3% | 17.0% |
| Max drawdown | 17.0% | 38.3% |
| Information ratio | 1.08 | |
| Up / down capture | 106% / 25% | |

The costs used are 0.268% per trade, on ₹50 lakh starting capital.

## How it works

**1. Sector quadrants.** For each of the 11 GICS sectors we build two indices: a market-cap-weighted one and an inverse-volatility ("smart beta") one. Each sector is labelled High or Low on both indices relative to the median sector, which gives quadrants HH, HL, LH and LL. LL sectors are skipped.

**2. Stock ranking inside each quadrant.** Each quadrant uses its own features, min-max scaled and weighted:
- HH: price inertia (trend slope × R²), relative strength against the sector, and VPT slope;
- HL: gain-to-pain, drawdown duration and downside deviation;
- LH: NVI slope, Bollinger bandwidth and OBV divergence. This quadrant looks for quiet accumulation.

**3. Market regime from breadth.**
- We track the share of stocks above their 200-day SMA. A 30/150-day SMA crossover on that series, with a ±1σ band to stop it flipping in sideways markets, switches between NORMAL and DEFENSIVE.
- DEFENSIVE cuts the book to 25 stocks.
- Sectors are capped at 20% in both modes.

**4. Weights.**
- A genetic algorithm (100 portfolios, 40 generations) maximises expected log growth.
- It is penalised if any HRP correlation cluster goes over 35%, or if the Sharpe ratio drops below 60% of the mean-variance tangency portfolio.
- How much capital to invest (the rest stays in cash) is 0.8× the Kelly fraction, kept between 20% and 100%.

**5. Exits.**
- A stock is sold between rebalances only when at least 2 of these fire together: price breaking its EMA band, a sector-specific ATR stop (1.6× ATR for utilities up to 3× for materials), OBV divergence, or a liquidity problem (the position is too big for the stock's average daily volume).
- A single signal on its own, even the ATR stop, doesn't trigger a sale.

## My part

I worked on:
- the breadth regime filter;
- the quadrant ranking engine;
- the exit rules.

The sector index builder and the GA/HRP sizing were team work. `docs/strategy_documentation.pdf` also covers the approaches we dropped along the way: z-score ranking, RAAM sector rotation, and plain MPT and HRP.

## Known issue

In DEFENSIVE mode the feature function returns `gpr`, `downside_ratio` and `comparative_rs`. But `DEFENSIVE_WEIGHTS` asks for `inertia`, `vpt_slope` and `comparative_rs`, so only relative strength is actually used to pick defensive stocks. The reported results include this bug.

The fix is one line (set the weights to the three defensive features), but it needs a re-run on the Kriti dataset, which isn't in this repo.

## Running it

```bash
pip install -r requirements.txt
python quadrant_strategy.py path/to/nse_prices.parquet
```

- The parquet file is the NSE price dataset given in the Kriti problem. It isn't public, so it isn't included here.
- The script first builds the per-stock and per-sector index folders, then runs the backtest. It prints a CAGR / drawdown / IR / capture report against the Nifty 500, which it downloads with yfinance.
- The daily results and the trade log are saved as `quadrant_v5_strategy_results.csv` and `quadrant_v5_trade_log.csv`.

## Files

- `quadrant_strategy.py`: the whole pipeline (index builder and strategy)
- `docs/strategy_documentation.pdf`: write-up of the method and the earlier attempts
- `docs/performance_report.pdf`: backtest metrics and charts
