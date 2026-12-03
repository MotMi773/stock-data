"""Weekly (after fundamentals.py): estimate weights for the 17 indicators (8 chart methods + 9 cash-flow readings).

Backtest panel: month-end dates over ~3 years, universe = US/KR top-100 in data/universe.csv.
  x = 17 readings at that date, each +1/0/-1 (missing = 0)
      chart: indicators.analyze on the 260 trading days up to the date (same window as the daily run)
      cash : cash_signals on the latest fiscal year published >= 90 days before the date (no look-ahead)
  y = next 63-trading-day return, minus that date's market (US/KR) average, winsorized 1/99%
Fit: ridge regression y ~ x (no intercept; y is demeaned). Weights = beta / sum|beta|.
Check: fit on the first 70% of dates, then mean rank IC (Spearman of score vs y per date) on the last 30%
for equal weights (1/17 each) and for the fitted weights.
Output: data/weights.json
shortcut: monthly samples with a 3-month horizon overlap, so t-stats are overstated (~sqrt(3)); read them as rough.
"""
import json, os, sys, datetime as dt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from indicators import analyze  # noqa: E402
from fundamentals import cash_signals, CASH_KEYS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
DATA = os.path.join(ROOT, 'data')
CHART_KEYS = ['다우 이론', '이동평균', 'RSI', 'MACD', '볼린저', '일목균형표', '엘리어트', '와이코프·거래량']
KEYS = CHART_KEYS + CASH_KEYS
VAL = {'긍정': 1, '중립': 0, '부정': -1}
WIN, FWD, LAG_DAYS, RIDGE = 260, 63, 90, 5.0


def chart_x(win):
    o, _, _ = analyze(win.reset_index(drop=True))
    return [VAL.get(o[k][0], 0) for k in CHART_KEYS]


def cash_x(f, date, px_ratio):
    """Readings from the newest fiscal year public by `date`; px_ratio = close(date)/close(now) rescales market cap."""
    if not f:
        return [0] * 9
    years = [f] + f.get('hist', [])
    cut = (pd.Timestamp(date) - dt.timedelta(days=LAG_DAYS)).strftime('%Y-%m-%d')
    m = next((y for y in years if y.get('fy') and y['fy'] <= cut), None)
    if m is None:
        return [0] * 9
    m = dict(m, financial=f.get('financial'))
    m['fcf_yield'] = round(m['fcf'] / (f['mcap'] * px_ratio), 4) if f.get('mcap') and m.get('fcf') is not None and px_ratio > 0 else None
    return [v or 0 for v, _ in (cash_signals(m)[k] for k in CASH_KEYS)]


def panel(prices, fund, market_of):
    rows = []
    for sym, df in prices.items():
        df = df.dropna().reset_index(drop=True)
        if len(df) < WIN + FWD + 5:
            continue
        ts = pd.to_datetime(df['timestamp'])
        month_end = ts.groupby(ts.dt.to_period('M')).idxmax().tolist()
        last = float(df['close'].iloc[-1])
        for i in month_end:
            if i < WIN - 1 or i + FWD >= len(df):
                continue
            c0, c1 = float(df['close'].iloc[i]), float(df['close'].iloc[i + FWD])
            try:
                x = chart_x(df.iloc[i - WIN + 1:i + 1]) + cash_x(fund.get(sym), df['timestamp'].iloc[i], c0 / last)
            except Exception:
                continue
            rows.append({'sym': sym, 'mk': market_of[sym], 'date': str(df['timestamp'].iloc[i])[:7], 'ret': c1 / c0 - 1, **dict(zip(KEYS, x))})
    p = pd.DataFrame(rows)
    p['y'] = p['ret'] - p.groupby(['date', 'mk'])['ret'].transform('mean')
    lo, hi = p['y'].quantile([0.01, 0.99])
    p['y'] = p['y'].clip(lo, hi)
    return p


def ridge(X, y, lam=RIDGE):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def mean_ic(p, w):
    s = p[KEYS].to_numpy() @ w
    ics = [pd.Series(s[g.index]).rank().corr(pd.Series(g['y'].to_numpy()).rank())  # Spearman without scipy
           for _, g in p.reset_index(drop=True).groupby(['date', 'mk']) if len(g) >= 10]
    ics = [v for v in ics if pd.notna(v)]
    return round(float(np.mean(ics)), 4) if ics else None, len(ics)


def fit(p):
    dates = sorted(p['date'].unique())
    cut = dates[int(len(dates) * 0.7)]
    tr, te = p[p['date'] < cut], p[p['date'] >= cut]
    b_tr = ridge(tr[KEYS].to_numpy(float), tr['y'].to_numpy())
    eq = np.ones(len(KEYS)) / len(KEYS)
    X, y = p[KEYS].to_numpy(float), p['y'].to_numpy()
    beta = ridge(X, y)
    resid = y - X @ beta
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X + RIDGE * np.eye(len(KEYS)))) * resid.var())
    w = beta / np.abs(beta).sum()
    ic_eq, n_te = mean_ic(te, eq)
    ic_reg, _ = mean_ic(te, b_tr)
    return {
        'asof': dt.date.today().isoformat(), 'n_obs': int(len(p)), 'n_symbols': int(p['sym'].nunique()),
        'period': f'{dates[0]} ~ {dates[-1]}', 'test_period': f'{cut} ~ {dates[-1]}', 'test_groups': n_te,
        'horizon_days': FWD, 'ic_equal': ic_eq, 'ic_reg': ic_reg,
        'weights': {k: round(float(v), 4) for k, v in zip(KEYS, w)},
        'beta_pct': {k: round(float(v) * 100, 3) for k, v in zip(KEYS, beta)},  # extra 3-month excess return (%p) per +1 reading
        't': {k: round(float(v / s), 2) for k, v, s in zip(KEYS, beta, se)},
        'chart_share': round(float(np.abs(w[:8]).sum()), 3),
    }


def _selfcheck():
    rng = np.random.default_rng(0)
    p = pd.DataFrame(rng.integers(-1, 2, size=(4000, 17)), columns=KEYS)
    p['date'] = np.repeat([f'2024-{m:02d}' for m in range(1, 11)], 400); p['mk'] = 'US'; p['sym'] = np.tile(range(400), 10)
    p['y'] = 0.03 * p['MACD'] - 0.02 * p['발생액'] + rng.normal(0, 0.05, 4000)
    r = fit(p)
    assert max(r['weights'], key=lambda k: abs(r['weights'][k])) == 'MACD' and r['weights']['발생액'] < 0, r['weights']
    assert abs(sum(abs(v) for v in r['weights'].values()) - 1) < 1e-3 and r['ic_reg'] > r['ic_equal'], r
    f = {'fy': '2025-12-31', 'fcf': 10, 'mcap': 100, 'hist': [{'fy': '2024-12-31', 'ocf': 5, 'fcf': -1}]}
    assert cash_x(f, '2026-02-01', 1.0)[0] == 1 and cash_x(f, '2026-02-01', 1.0)[8] == -1  # 2025 FY not public yet -> 2024
    assert cash_x(f, '2026-06-01', 1.0)[8] == 1 and cash_x(None, '2026-06-01', 1.0) == [0] * 9


def fetch(uni):
    start = (dt.date.today() - dt.timedelta(days=365 * 4 + 120)).isoformat()
    out = {}
    us = uni[uni['market'] == 'US']['symbol'].tolist()
    import yfinance as yf
    df = yf.download(us, start=start, progress=False, auto_adjust=True, group_by='ticker', threads=True)
    for s in us:
        try:
            d = df[s].rename(columns=str.lower)[['high', 'low', 'close', 'volume']].dropna()
            out[s] = d.reset_index().rename(columns={'Date': 'timestamp'})
        except Exception:
            pass
    import FinanceDataReader as fdr
    for s in uni[uni['market'] == 'KR']['symbol']:
        try:
            d = fdr.DataReader(s, start).rename(columns=str.lower)[['high', 'low', 'close', 'volume']].dropna()
            out[s] = d.reset_index().rename(columns={d.index.name or 'index': 'timestamp', 'Date': 'timestamp'})
        except Exception:
            pass
    for s, d in out.items():
        d['timestamp'] = pd.to_datetime(d['timestamp']).dt.strftime('%Y-%m-%d')
    return out


if __name__ == '__main__':
    _selfcheck()
    if '--check' in sys.argv:
        print('selfcheck ok'); sys.exit(0)
    uni = pd.read_csv(os.path.join(DATA, 'universe.csv'), dtype=str)
    fund = json.load(open(os.path.join(DATA, 'fundamentals.json'), encoding='utf-8')).get('data', {})
    prices = fetch(uni)
    p = panel(prices, fund, dict(zip(uni['symbol'], uni['market'])))
    res = fit(p)
    res['fetched'] = len(prices)
    json.dump(res, open(os.path.join(DATA, 'weights.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('t', 'beta_pct')}, ensure_ascii=False))
