"""Long-horizon chart signals (1y/3y/5y/10y) for every holding in holdings.json -> data/horizons.json.

Bars: 1y = weekly 10/26/52, 3y = weekly 31/78/156, 5y = monthly 12/30/60, 10y = monthly 24/60/120.
Dow compares the two halves of the horizon; Elliott range and OBV change use the whole horizon.
Reads data/history/<SYMBOL>.csv (scripts/history.py). TIGER US index ETFs use QQQ/SPY (USD, dividend-adjusted).
A short listing uses the bars it has.
"""
import json, os, sys, datetime as dt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from indicators import analyze  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
HIST = os.path.join(ROOT, 'data', 'history')
PROXY = {'133690': 'QQQ', '360750': 'SPY'}
HZ = [('1y', '1년', 'W-FRI', '주봉', '주', (10, 26, 52)), ('3y', '3년', 'W-FRI', '주봉', '주', (31, 78, 156)),
      ('5y', '5년', 'ME', '월봉', '개월', (12, 30, 60)), ('10y', '10년', 'ME', '월봉', '개월', (24, 60, 120))]


def bars(df, rule):
    d = df.set_index(pd.to_datetime(df['timestamp']))
    r = d.resample(rule).agg({'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna()
    r['timestamp'] = r.index.strftime('%Y-%m-%d')
    return r.reset_index(drop=True)


def horizons(df):
    out = {}
    for key, name, rule, basis, u, ma in HZ:
        b = bars(df, rule)
        span = min(ma[2], len(b) - 1)
        if span < 20:
            continue
        o, _, last = analyze(b, {'ma': ma, 'dow': span // 2, 'span': span, 'obv': span, 'u': u})
        out[key] = {'horizon': name, 'basis': basis + (f' · 가용 {span}{u}' if span < ma[2] else ''),
                    'asof': df['timestamp'].iloc[-1], 'close': round(float(df['close'].iloc[-1]), 2),
                    'period_ret': round((last / float(b['close'].iloc[-span - 1]) - 1) * 100, 1),
                    'methods': {k: {'signal': s, 'note': n} for k, (s, n) in o.items()}}
    return out


def _selfcheck():
    n = 3000
    t = pd.bdate_range('2015-01-01', periods=n)
    c = pd.Series(range(n), dtype=float) + 100
    df = pd.DataFrame({'timestamp': t.strftime('%Y-%m-%d'), 'high': c + 1, 'low': c - 1, 'close': c, 'volume': 1000.0})
    h = horizons(df)
    assert set(h) == {'1y', '3y', '5y', '10y'} and h['1y']['methods']['이동평균']['signal'] == '긍정', h['1y']
    assert h['10y']['period_ret'] > h['1y']['period_ret'] > 0


if __name__ == '__main__':
    _selfcheck()
    if '--check' in sys.argv:
        print('selfcheck ok'); sys.exit(0)
    hold = json.load(open(os.path.join(ROOT, 'holdings.json'), encoding='utf-8'))['holdings']
    res, miss = {}, []
    for h in hold:
        src = PROXY.get(h['symbol'], h['symbol'])
        p = os.path.join(HIST, f'{src}.csv')
        if not os.path.exists(p):
            miss.append(h['symbol']); continue
        r = horizons(pd.read_csv(p).sort_values('timestamp').reset_index(drop=True))
        for v in r.values():
            if src != h['symbol']:
                v['proxy'] = f'{src} 대용'
        res[h['symbol']] = {'name': h['name'], **r}
    json.dump({'run_at': dt.datetime.utcnow().isoformat() + 'Z', 'missing': miss, 'data': res},
              open(os.path.join(ROOT, 'data', 'horizons.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(len(res), 'symbols', 'missing', miss)
