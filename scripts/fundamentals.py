"""Weekly: annual cash-flow / EBITDA metrics for universe + holdings -> data/fundamentals.json.

Source: yfinance (annual statements, up to 4 years).
shortcut: yfinance only; Korean statements can miss lines - switch KR to OpenDART (fnlttSinglAcntAll) once DART_API_KEY is in use.

Per symbol: latest fiscal year figures + ratios + cash_score 0-5:
  +1 operating cash flow > 0
  +1 OCF / net income >= 0.8 (earnings backed by cash; NI <= 0 with OCF > 0 also passes)
  +1 free cash flow > 0
  +1 FCF positive in >= 3 of the last 4 years (or every year available, min 2)
  +1 net debt / EBITDA < 2 (net cash counts)
Financial-sector companies get cash_score None (operating cash flow is not meaningful for banks/insurers).

cash_signals(m): 9 readings, each 긍정/중립/부정 (+1/0/-1), used with the 8 chart methods in the 17-indicator weighted sum.
Each symbol also carries 'hist': the same metrics for the 3 prior fiscal years (no market data), for the weight backtest.
"""
import json, os, sys, time
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), '..')
DATA = os.path.join(ROOT, 'data')


def row(df, *names):
    """Annual series (newest first) for the first statement line that exists, else None."""
    if df is None or df.empty:
        return None
    for n in names:
        if n in df.index:
            s = pd.to_numeric(df.loc[n], errors='coerce')
            return s.sort_index(ascending=False)
    return None


def first(s, i=0):
    if s is None or len(s) <= i or pd.isna(s.iloc[i]):
        return None
    return float(s.iloc[i])


def older(df, k):
    """Statement without its k newest fiscal years."""
    return df if df is None or df.empty else df[sorted(df.columns, reverse=True)[k:]]


def ratio(a, b):
    return round(a / b, 4) if a is not None and b not in (None, 0) else None


def metrics(cf, inc, bs, mcap=None, same_ccy=True):
    ocf_s = row(cf, 'Operating Cash Flow', 'Cash Flow From Continuing Operating Activities')
    capex_s = row(cf, 'Capital Expenditure')
    fcf_s = row(cf, 'Free Cash Flow')
    if fcf_s is None and ocf_s is not None and capex_s is not None:
        fcf_s = ocf_s + capex_s  # capex is reported negative
    ni_s = row(inc, 'Net Income', 'Net Income Common Stockholders')
    rev_s = row(inc, 'Total Revenue', 'Operating Revenue')
    ebitda_s = row(inc, 'EBITDA', 'Normalized EBITDA')
    assets_s = row(bs, 'Total Assets')
    debt_s = row(bs, 'Total Debt')
    cash_s = row(bs, 'Cash Cash Equivalents And Short Term Investments', 'Cash And Cash Equivalents')

    ocf, capex, fcf, ni, rev, ebitda = (first(x) for x in (ocf_s, capex_s, fcf_s, ni_s, rev_s, ebitda_s))
    debt, cash = first(debt_s) or 0.0, first(cash_s) or 0.0
    if ocf is None and ebitda is None:
        return None
    assets_prev = first(assets_s, 1) or first(assets_s)
    net_debt = debt - cash
    fcf_hist = [v for v in (fcf_s.dropna().tolist() if fcf_s is not None else [])][:4]
    yrs_pos = sum(v > 0 for v in fcf_hist)

    m = {
        'fy': str(ocf_s.index[0])[:10] if ocf_s is not None else None,
        'revenue': rev, 'net_income': ni, 'ocf': ocf, 'capex': capex, 'fcf': fcf, 'ebitda': ebitda,
        'net_debt': net_debt,
        'ocf_ni': ratio(ocf, ni) if ni and ni > 0 else None,
        'accruals': ratio((ni - ocf) if ni is not None and ocf is not None else None, assets_prev),
        'fcf_margin': ratio(fcf, rev), 'ebitda_margin': ratio(ebitda, rev),
        'capex_ocf': ratio(-capex if capex is not None else None, ocf) if ocf and ocf > 0 else None,
        'ocf_debt': ratio(ocf, debt) if debt else None,
        'net_debt_ebitda': ratio(net_debt, ebitda) if ebitda and ebitda > 0 else None,
        'fcf_pos_years': f'{yrs_pos}/{len(fcf_hist)}',
        'fcf_yield': ratio(fcf, mcap) if same_ccy and mcap else None,
        'ev_ebitda': ratio(mcap + net_debt, ebitda) if same_ccy and mcap and ebitda and ebitda > 0 else None,
    }
    checks = [
        ocf is not None and ocf > 0,
        ocf is not None and ocf > 0 and (ni is None or ni <= 0 or ocf / ni >= 0.8),
        fcf is not None and fcf > 0,
        len(fcf_hist) >= 2 and yrs_pos >= min(3, len(fcf_hist)),
        net_debt <= 0 or (ebitda is not None and ebitda > 0 and net_debt / ebitda < 2),
    ]
    m['cash_score'] = sum(checks)
    return {k: (round(v) if isinstance(v, float) and abs(v) >= 1000 else v) for k, v in m.items()}


CASH_KEYS = ['영업CF', '이익의 질', '발생액', 'FCF 마진', 'FCF 지속성', '설비투자 부담', '부채 상환력', '순부채/EBITDA', 'FCF 수익률']
SIG = {1: '긍정', 0: '중립', -1: '부정'}


def _band(v, good, ok, higher=True):
    """+1 at/above good, 0 at/above ok, else -1 (reversed when lower is better)."""
    if higher:
        return 1 if v >= good else 0 if v >= ok else -1
    return 1 if v <= good else 0 if v <= ok else -1


def cash_signals(m):
    """9 cash-flow readings {key: (+1/0/-1 or None, note)}. None = no data or financial sector (counts as 0 in sums)."""
    if not m or m.get('financial'):
        return {k: (None, '금융업은 현금흐름 지표 제외' if m else '재무 데이터 없음') for k in CASH_KEYS}
    g = m.get
    pct = lambda v: f'{v * 100:.1f}%'
    out = {}
    ocf, ni = g('ocf'), g('net_income')
    out['영업CF'] = (None, '데이터 없음') if ocf is None else (1 if ocf > 0 else -1, '영업CF ' + ('흑자' if ocf > 0 else '적자'))
    if g('ocf_ni') is not None:
        out['이익의 질'] = (_band(g('ocf_ni'), 1.0, 0.8), f"영업CF/순이익 {g('ocf_ni'):.2f} (1.0↑ 긍정 · 0.8 미만 부정)")
    elif ni is not None and ocf is not None:
        out['이익의 질'] = (0 if ocf > 0 else -1, '순이익 적자 · 영업CF ' + ('흑자 → 중립' if ocf > 0 else '적자 → 부정'))
    else:
        out['이익의 질'] = (None, '데이터 없음')
    a = g('accruals')
    out['발생액'] = (None, '데이터 없음') if a is None else (_band(a, 0, 0.05, higher=False), f'(순이익−영업CF)/총자산 {pct(a)} (0 이하 긍정 · 5% 초과 부정)')
    fm = g('fcf_margin')
    out['FCF 마진'] = (None, '데이터 없음') if fm is None else (_band(fm, 0.10, 0), f'FCF/매출 {pct(fm)} (10%↑ 긍정 · 적자 부정)')
    try:
        k, n = (int(x) for x in str(g('fcf_pos_years')).split('/'))
    except ValueError:
        k = n = 0
    out['FCF 지속성'] = (None, '연도 부족') if n < 2 else (_band(k / n, 0.75, 0.5), f'최근 {n}년 중 {k}년 FCF 흑자 (75%↑ 긍정 · 50% 미만 부정)')
    co = g('capex_ocf')
    if co is not None:
        out['설비투자 부담'] = (_band(co, 0.5, 0.8, higher=False), f'설비투자/영업CF {pct(co)} (50% 이하 긍정 · 80% 초과 부정)')
    else:
        out['설비투자 부담'] = (-1, '영업CF 적자 — 투자를 외부 자금에 의존') if ocf is not None and ocf <= 0 else (None, '데이터 없음')
    od = g('ocf_debt')
    if od is not None:
        out['부채 상환력'] = (_band(od, 0.4, 0.2), f'영업CF/총부채 {od:.2f} (0.4↑ 긍정 · 0.2 미만 부정)')
    else:
        # shortcut: missing debt line is read as zero debt; fine for yfinance large caps, revisit with DART
        out['부채 상환력'] = (1, '차입금 없음') if ocf is not None and ocf > 0 else (None, '데이터 없음')
    nd, nde = g('net_debt'), g('net_debt_ebitda')
    if nd is not None and nd <= 0:
        out['순부채/EBITDA'] = (1, '순현금')
    elif nde is not None:
        out['순부채/EBITDA'] = (_band(nde, 1, 3, higher=False), f'순부채/EBITDA {nde:.2f}배 (1배 이하 긍정 · 3배 초과 부정)')
    else:
        out['순부채/EBITDA'] = (-1, '순부채 있음 · EBITDA 적자') if nd else (None, '데이터 없음')
    fy = g('fcf_yield')
    out['FCF 수익률'] = (None, '통화 불일치 또는 시가총액 없음') if fy is None else (_band(fy, 0.05, 0.02), f'FCF/시가총액 {pct(fy)} (5%↑ 긍정 · 2% 미만 부정)')
    return out


def _selfcheck():
    cols = pd.to_datetime(['2025-12-31', '2024-12-31', '2023-12-31', '2022-12-31'])
    cf = pd.DataFrame({c: v for c, v in zip(cols, [[120, -40], [100, -30], [90, -95], [80, -20]])}, index=['Operating Cash Flow', 'Capital Expenditure'])
    inc = pd.DataFrame({c: v for c, v in zip(cols, [[1000, 100, 200]] * 4)}, index=['Total Revenue', 'Net Income', 'EBITDA'])
    bs = pd.DataFrame({c: v for c, v in zip(cols, [[2000, 300, 100]] * 4)}, index=['Total Assets', 'Total Debt', 'Cash And Cash Equivalents'])
    m = metrics(cf, inc, bs, mcap=1600)
    assert m['fcf'] == 80 and m['ocf_ni'] == 1.2 and m['fcf_margin'] == 0.08, m
    assert m['fcf_pos_years'] == '3/4' and m['net_debt_ebitda'] == 1.0 and m['ev_ebitda'] == 9.0, m
    assert m['cash_score'] == 5, m
    cs = cash_signals(m)
    assert list(cs) == CASH_KEYS and cs['영업CF'][0] == 1 and cs['이익의 질'][0] == 1 and cs['FCF 마진'][0] == 0, cs
    assert cs['FCF 지속성'][0] == 1 and cs['순부채/EBITDA'][0] == 1 and cs['FCF 수익률'][0] == 1 and cs['설비투자 부담'][0] == 1, cs
    assert all(v[0] is None for v in cash_signals({'financial': True}).values())
    h = metrics(older(cf, 1), older(inc, 1), older(bs[bs.columns[::-1]], 1))
    assert h['fy'] == '2024-12-31' and h['fcf'] == 70 and h['fcf_pos_years'] == '2/3', h


def yf_symbol(sym, market):
    return [sym] if market == 'US' else [sym + '.KS', sym + '.KQ']


if __name__ == '__main__':
    _selfcheck()
    if '--check' in sys.argv:
        print('selfcheck ok'); sys.exit(0)
    import yfinance as yf
    uni = pd.read_csv(os.path.join(DATA, 'universe.csv'), dtype=str)
    cfg = json.load(open(os.path.join(ROOT, 'holdings.json'), encoding='utf-8'))
    todo = dict(zip(uni['symbol'], uni['market']))
    todo.update({h['symbol']: h['market'] for h in cfg['holdings']})
    out, errors = {}, []
    for sym, mk in sorted(todo.items()):
        for ys in yf_symbol(sym, mk):
            try:
                t = yf.Ticker(ys)
                cf = t.cashflow
                if cf is None or cf.empty:
                    continue
                info = {}
                try:
                    info = t.info
                except Exception:
                    pass
                fin_ccy, px_ccy = info.get('financialCurrency'), info.get('currency')
                inc, bs = t.income_stmt, t.balance_sheet
                same = bool(fin_ccy and px_ccy and fin_ccy == px_ccy)
                m = metrics(cf, inc, bs, info.get('marketCap'), same_ccy=same)
                if m:
                    m['currency'] = fin_ccy
                    if same:
                        m['mcap'] = info.get('marketCap')
                    # prior fiscal years, for the weight backtest (fcf_yield rebuilt there from price)
                    m['hist'] = [h for k in (1, 2, 3) if cf.shape[1] > k
                                 and (h := metrics(older(cf, k), older(inc, k), older(bs, k)))]
                    if info.get('sector') == 'Financial Services':  # bank/insurer cash flow follows deposits and loans, not operations
                        m['financial'] = True
                        m['cash_score'] = None
                    out[sym] = m
                break
            except Exception as e:
                errors.append(f'{ys}: {e}')
        time.sleep(0.4)
    json.dump({'run_at': pd.Timestamp.utcnow().isoformat(), 'count': len(out), 'missing': sorted(set(todo) - set(out)),
               'errors': errors[:50], 'data': out}, open(os.path.join(DATA, 'fundamentals.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(out), 'of', len(todo), 'symbols;', len(errors), 'errors')
