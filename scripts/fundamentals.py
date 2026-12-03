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


def _selfcheck():
    cols = pd.to_datetime(['2025-12-31', '2024-12-31', '2023-12-31', '2022-12-31'])
    cf = pd.DataFrame({c: v for c, v in zip(cols, [[120, -40], [100, -30], [90, -95], [80, -20]])}, index=['Operating Cash Flow', 'Capital Expenditure'])
    inc = pd.DataFrame({c: v for c, v in zip(cols, [[1000, 100, 200]] * 4)}, index=['Total Revenue', 'Net Income', 'EBITDA'])
    bs = pd.DataFrame({c: v for c, v in zip(cols, [[2000, 300, 100]] * 4)}, index=['Total Assets', 'Total Debt', 'Cash And Cash Equivalents'])
    m = metrics(cf, inc, bs, mcap=1600)
    assert m['fcf'] == 80 and m['ocf_ni'] == 1.2 and m['fcf_margin'] == 0.08, m
    assert m['fcf_pos_years'] == '3/4' and m['net_debt_ebitda'] == 1.0 and m['ev_ebitda'] == 9.0, m
    assert m['cash_score'] == 5, m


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
                m = metrics(cf, t.income_stmt, t.balance_sheet, info.get('marketCap'),
                            same_ccy=bool(fin_ccy and px_ccy and fin_ccy == px_ccy))
                if m:
                    m['currency'] = fin_ccy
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
