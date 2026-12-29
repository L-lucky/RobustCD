"""Compare replay outputs against independently transcribed printed cells."""
from evaluate import HERE, read
from math import isclose


def verify():
    tables = {}
    failures = []
    seen = set()
    for r in read(HERE/'data'/'paper_cells.csv'):
        name = r['output']
        if name not in tables:
            tables[name] = list(read(HERE/'outputs'/(name+'.csv')))
        rows = [x for x in tables[name] if all(x[k]==v for k,v in
                (p.split('=',1) for p in r['where'].split(';')))]
        assert len(rows)==1, r
        key = (name,r['where'],r['column'])
        assert key not in seen,key
        seen.add(key)
        raw = rows[0][r['column']]
        expected = r['printed']
        if '/' in expected:
            ok = raw==expected
        else:
            decimals = len(expected.partition('.')[2])
            tolerance = 0.5*10**(-decimals)+1e-8 if decimals else 0
            ok = isclose(float(raw)*float(r['scale']),float(expected),rel_tol=0,abs_tol=tolerance)
        if not ok:
            failures.append((key,raw,expected))
    if failures:
        raise ValueError(f'{len(failures)} failed comparisons: {failures[:10]}')
    print(f'{len(seen)} reference checks passed at printed precision.')


if __name__=='__main__':
    verify()
