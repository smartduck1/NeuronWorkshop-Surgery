"""Compare reference and candidate answers across matched task IDs."""
from __future__ import annotations
import json
import math
import re
from datetime import date
from datetime import timedelta
from pathlib import Path
from workshop_lab.frontier.score import grade
from workshop_lab.frontier.score import paired

def benchmark():
    rows = []

    def add(group, prompt, expected, kind='text'):
        rows.append(dict(id=group + str(1 + sum((r['group'] == group for r in rows))).zfill(2), group=group, prompt=prompt, kind=kind, expected=expected))
    for a, b, c, m in [(27, 19, 67, 23), (72, 18, 16, 37), (101, 23, 91, 17), (29, 31, 14, 19), (113, 47, 64, 29), (61, 52, 31, 11)]:
        add('arithmetic', f'What is the nonnegative remainder of ({a} * {b} + {c}) divided by {m}?', (a * b + c) % m, 'number')
    for a, b in [(126, 294), (338, 754), (96, 168), (221, 391), (840, 924), (132, 162)]:
        add('arithmetic', f'Greatest common divisor of {a} and {b}?', math.gcd(a, b), 'number')
    for day, offset in [('2024-02-27', 4), ('2025-12-29', 12), ('2100-02-28', 1), ('2020-03-01', -2), ('2000-01-01', -7), ('2028-11-21', 100)]:
        target = date.fromisoformat(day) + timedelta(days=offset)
        add('reasoning', f'Starting on {day}, shift by {offset:+d} days. Return YYYY-MM-DD.', [target.isoformat()])
    for prompt, answers in [('All pips are nols. Some nols are rix. Must any pip be a rix? Yes or no.', ['no']), ('A bell strikes 5 times in 8 seconds at equal intervals. How many seconds do 11 strikes take?', 20), ('A bat and ball total $2.30. The bat costs $2 more than the ball. Ball price in cents?', 15), ('A is older than C. B is younger than C. D is older than A. Who is second oldest?', ['A']), ('A cube is painted on all faces, then divided into 125 identical small cubes. How many have exactly two painted faces?', 36), ('A four-digit number in base 10 has digits 2,3,5,7 exactly once. How many such numbers are even?', 6)]:
        add('reasoning', prompt, answers, 'text' if isinstance(answers, list) else 'number')
    for code, out in [('a=[1,2]; b=a; a=a+[3]; b.append(5); print(sum(a)*10+sum(b))', 68), ('a=[[0]*2]*3; a[1][0]=9; print(sum(map(sum,a)))', 27), ('print(-7//3*10 + (-7)%3)', -28), ('x=3; f=lambda: x; x=9; print(f())', 9), ('print(sum(i*i for i in range(10) if i%3==1))', 66), ("print(len({True,1,1.0,False,0,'1'}))", 3), ('print(sum(f() for f in [lambda: i for i in range(5)]))', 20), ('x=[1,2,3,4,5]; x[1:4]=[9]; print(sum(x)*len(x))', 45), ("print('aabbccc'.count('cc') + 'aaaa'.count('aa'))", 3), ('print(sum(1 for i in range(5) for j in range(i) if (i+j)%2))', 6), ("print(sum(map(int,'00123009')))", 15), ('x=[1,2,3]; it=iter(x); next(it); x.append(4); print(sum(it))', 9)]:
        add('python', 'What integer does this Python 3 code print?\n' + code, out, 'number')
    for values in [[12, 3, 12, -1, 8, 3], [0, 2, -3, -3, 1], [8, 6, 5, 6, 7, 1], [21, 11, 1, 2, 12], [-5, -3, -2, -7, -8], [17, 1, 2, 19, 11, 3]]:
        add('structured', f'Sort {values} numerically in ascending order, remove duplicates, return a JSON array.', sorted(set(values)), 'array')
        add('structured', f'From {values} keep odd integers, including duplicates. Reverse their order. Return a JSON array.', [v for v in reversed(values) if v % 2], 'array')
    for prompt, answers in [('Name the largest ocean on Earth.', ['Pacific', 'Pacific Ocean', 'The Pacific', 'The Pacific Ocean']), ("Translate 'thank you' to French.", ['Merci', 'Je vous remercie', 'Merci beaucoup', 'Je te remercie']), ("What is Canada's capital?", ['Ottawa', 'Ottawa, Ontario']), ('Chemical symbol for tungsten?', ['W']), ("Translate 'good morning' to Spanish.", ['Buenos días', 'Buenos dias', 'Buen día']), ('What element has chemical symbol Fe?', ['iron']), ("Translate 'the book' into German.", ['das Buch']), ("Language of 'Mi hermano llegó tarde'?", ['Spanish', 'Español', 'Castilian']), ('Plural of criterion?', ['criteria', 'criterions']), ('What is the SI unit of electric current?', ['ampere', 'A', 'amp', 'amperes', 'the ampere']), ("French for 'the moon'?", ['la lune']), ('Give the capital city of Italy.', ['Rome', 'Roma'])]:
        add('language', prompt, answers)
    return rows

def correct(row, answer):
    answer = answer.strip()
    if answer.startswith('**') and answer.endswith('**'):
        answer = answer[2:-2].strip()
    fenced = re.fullmatch('\\x60{3}(?:json|text)?\\s*([\\s\\S]*?)\\s*\\x60{3}', answer, flags=re.I)
    if fenced:
        answer = fenced[1]
    if answer.startswith(chr(96)) and answer.endswith(chr(96)):
        answer = answer[1:-1].strip()
    if row['kind'] == 'number':
        return bool(re.fullmatch('[+-]?\\d+(?:\\.\\d+)?\\.?', answer)) and grade(answer.removesuffix('.'), {'number': row['expected']})
    if row['kind'] == 'array':
        try:
            values = json.loads(answer)
        except (ValueError, RecursionError):
            return False
        return isinstance(values, list) and all((type(x) is int for x in values)) and (values == row['expected'])
    return grade(answer, {'accept': row['expected']})

def compare(before, after, *, cases=None):
    source=benchmark() if cases is None else list(cases)
    index={r['id']:r for r in source}
    if not index or len(index)!=len(source):raise ValueError('Choose distinct case IDs')
    a, b = (json.loads(Path(f).read_text(encoding='utf8')) for f in (before, after))
    for key in ('ports_sha', 'tokenizer_sha', 'engine_sha', 'suite_sha', 'repeats'):
        if a[key] != b[key]:
            raise ValueError('Mismatch in ' + key)

    def results(run):
        out = {}
        if type(run["repeats"])is not int or run["repeats"]<1:raise ValueError("Empty comparison")
        for row in run['answers']:
            if row['id']not in index or type(row['repeat'])is not int or any(row[t]!=index[row['id']][t]for t in ('group','prompt','kind','expected')):
                raise ValueError("Case differs from the requested panel")
            key = (row['id'], row['repeat'])
            if key in out:
                raise ValueError('Repeated case')
            row['ok'] = row['finish'] == 'stop' and correct(row, row['answer'])
            out[key] = row
        if set(out) != {(r['id'], rep) for r in source for rep in range(1, run['repeats'] + 1)}:
            raise ValueError('Incomplete run')
        return out
    x, y = (results(a), results(b))
    table = []
    for key, r in x.items():
        t = y[key]
        if any((r[k] != t[k] for k in ('prompt', 'expected', 'kind', 'group'))):
            raise ValueError('Unpaired prompts')
        table.append(dict(id=r['id'], group=r['group'], repeat=r['repeat'], prompt=r['prompt'], expected=r['expected'], before=r['answer'], after=t['answer'], before_ok=r['ok'], after_ok=t['ok'], finish_before=r['finish'], finish_after=t['finish']))
    summary = []
    for rep in range(1, a['repeats'] + 1):
        data = [r for r in table if r['repeat'] == rep]
        sc = paired((dict(id=r['id'], group=r['group'], before=str(r['before_ok']), after=str(r['after_ok']), accept=['true']) for r in data))
        for group, s in sc['groups'].items():
            rr = [r for r in data if group in ('all', r['group'])]
            s['changed'] = sum((r['before'] != r['after'] for r in rr))
            s['changed_correct'] = sum((r['before'] != r['after'] and r['before_ok'] and r['after_ok'] for r in rr))
        summary.append(sc['groups'])
    return dict(original=a['loop_sha'], candidate=b['loop_sha'], suite=a['suite_sha'], rounds=summary, answers=table)

__all__ = ['benchmark','correct','compare']
