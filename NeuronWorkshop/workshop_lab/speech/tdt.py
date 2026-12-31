"""Score a supplied token and duration transducer with explicit decoder, joiner and token table bindings."""
from __future__ import annotations
import itertools
import unicodedata
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from rapidfuzz.distance.Levenshtein import distance
from workshop_lab.speech.confirm import require

def normal(text):
    s = unicodedata.normalize('NFKC', text).casefold()
    s = ''.join((ch if unicodedata.category(ch)[0] in 'LMN' else ' ' for ch in s))
    return ' '.join(s.split())

def errors(text, reference):
    return distance(normal(text).split(), normal(reference).split())

def pieces(path,*,blank='<blk>'):
    rows = [line.rsplit(' ', 1) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
    require('Unexpected tokenizer', len(rows)>1 and all(int(v)==i for i,(t,v) in enumerate(rows)) and rows[-1][0]==blank)
    return [s.replace('▁', ' ') for s, k in rows]

def offsets(tokens,change,*,durations=5):
    require('Invalid duration count',type(durations)is int and durations>=2)
    blank, space, dur = change
    z = np.zeros(len(tokens)+durations, np.float32)
    z[len(tokens) - 1] = blank
    z[len(tokens)] = dur
    z[[j for j, t in enumerate(tokens[:-1]) if t.startswith(' ')]] = space
    return z

class Decoder:

    def __init__(self,decoder,joiner,tokens,*,names=None,state_shape=None,durations=(0,1,2,3,4),max_symbols=10):
        """Explicit TDT interface. Blank is the last token. Decoder outputs prediction, length, h, c."""
        self.names=dict(token="targets",length="target_length",hidden="states.1",cell="states.2",
                        encoder="encoder_outputs",decoder="decoder_outputs")
        if names is not None:
            require("Invalid binding",set(names)<=self.names.keys())
            self.names.update(names)
        self.durations=tuple(durations)
        require("Invalid duration bins",len(self.durations)>1 and self.durations[0]==0 and all(type(d)is int and d>0 for d in self.durations[1:]))
        require("Invalid symbol cap",type(max_symbols)is int and max_symbols>0)
        require("Invalid token table",len(tokens)>1 and all(isinstance(q,str)for q in tokens))
        self.max_symbols=max_symbols
        if state_shape is None:
            shape=next(v.shape for v in decoder.get_inputs() if v.name==self.names["hidden"])
            state_shape=tuple(1 if j==1 and not isinstance(d,int) else d for j,d in enumerate(shape))
        require("Specify the initial recurrent state shape",bool(state_shape) and all(type(d)is int and d>0 for d in state_shape))
        self.state_shape=state_shape
        self.dec = decoder
        self.join = joiner
        self.tokens = tokens
        self.blank = len(tokens) - 1
        self.parts = [np.flatnonzero(np.array([t.startswith(' ') for t in tokens[:-1]]) == b) for b in [False, True]]
        self.length = np.ones(1, np.int32)

    def evaluate(self, frames, settings):
        blank = self.blank
        nodes = {}
        work = {}

        def predict(parent, token):
            k = (parent, token)
            if k in nodes:
                return nodes[k][0]
            if parent < 0:
                h = c = np.zeros(self.state_shape,np.float32)
            else:
                _, h, c = states[parent]
            pred, _, h, c = self.dec.run(None, {self.names['token']:np.array([[token]],np.int32),self.names['length']:self.length,self.names['hidden']:h,self.names['cell']:c})
            idx = len(states)
            states.append((pred, h, c))
            nodes[k] = (idx,)
            return idx

        def compute(t, n):
            key = (t, n)
            if key in work:
                return work[key]
            pred = states[n][0]
            scores = self.join.run(None, {self.names['encoder']:frames[t][None,:,None],self.names['decoder']:pred})[0].reshape(-1)
            require('Nonfinite joiner output', scores.shape == (blank+1+len(self.durations),) and np.isfinite(scores).all())
            tops = [int(ix[np.argmax(scores[ix])]) if len(ix) else -1 for ix in self.parts]
            other = 1 + int(scores[blank + 2:].argmax())
            data = (float(scores[blank]), tops[0], float(scores[tops[0]]) if tops[0]>=0 else -float('inf'), tops[1], float(scores[tops[1]]) if tops[1]>=0 else -float('inf'), float(scores[blank + 1]), other, float(scores[blank + 1 + other]))
            work[key] = data
            return data
        states = []
        start = predict(-1, blank)
        results = []
        for db, ds, dt in settings:
            t = inside = 0
            pred = start
            parts = []
            while t < len(frames):
                b, i, si, j, sj, zero, positive, sp = compute(t, pred)
                sspace = sj + ds
                top = i if si > sspace or (si == sspace and i < j) else j
                if b + db >= max(si, sspace):
                    top = blank
                dur = 0 if zero + dt >= sp else self.durations[positive]
                if top != blank:
                    parts.append(self.tokens[top])
                    pred = predict(pred, top)
                    inside += 1
                if dur == 0 and (top == blank or inside >= self.max_symbols):
                    dur = 1
                if dur > 0:
                    inside = 0
                t += dur
            results.append(''.join(parts).strip())
        return (results, len(work), len(states))

def aggregate(traces, settings):
    out = []
    base = np.array([r['errors'][0] for r in traces])
    lengths = np.array([len(normal(r['truth']).split()) for r in traces])
    require('Need reference words',lengths.sum()>0)
    clean = np.array([r['view'] == 'clean' for r in traces])
    for j, setting in enumerate(settings):
        err = np.array([r['errors'][j] for r in traces])
        z = base - err
        out.append(dict(change=list(setting), words=int(lengths.sum()), errors=int(err.sum()), wer=float(err.sum() / lengths.sum()), exact=int((err == 0).sum()), improved=int((z > 0).sum()), regressed=int((z < 0).sum()), clean_saved=int(z[clean].sum()), call_saved=int(z[~clean].sum()), net_saved=int(z.sum()), value=float(z.sum() - 0.3 * (z < 0).sum() + min(0, z[clean].sum()) + min(0, z[~clean].sum()))))
    return out

def evaluate_rows(decoder, items, folder, settings, threads):

    def one(row):
        result = []
        with np.load(folder / (row['id'] + '.npz'), allow_pickle=False) as a:
            for view in ('clean', 'call'):
                pred, calls, states = decoder.evaluate(a[view], settings)
                result.append(dict(id=row['id'] + '-' + view, group=row['id'], lang=row['lang'], view=view, topic=row['topic'], source=row['source'], truth=row['truth'], outputs=pred, errors=[errors(t, row['truth']) for t in pred], calls=calls, states=states))
        return result
    with ThreadPoolExecutor(max_workers=threads) as pool:
        records = []
        for i, r in enumerate(pool.map(one, items)):
            records.extend(r)
            if (i + 1) % 25 == 0:
                print(i + 1, 'of', len(items), 'utterances', flush=True)
    return records

def settings():
    return [(0.0, 0.0, 0.0)] + [row for row in itertools.product((-1.5, -0.75, -0.35, 0.0, 0.35, 0.75, 1.5), (-0.5, 0.0, 0.5), (-0.5, 0.0, 0.5)) if any(row)]

def select(records, params):
    board = aggregate(records, params)

    def top(values):
        return max(values, key=lambda r: (r['value'], r['exact'], -sum((abs(t) for t in r['change']))))
    a = top([v for v in board if v['change'][1:] == [0, 0]])
    b = top([v for v in board if v['change'][0] == 0])
    best = top(board)
    return dict(blank=a, boundary=b, champion=best, board=board, unique_calls=sum((t['calls'] for t in records)))

__all__ = ['normal', 'errors', 'pieces', 'offsets', 'Decoder', 'aggregate', 'evaluate_rows', 'settings', 'select']
