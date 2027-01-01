"""A Korean gap tagger's complete vocabulary. No word or phrase table.

One score per input position. The only possible edit is to insert ASCII
space between two adjacent Hangul syllables. No source glyph can be deleted,
substituted or moved, including existing spaces and punctuation.
"""
import re,unicodedata
from pathlib import Path
import numpy as np
from vision_inputs import digest,read,write,check,session
L=128
BASE=16
LAST=BASE+11172
def code(c):
    v=ord(c)-0xac00
    if 0<=v<11172:return BASE+v
    if c.isdecimal():return 1
    if 'a'<=c<='z' or 'A'<=c<='Z':return 2
    if c in '.!?。！？':return 3
    if c in ',;:，':return 4
    if c in '()[]{}「」':return 5
    if c in '\'“”"‘’':return 6
    if c.isalpha():return 7
    return 8

def vector(s):
    compact=[];gap=[];space=False
    for c in s:
        if c.isspace():space=True;continue
        k=code(c)
        gap.append(int(space)if k>=BASE and compact and compact[-1]>=BASE else -1)
        compact.append(k)
        space=False
    return compact,gap

def corpus(path,part):
    source=read(path/'corpus.json')
    file=path/(part+'.ko')
    check(digest(file)==source['files'][part]['raw'],'corpus digest')
    return sorted(set(' '.join(unicodedata.normalize('NFC',s).split())for s in file.read_text('utf8').splitlines()))

def pack(path,out):
    out.mkdir(exist_ok=False)
    used=set();groups={}
    # Hold out compact duplicates even if writers differ on whitespace.
    for group in ('test','dev','train'):
        data=[];reject=0
        for line in corpus(path,group):
            key=''.join(line.split())
            if key in used:reject+=1;continue
            used.add(key)
            x,y=vector(line)
            if len(x)<6 or len(x)>L or sum(b>=0 for b in y)<4:continue
            if group=='train' and 1 not in y:continue
            data.append((x,y))
        x=np.zeros((len(data),L),'i2');y=np.full_like(x,-1)
        for i,(a,b)in enumerate(data):x[i,:len(a)]=a;y[i,:len(b)]=b
        target=out/(group+'.npy')
        with target.open('xb')as f:np.save(f,np.stack([x,y],1),allow_pickle=False)
        groups[group]=dict(n=len(x),eligible=int((y>=0).sum()),positive=int((y==1).sum()),
                           sha256=digest(target),duplicate=reject)
        print(group,groups[group],flush=True)
    write(out/'plan.json',dict(corpus=read(path/'corpus.json'),codec=digest(__file__),groups=groups,
                               pad=L,filter='NFC compact disjoint test > dev > train, 6..128, >=4 eligible gaps. Train >=1 gap.'))

def readset(path,part):
    p=path/(part+'.npy');s=read(path/'plan.json')
    check(digest(p)==s['groups'][part]['sha256'] and s['codec']==digest(__file__),'changed input')
    d=np.load(p,allow_pickle=False)
    check(d.shape==(len(d),2,L)and d[:,0].min()>=0 and d[:,0].max()<LAST,'corrupt input')
    return d[:,0].astype('i8'),d[:,1].astype('f')

RUN=re.compile('[가-힣]+')
def apply(text,score,minimum=7,threshold=.0):
    pieces=[];idx=-1;end=0
    for block in RUN.finditer(text):
        if block.end()-block.start()<minimum:continue
        pieces.append(text[end:block.start()])
        idx+=sum(not c.isspace()for c in text[end:block.start()])
        for j,c in enumerate(block.group()):
            idx+=1
            if j>0 and score[idx]>threshold:pieces.append(' ')
            pieces.append(c)
        end=block.end()
    pieces.append(text[end:])
    result=''.join(pieces)
    check(text.replace(' ','')==result.replace(' ',''),'spacing edit altered text')
    return result
class Reader:
    def __init__(self,out):
        card=read(out/'sealed.json')
        check(digest(out/'gap.onnx')==card['graph']and digest(__file__)==card['codec'],'graph or codec drift')
        self.s=session(out/'gap.onnx')
    def scores(self,s):
        x,_=vector(s)
        if not 1<=len(x)<=L:return np.full(len(x),-100.)
        a=np.zeros((1,L),np.int64);a[0,:len(x)]=x
        values=self.s.run(None,{'codes':a})[0][0]
        check(len(values)==L and np.isfinite(values).all(),'bad scores')
        return values
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();pack(a.source,a.out)
