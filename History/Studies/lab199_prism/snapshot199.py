"""Make a verified archive of the experiment and its separate executable and overlay."""
from audit199 import *
import os
import zipfile,hashlib,re,wave
def package():
    result=validate()
    dest=Path(os.path.join(os.environ['WSP_BACKUP_ROOT'], 'WSP/Prism-199'))
    out=STUDY.parent.parent/'outputs/DoryPrism-199'
    folder=LABKIT/'lab199_prism'
    need(read(dest/'DoryPrism/experiment.json')['model']==result['model'],'backup metadata')
    gallery=(out/'Gallery.html').read_text(encoding='utf8')
    for fn in re.findall('(?:src|href)="([^"]+)"',gallery):
        need((out/fn).is_file(),'gallery link '+fn)
    for item in read(out/'paintings.json'):
        need(sha(out/'media'/item['file'])==item['sha'],'painting changed')
    for p in (out/'media').glob('*.wav'):
        with wave.open(str(p))as f:need(f.getnframes()>10000 and f.getframerate()==44100,'speech recording damaged')
    for p in sorted((STUDY/'revisions/refine/draft').iterdir()):
        (dest/'revision').mkdir(exist_ok=True)
        clone(p,dest/'revision'/p.name)
    files={}
    for sub in ['checked','bridge','capture','duplex','field','final','lexical2','optic','revisions','spatial']:
        for p in (STUDY/sub).rglob('*'):
            if p.is_file():files['study/'+p.relative_to(STUDY).as_posix()]=p
    for name in ['*.py','*.md','*.safetensors','*.json','client.log','finalcheck.log','talk.log','revisions.log','spatial.log']:
        for p in STUDY.glob(name):files['study/'+p.name]=p
    files['study/DoryPrism/experiment.json']=STUDY/'DoryPrism/experiment.json'
    for p in [LABKIT/'wsp_prism199.py',*folder.glob('*.py'),*folder.glob('*.md')]:
        files['installed/'+p.relative_to(LABKIT).as_posix()]=p
    for p in out.rglob('*'):
        if p.is_file()and p.suffix!='.zip':files['DoryPrism-199/'+p.relative_to(out).as_posix()]=p
    path=out/'Prism199-study.zip'
    hashes={name:sha(p)for name,p in files.items()}
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4)as z:
        for name,p in files.items():z.write(p,name)
        z.writestr('SHA256.json',json.dumps(hashes,indent=1))
    with zipfile.ZipFile(path)as z:
        need(z.testzip()is None,'archive damaged')
        need(all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in hashes.items()),'archive drift')
    for p in [path,out/'GUIDE.md',out/'Research-goals.md',out/'verified.json']:clone(p,dest/p.name)
    print('Verified',len(files),'files',path.stat().st_size,'bytes',sha(path))
if __name__=='__main__':package()
