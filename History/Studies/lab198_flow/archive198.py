"""Local study and executable source snapshot. The large models are verified separately."""
from base198 import *
from guard198 import guard
import os
import zipfile,shutil
def archive():
    out=FLOW.parent.parent/'outputs/DoryFlow-198'
    dest=Path(os.path.join(os.environ['WSP_BACKUP_ROOT'], 'WSP/Flow-198'))
    app=KIT/'lab198_flow'
    chk=read(FLOW/'verified/complete.json')
    need(guard()['passed'] and chk['passed'] and chk['model']==read(dest/'DoryFlowPlus/experiment.json')['model'],'unverified')
    for doc in ['GUIDE.md','Research-goals.md']:
        for loc in [out,app]:clone(FLOW/doc,loc/doc)
    for file in ['sensor.json','calibration.json','smoke.log']:
        clone(FLOW/file,out/file)
    need(sha(FLOW/'confirmed-poses/poses.safetensors')==sha(FLOW/'witness/poses.safetensors'),'pose hash drift')
    media=['scene.png','design.png','turn2.wav','turn4.wav','turn6.wav','interrupt.wav']
    for mediafile in media:need(sha(out/mediafile)==sha(FLOW/'verified/session'/mediafile),'demo changed')
    files={}
    def add(file,name):
        need(name not in files and file.is_file(),'missing or duplicate '+name)
        files[name]=file
    for p in out.iterdir():
        if p.is_file()and p.suffix!='.zip':add(p,'DoryFlow-198/'+p.name)
    for p in [*FLOW.glob('*.py'),*FLOW.glob('*.json'),*FLOW.glob('*.safetensors')]:add(p,'study/'+p.name)
    for root in ['audio_lib','hinge','clock','mapped','signed','coupled','confirmed-poses','numbers','detector','voicefilter','resolved','verified','separate','exam']:
        for p in (FLOW/root).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:add(p,'study/'+p.relative_to(FLOW).as_posix())
    add(FLOW/'witness/poses.safetensors','study/witness/poses.safetensors')
    for model in ['DoryFlow','DoryFlowVoice','DoryFlowLive','DoryFlowPlus']:
        add(FLOW/model/'experiment.json','study/'+model+'/experiment.json')
    for p in (WORLD/'shield').iterdir():
        if p.is_file():add(p,'prior/shield/'+p.name)
    for p in [KIT/'wsp_flow198.py',*app.glob('*.py'),*app.glob('*.md')]:add(p,'installed/'+p.relative_to(KIT).as_posix())
    destfile=out/'Flow198-study.zip'
    hashes={n:sha(p)for n,p in files.items()}
    with zipfile.ZipFile(destfile,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5)as z:
        for n,p in files.items():z.write(p,n)
        z.writestr('SHA256.json',json.dumps(hashes,indent=1))
    import hashlib
    with zipfile.ZipFile(destfile)as z:
        need(z.testzip() is None,'archive CRC')
        need(all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in hashes.items()),'archive mismatch')
    for p in [destfile,out/'GUIDE.md',out/'Research-goals.md',out/'results.json',out/'complete.json']:
        clone(p,dest/p.name)
    print('archived',len(files),destfile.stat().st_size,sha(destfile))
if __name__=='__main__':archive()
