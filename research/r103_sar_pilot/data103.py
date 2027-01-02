"""Read normal chips. Group by capture before selecting examples."""
from pathlib import Path
import hashlib, io, json, re, zipfile
from collections import Counter
import numpy as np
import scipy.io
import tifffile
from PIL import Image
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE/'protocol.yaml').read_text(encoding='utf-8'))
D = Path(P['root'])
OUT = ROOT/P['output']
ROLES = ['fit','dev','cal','test']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(file, data):
    file.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def balanced(rows, n, rng):
    labels = sorted(set(r[1] for r in rows))
    pools = [[r for r in rows if r[1]==c] for c in labels]
    for a in pools:
        rng.shuffle(a)
    k = min(n//len(labels),min(map(len,pools)))
    assert k>0, (n, list(map(len,pools)))
    return [r for a in pools for r in a[:k]]


def sample(ds,rng):
    g = P['sample']
    path = D/'SAMPLE_dataset_public-master/mat_files'/ds.split('_')[1]
    rows = []
    for c in sorted(p for p in path.iterdir() if p.is_dir()):
        groups = {k: sorted(c.glob(f'*_elevDeg_{g[k]:03d}_*.mat')) for k in ['source','target']}
        train = groups['source']
        rng.shuffle(train)
        for j,p in enumerate(train):
            role = 'dev' if j<g['dev_per_class'] else ('cal' if j<g['dev_per_class']+g['cal_per_class'] else 'fit')
            rows.append((role,c.name,p))
        rows.extend(('test',c.name,p) for p in groups['target'])
    return rows


def mstar(ds,rng):
    base = ROOT/'data'/('mstar_soc_sqrt_v3' if ds.startswith('sqrt') else 'mstar_soc_linear_v1')
    src = sorted(json.loads((base/'conversion_manifest.json').read_text(encoding='utf-8'))['records'],key=lambda r:r['output'])
    scenes = sorted({r['parent_scene'] for r in src if r['model_split']!='test'})
    cfg = yaml.safe_load((HERE.parent/'r046_conditional_direction/protocol.yaml').read_text(encoding='utf-8'))['source']
    perm = np.random.default_rng(cfg['seed']).permutation(scenes)
    dev,cal,fit = np.split(perm,[cfg['dev_scenes'],cfg['dev_scenes']+cfg['cal_scenes']])
    role = {s:k for k,part in zip(ROLES,[fit,dev,cal]) for s in part}
    rows = [(role.get(r['parent_scene'],'test'),r['class'],base/r['output']) for r in src]
    assert all((x[0]=='test')==(r['model_split']=='test') for x,r in zip(rows,src))
    return rows


def atr(ds,rng):
    cfg = P['atr']
    base = D/'ATRNet-STAR/Ground_Range/Amplitude_8bit/SOC_40classes'
    rows = []
    labels = sorted(p.name for p in (base/'train').iterdir() if p.is_dir())[::cfg['stride']]
    for c in labels:
        for split in ('train','test'):
            pics = sorted((base/split/c).glob(cfg['polarization']+'_*.tif'))
            rng.shuffle(pics)
            for j,p in enumerate(pics):
                role = 'test' if split=='test' else ('dev' if j<cfg['dev_per_class'] else
                    ('cal' if j<cfg['cal_per_class']+cfg['dev_per_class'] else 'fit'))
                rows.append((role,c,p))
    return rows


def photo(ds,rng):
    base = D/'ImageNet/val'
    cfg = P['photo']
    rows = []
    for c in sorted(p for p in base.iterdir() if p.is_dir())[::cfg['stride']][:10]:
        pics = sorted(c.glob('*.JPEG'))
        rng.shuffle(pics)
        assert len(pics)>=sum(cfg['counts'])
        for role,p in zip(np.repeat(ROLES,cfg['counts']),pics):
            rows.append((str(role),c.name,p))
    return rows


def ship(ds,rng):
    cfg = P['ship']
    files = sorted((D/'OpenSARShip_original').rglob('*GRDH_1SDV*.zip'))
    assert len(files)==len({p.name[:32] for p in files})==sum(cfg['scenes'])
    rng.shuffle(files)
    rows, seen = [], set()
    for role,p in zip(np.repeat(ROLES,cfg['scenes']),files):
        with zipfile.ZipFile(p) as z:
            xml = z.read(next(i for i in z.namelist() if i.lower().endswith('ship.xml'))).decode('utf-8',errors='replace')
            pics = {Path(i).stem.split('_x')[-1]:i for i in z.namelist() if Path(i).parent.name=='Patch' and i.endswith('.tif')}
            ships = re.findall(r'<ship>(.*?)</ship>',xml,re.S)
            assert len(ships)==xml.count('<ship>')
            for block in ships:
                def value(k):
                    m = re.search('<'+k+'>(.*?)</'+k+'>',block)
                    return m[1].strip() if m else ''
                c = value('Elaborated_type')
                if c not in cfg['classes']:
                    continue
                key = value('Center_x')+'_y'+value('Center_y')
                if key not in pics:
                    continue
                m,imo = value('MMSI'),value('IMO')
                if not re.fullmatch('[1-9][0-9]{8}',m):
                    continue
                ids = {'m'+m}
                if re.fullmatch('[1-9][0-9]{6}',imo):
                    ids.add('i'+imo)
                if seen & ids:
                    continue
                rows.append((str(role),c,(p,pics[key])))
                seen.update(ids)
    return rows


def read_one(ds,p):
    if ds=='ship':
        with zipfile.ZipFile(p[0]) as z:
            x = tifffile.imread(io.BytesIO(z.read(p[1])))
            assert x.ndim==3 and x.shape[-1]==2
            return x[...,P['ship']['channel']]
    if ds.startswith('sample'):
        return np.abs(scipy.io.loadmat(p,variable_names=['complex_img'])['complex_img'])
    with Image.open(p) as im:
        if ds=='photo':
            im = im.convert('L')
            l = min(im.size)
            x,y = (im.width-l)//2,(im.height-l)//2
            im = im.crop((x,y,x+l,y+l))
        assert im.mode=='L', (p,im.mode)
        return np.asarray(im)


def run(ds):
    folder = OUT/ds
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/'normal.npz'
    binding = [sha(HERE/'protocol.yaml'),sha(HERE/'data103.py')]
    if (folder/'data.json').exists():
        r = json.loads((folder/'data.json').read_text(encoding='utf-8'))
        assert r['code']==binding and sha(dest)==r['sha']
        return
    fn = dict(ship=ship,atr=atr,photo=photo,sample_real=sample,sample_synth=sample).get(ds,mstar)
    rng = np.random.default_rng(P['seed'])
    rows = fn(ds,rng)
    labels = sorted(set(r[1] for r in rows))
    print(ds,len(labels),[list(Counter(x[1] for x in rows if x[0]==k).values()) for k in ROLES])
    sel = []
    for k,cap in zip(ROLES,[P['train']['max_fit'],P['test']['dev'],P['test']['cal'],P['test']['max_per_dataset']]):
        part = [r for r in rows if r[0]==k]
        assert len(set(r[1] for r in part))==len(labels)
        sel.extend(balanced(part,cap,rng))
    size = {'m64':64,'m32':32,'ship':P['ship']['size']}.get(ds,128)
    raw = [read_one(ds,p) for k,c,p in sel]
    assert all(np.isfinite(x).all() and x.min()>=0 for x in raw)
    fit = [x.ravel() for x,r in zip(raw,sel) if r[0]=='fit']
    high = float(np.percentile(np.concatenate(fit),P['amplitude_upper'])) if fn in [ship,sample] else 255.
    def rescale(x):
        v = (x.astype(float)*255/high).clip(0,255).round().astype('uint8')
        return np.asarray(Image.fromarray(v).resize((size,size),Image.Resampling.LANCZOS))
    v = np.stack(list(map(rescale,raw)))
    keys = [str(p.relative_to(D) if p.is_relative_to(D) else p.relative_to(ROOT)) if isinstance(p,Path)
            else p[0].name+'|'+p[1] for _,_,p in sel]
    assert len(set(keys))==len(keys)
    role = np.asarray([k for k,c,p in sel])
    y = np.array([labels.index(c) for k,c,p in sel])
    hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in v]
    assert len(set(hashes))==len(hashes)
    np.savez_compressed(dest,x=v[:,None],y=y,role=role,keys=keys)
    save(folder/'data.json',dict(code=binding,sha=sha(dest),labels=labels,size=size,upper=high,
         counts=Counter(role.tolist()),original_size=np.percentile([x.shape[0] for x in raw],[0,50,100]).tolist()))
    print(ds,Counter(role.tolist()),high,flush=True)


if __name__=='__main__':
    import sys
    for task in sys.argv[1:] or P['datasets']:
        run(task)
