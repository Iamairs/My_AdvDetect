"""Verify paired image identities, target labels and independent calibration samples."""
from data103 import *


def data(ds):
    m=json.loads((OUT/ds/'data.json').read_text(encoding='utf-8'))
    assert m['sha']==sha(OUT/ds/'normal.npz')
    with np.load(OUT/ds/'normal.npz') as z:
        return dict(z)


def paired(a,b):
    x,y=data(a),data(b)
    for k in ['role','y']:
        np.testing.assert_array_equal(x[k],y[k])
    def names(z):
        return [Path(i).name.replace('_real_','_').replace('_synth_','_') for i in z['keys']]
    assert names(x)==names(y)
    return len(x['y'])


def ships():
    z=data('ship')
    files={p.name:p for p in (D/'OpenSARShip_original').rglob('*GRDH_1SDV*.zip')}
    labels=sorted(P['ship']['classes'])
    ids=set()
    imo=set()
    scores=[]
    for file in files:
        rows=[(k.split('|')[1],y,r) for k,y,r in zip(z['keys'],z['y'],z['role']) if k.startswith(file+'|')]
        if not rows:
            continue
        assert len(set(r for i,y,r in rows))==1
        with zipfile.ZipFile(files[file]) as f:
            xml=f.read(next(n for n in f.namelist() if n.lower().endswith('ship.xml'))).decode('utf-8',errors='replace')
            coords={}
            for block in xml.split('<ship>')[1:]:
                def field(k):
                    return block.split('<'+k+'>')[1].split('</'+k+'>')[0].strip() if '<'+k+'>' in block else ''
                key=field('Center_x')+'_y'+field('Center_y')
                coords.setdefault(key,[]).append((field('MMSI'),field('IMO'),field('Elaborated_type')))
            for i,y,r in rows:
                choices=coords[Path(i).stem.split('_x')[-1]]
                assert len(choices)==1, (file,i,choices)
                m,v,c=choices[0]
                assert labels[y]==c and m not in ids
                ids.add(m)
                if re.fullmatch('[1-9][0-9]{6}',v):
                    assert v not in imo
                    imo.add(v)
            for i,y,r in rows[:2]:
                q=next((k for k in f.namelist() if Path(k).parent.name=='Patch_Uint8' and Path(i).stem+'_vv' in k),None)
                if q:
                    a=tifffile.imread(io.BytesIO(f.read(i)))
                    b=tifffile.imread(io.BytesIO(f.read(q)))
                    scores.append([np.corrcoef(np.log1p(a[...,j]).ravel(),b.ravel())[0,1] for j in [0,1]])
    assert len(ids)==len(z['y'])
    return dict(unique_mmsi=len(ids),unique_imo=len(imo),polarization_checks=len(scores),
                vv_correlation_median=np.median(scores,axis=0).tolist())


if __name__=='__main__':
    result=dict(paired_sample=paired('sample_real','sample_synth'),
                paired_mstar=[paired('m128',t) for t in ('m64','m32','sqrt128')],ship=ships())
    print(result)
    save(OUT/'audit.json',result)
