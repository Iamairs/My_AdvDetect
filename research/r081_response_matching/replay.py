"""单张图 GPU 重放原图与反射图，核对分类器、投影头及阈值。"""
import numpy as np
import torch
from features import (b,P,OUT,DEV,TARGET,ev,cal,unpack,source_path,load_input,
                      classifier,Readout,SEEDS,Pace,stamp,write,check)
from base074 import load_probe,op
from gpu074 import runtime
from fit import verify,reload_heads
from evaluate import scores


@torch.inference_mode()
def run():
    b.setup()
    limits = verify()["limits"]
    d,raw,_ = ev.bind(runtime())
    pace = Pace(d)
    pace.queue = OUT/"temperature.json"
    reader = Readout(TARGET,classifier(TARGET))
    probe = load_probe(SEEDS[0],TARGET)
    heads,_ = reload_heads()
    checked = []
    worst = 0
    changes = total = 0
    for tag,row in scores().items():
        full = unpack(source_path(tag))
        x = load_input(d,raw,tag,full)
        loc = {k:j for j,k in enumerate(full["ids"])}
        for i in np.linspace(0,len(row["ids"])-1,3,dtype=int):
            pace()
            img_id = row["ids"][i]
            j = loc[img_id]
            a = torch.from_numpy(x[j:j+1]).to(DEV)
            f,z = reader(a)
            _,maps = reader.net.forward_with_stages(a)
            mid = maps[2].mean((-2,-1))
            change = reader(op.mirror(a,probe))[0]-f
            assert z.argmax().item()==row["pred"][i]
            for seed in P["seeds"]:
                key = f"match_{seed}"
                left,right = heads["match",seed]
                value = 1-torch.nn.functional.cosine_similarity(left(mid),right(change)).item()
                ref = row[key][i]
                worst = max(worst,abs(value-ref))
                for mode in ["same",str(row["fold"][i])]:
                    limit = limits[key][mode]
                    changes += int((ref>limit)!=(value>limit))
                    total += 1
            checked.append((tag,int(img_id)))
    result = dict(n=len(checked),total=total,changes=changes,worst=float(worst))
    print(result)
    check(changes==0 and worst<0.001,"single image mismatch")
    write(OUT/"replay.json",dict(**result,at=stamp(),rows=checked))


if __name__=="__main__":
    run()
