"""Verify the last quick check, including a hand-computed leave-one-out expression."""
import numpy as np
import torch

from core059 import source, digest, setup, check, write
from pilot059 import SCORES
from shared059 import ART, J, TraceNet, score, agreement
from verify059 import verify_results


def main():
    setup()
    d=source()
    primary, last = d.read_pack(SCORES), d.read_pack(ART/"scores.npz")
    for tag in ("ids","label","fold","scene","tag","success"):
        check(np.array_equal(primary[tag],last[tag]),tag)
    total = verify_results(last,ART/"precheck.csv")
    params = torch.load(ART/"model.pt",map_location="cpu",weights_only=True)
    net = TraceNet().eval()
    net.load_state_dict(params["model"])
    x = torch.rand(2,1,128,128)
    with torch.no_grad():
        hidden = net(x)
        changed = x.clone()
        side = x.shape[-1]//J["regions"]
        changed[:,:,0:side,0:side] = 0
        test = net(changed)
        torch.testing.assert_close(hidden[:,1:],test[:,1:])
        direct = []
        for i in range(hidden.shape[1]):
            context = torch.cat([hidden[:,:i],hidden[:,i+1:]],1)
            direct.append((context.mean(1)*hidden[:,i]).mean(1))
        torch.testing.assert_close(agreement(hidden),torch.stack(direct,1).mean(1))
        torch.testing.assert_close(score(hidden),score(hidden.flip(1)))
    print("shared checks",total,len(last["ids"]))
    write(ART/"audit.json",dict(script=digest(__file__),rows=total,data=digest(ART/"scores.npz"),
                                panel=digest(SCORES)))


if __name__=="__main__":
    main()
