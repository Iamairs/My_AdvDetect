"""Where do dynamic scores add evidence beyond a normal margin and static distance?"""
from analyze99 import RUNS, np, load_scores, check, panels, summary_groups, save, indices, S
from compare91 import equal_sides
from inputs91 import FIELDS

DEST = RUNS["r098"]/"对比"
lists = {"source":(RUNS["r098"],["md_signed","low_margin"]),
         "plain":(RUNS["r099"]/"无网络消融",["scaled_3","scaled_uncentered_3","scaled_21"]),
         "flow":(RUNS["r099"],["deviation_3","deviation_21"])}
names = [n for _,cols in lists.values() for n in cols]


def main():
    inputs,identity,data = {},None,{}
    for label,(dest,cols) in lists.items():
        lock,bank = load_scores(dest)
        if identity is None:
            identity = bank
        loc = [lock["methods"].index(k) for k in cols]
        inputs[label]={}
        for tag,r in bank.items():
            for k in FIELDS:
                np.testing.assert_array_equal(r[k],identity[tag][k])
            inputs[label][tag] = r["values"][:,loc]
    for tag in identity:
        data[tag] = np.column_stack([inputs[k][tag] for k in lists])
    normal = data["normal"]
    cut = indices(normal,S["alpha"])
    quiet = (normal[:,:2]<=cut[:2]).all(1)
    attr = ((normal>cut)&quiet[:,None]).sum(0)
    check((attr[:2]==0).all(),"normal reference")
    groups,rows = {},[]
    for s,t,g in panels():
        x = data[g]
        keep = (x[:,:2] <= cut[:2]).all(1)
        i,j,w = equal_sides(x[:,:2],normal[:,:2],20)
        delta = x[i,None,:]-normal[j]
        wins = (((delta>0)+.5*(delta==0))*w[:,:,None]).sum(1)
        groups[s,t] = (len(x),keep.sum(),(x[keep]>cut).sum(0),wins)
    for s,t,attacks in [(s,t,[t]) for s,t,_ in panels()]+list(summary_groups()):
        n,m,hits,wins = zip(*[groups[s,k] for k in attacks])
        w = np.concatenate(wins)
        for j,name in enumerate(names):
            hit = int(np.sum(hits,axis=0)[j])
            rows.append(dict(source=s,conditions=t,method=name,n=sum(n),both_quiet=sum(m),
                             detected=hit,normal_quiet=quiet.sum(),normal_fp=attr[j],
                             matched=len(w),above=w[:,j].mean() if len(w) else ""))
            if t in ("eight","six") and name in ("scaled_3","scaled_uncentered_3"):
                print(s,t,name,sum(m),hit,quiet.sum(),attr[j],len(w),round(w[:,j].mean(),4))
    save(DEST/"silent.csv",rows)


if __name__=="__main__":
    main()
