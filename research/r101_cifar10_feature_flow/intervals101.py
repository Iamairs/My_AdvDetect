"""Stratified paired bootstrap over CIFAR image IDs. Do not resample attacks independently."""
from unittest.mock import patch
from audit101 import EVAL, ANALYSIS, TAGS, SOURCES, load
from base101 import P, DS, NAME, OUT, HERE, np, save, digest, write
import intervals88


def main():
    methods,fixed,roc,data = load()
    pairs = [tuple(pair) for pair in ANALYSIS["pairs"]]
    cols = sorted(set(ANALYSIS["titles"]) | {m for pair in pairs for m in pair})
    ix = [methods.index(m) for m in cols]
    tests = [(m,"") for m in cols]+pairs
    output = []
    for source in SOURCES:
        series = {"normal":data[NAME,"normal"], **{tag:data[source,tag] for tag in TAGS}}
        packs = {tag:dict(ids=g["ids"],scene=g["scene"],label=g["label"],values=g["values"][:,ix])
                 for tag,g in series.items()}
        with patch.object(intervals88,"B",P["bootstrap"]):
            estimates = intervals88.estimates(DS,packs,cols,fixed[ix])
        for metric in ("auc","tpr5","tpr","fpr"):
            for a,b in tests:
                dist = estimates["three",a,metric]
                if b:
                    dist = dist-estimates["three",b,metric]
                low,high = np.percentile(dist[1:],[2.5,97.5])
                output.append(dict(source=source,method=a,subtract=b,metric=metric,
                                   value=dist[0],low=low,high=high))
                if metric=="tpr5" and (a,b) in (("flow","end"),("channel_mse","flow"),("flow","regression"),
                                                 ("local_raw","matrix"),("flow_3","channel_mse")):
                    print(source,a,b,np.round(100*np.array([dist[0],low,high]),2),flush=True)
    path = OUT/"intervals.csv"
    save(path,output)
    write(OUT/"intervals.json",dict(evaluation=digest(EVAL),config=P["bootstrap"],
          analysis=digest(HERE/"分析.yaml"),code=digest(HERE/"intervals101.py"),
          upstream=digest(intervals88.HERE/"intervals88.py"),table=digest(path)))
    print("intervals",len(output),digest(path),flush=True)


if __name__=="__main__":
    main()
