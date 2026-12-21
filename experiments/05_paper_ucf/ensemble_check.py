"""Exploratory late fusion with no fitting or domain-dependent weights."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from scipy.special import expit

from summarize import RUNS, VARIANTS, EXTERNAL, DATASETS, VAL, TARGET, PAPER_AVG
from evaluate import load
from compare import bootstrap


def main():
    result = dict(note="Exploratory equal-logit mean after reviewing single-model results.",
                  datasets={}, primary=list(EXTERNAL))
    rng=np.random.default_rng(1024)
    draws=[]
    for name in DATASETS:
        d=load(RUNS,name)
        y,g=d["labels"],d["groups"]
        margin=np.mean([d[v].astype(float) for v in VARIANTS],axis=0)
        probability=expit(margin)
        video_score=np.bincount(g,weights=probability)/np.bincount(g)
        video_y=np.bincount(g,weights=y)/np.bincount(g)
        result["datasets"][name]=dict(auc=float(roc_auc_score(y,margin)),
                video_auc=float(roc_auc_score(video_y,video_score)),
                acc=float((y==(margin>0)).mean()),
                balanced_acc=float(balanced_accuracy_score(y,margin>0)))
        if name in EXTERNAL:
            draws.append(bootstrap(y,g,d["paper"],margin,rng))
    result["macro"]={k:float(np.mean([result["datasets"][n][k] for n in EXTERNAL]))
                     for k in result["datasets"][VAL]}
    result["auc_vs_reproduction_ci95_pp"]=(100*np.quantile(np.mean(draws,axis=0)[:,2],[.025,.975])).tolist()
    result["auc_vs_published_pp"]=100*(result["macro"]["auc"]-PAPER_AVG)
    result["target_reached"]=result["macro"]["auc"]>=TARGET
    (RUNS/"ensemble.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)


if __name__=="__main__":
    main()
