"""Report fixed three-domain macro AUC with matched video bootstrap."""
import json
import numpy as np
from sklearn.metrics import roc_curve

from score import DATASETS, RUNS, VARIANTS, EXTERNAL, VAL, EXP3
from evaluate import load, measure
from compare import bootstrap, ESTIMATES, REPEATS

PUBLISHED = {"Celeb-DF-v2":.824,"DeepFakeDetection":.945,"DFDC":.805}
PAPER_AVG = sum(PUBLISHED.values())/len(PUBLISHED)
TARGET = PAPER_AVG + .05


def comparison(measures, draws, ref):
    delta = {m: 100*(v-measures["paper"][m]) for m,v in measures["sbi"].items()}
    ci = {m: (100*np.quantile(draws[:,i],[.025,.975])).tolist() for i,m in enumerate(ESTIMATES)}
    result = dict(measures,sbi_change_pp=delta,sbi_change_ci95_pp=ci)
    if ref is not None:
        result.update(published_ucf_auc=ref,gap_vs_published_pp={k:100*(v["auc"]-ref) for k,v in measures.items()})
    return result


def main():
    validation=load(RUNS,VAL)
    info = {k:json.loads((RUNS/k/"trained.json").read_text()) for k in VARIANTS}
    thresholds={}
    for k in VARIANTS:
        fpr,tpr,cuts=roc_curve(validation["labels"],validation[k])
        thresholds[k]=float(cuts[np.argmax(tpr-fpr)])
    report=dict(published_auc=PAPER_AVG, target_auc=TARGET, checkpoints=info,
                balanced_validation_cutoffs=thresholds, bootstrap_repeats=REPEATS,datasets={})
    draws=[]
    rng=np.random.default_rng(1024)
    for name in DATASETS:
        d=load(RUNS,name)
        np.testing.assert_array_equal(d["checkpoints"],[info[k]["checkpoint_sha256"] for k in VARIANTS])
        y,g=d["labels"],d["groups"]
        measured = {k:measure(y,g,d[k],thresholds[k]) for k in VARIANTS}
        if name==VAL:
            for k in VARIANTS:
                if abs(measured[k]["auc"]-info[k]["validation_auc"])>.0001:
                    raise ValueError(f"Could not reproduce {k} validation AUC")
        if name in EXTERNAL:
            previous=json.loads((EXP3/"results.json").read_text())
            if str(d["manifest"])!=previous["data"][name]["manifest_sha256"]:
                raise ValueError(f"Mismatched baseline manifest for {name}")
            measured["previous_ucf"]={key:val for key,val in previous["datasets"][name]["ucf"].items()
                                      if not key.startswith("val_")}
        dist=bootstrap(y,g,d["paper"],d["sbi"],rng,d["pairs"] if name=="UADFV" else None)
        if name in EXTERNAL:
            draws.append(dist)
        report["datasets"][name]=dict(comparison(measured,dist,PUBLISHED.get(name)),
                                      frames=len(y), videos=len(np.unique(g)))
    macro={k:{metric:float(np.mean([report["datasets"][name][k][metric] for name in EXTERNAL]))
              for metric in report["datasets"][EXTERNAL[0]][k]} for k in (*VARIANTS,"previous_ucf")}
    report["macro"]=comparison(macro,np.mean(draws,axis=0),PAPER_AVG)
    report["target_reached"]=macro["sbi"]["auc"]>=TARGET
    report["sbi_minus_target_pp"]=100*(macro["sbi"]["auc"]-TARGET)
    (RUNS/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report["macro"],indent=2))
    lines=["# Kết quả UCF và UCF + SBI", "",
           "AUC và ACC theo khung hình, đơn vị %. Điểm thay đổi so với bản tái lập mới.", "",
           "| Bộ dữ liệu | AUC paper | AUC tái lập | AUC + SBI | Δ AUC | ACC tái lập | ACC + SBI |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name in [*EXTERNAL,"macro","FaceForensics++","UADFV","DFDCP",VAL]:
        r=report["macro"] if name=="macro" else report["datasets"][name]
        pub=f'{r["published_ucf_auc"]*100:.2f}' if "published_ucf_auc" in r else "—"
        label={"macro":"**Trung bình ba tập ngoài**","FaceForensics++":"FF++ c23 test"}.get(name,name)
        lines.append(f'| {label} | {pub} | {100*r["paper"]["auc"]:.2f} | {100*r["sbi"]["auc"]:.2f} | '
                     f'{r["sbi_change_pp"]["auc"]:+.2f} | {100*r["paper"]["acc"]:.2f} | {100*r["sbi"]["acc"]:.2f} |')
    lo,hi=report["macro"]["sbi_change_ci95_pp"]["auc"]
    lines+=["",f'Mục tiêu 90,80% AUC. Bản SBI chênh {report["sbi_minus_target_pp"]:+.2f} điểm so với mục tiêu.',
            f'Khoảng bootstrap 95% cho thay đổi AUC của SBI so với tái lập mới là [{lo:+.2f}, {hi:+.2f}] điểm.',
            "Chỉ chọn checkpoint theo FF++ validation. Mỗi cấu hình train một lần. Danh sách ảnh chính xác trong paper chưa được công bố trong tài liệu đang có."]
    (RUNS/"results.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
