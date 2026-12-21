"""Render the two-page experiment note from the saved receipts and test metrics."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

matplotlib.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans"})
HERE=Path(__file__).resolve().parent
RUNS=HERE/"runs" if (HERE/"runs/results.json").exists() else HERE/"results"
REPORT=HERE.parents[1]/"documents/report/ucf_paper_sbi.pdf"
NAVY,TEAL,SLATE,PALE,GOLD="#132F47","#006F69","#455D73","#E2F4F0","#AD4B1B"
MAIN=("Celeb-DF-v2","DeepFakeDetection","DFDC")
LABELS={"Celeb-DF-v2":"Celeb-DF v2","DeepFakeDetection":"DFD","DFDC":"DFDC",
        "UADFV":"UADFV","DFDCP":"DFDC Preview","FaceForensics++":"FF++ c23 test"}

def fmt(value):
    return f"{value:.2f}".replace(".",",")

def delta(value):
    return f"{value:+.2f}".replace(".",",")

def pct(value):
    return fmt(100*value)

def text(x,y,s,sz=10,c=NAVY,b=False,align='left',**kwargs):
    ax.text(x,y,s,fontsize=sz,ha=align,va='top',color=c,weight='bold' if b else 'normal',
            linespacing=1.5,**kwargs)

def box(x,y,w,h,color):
    ax.add_patch(Rectangle((x,y),w,h,color=color,linewidth=0))

def page(n,title,section):
    global ax
    fig=plt.figure(figsize=(8.27,11.69))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,595),ylim=(842,0))
    ax.axis('off')
    box(0,0,595,7,TEAL)
    text(38,29,"UCF    /    THÍ NGHIỆM 05",9,TEAL,True)
    text(557,29,section,9,SLATE,True,"right")
    text(38,57,title,20,NAVY,True)
    box(38,795,519,1,"#C9D4DE")
    text(38,809,"FF++ c23    /    Xception    /    21.12.2026",8,SLATE)
    text(557,809,f"{n}   /   2",8,SLATE,True,"right")
    return fig

def table(y,header,rows,positions,highlight=None):
    for i,row in enumerate([header]+rows):
        top=y+25*i
        box(38,top,519,25,NAVY if i==0 else PALE if i==highlight else "#F0F5F8" if i%2 else "white")
        for j,(value,x) in enumerate(zip(row,[48]+positions)):
            text(x,top+7,value,9,"white" if not i else TEAL if i==highlight else NAVY,
                 i==0 or i==highlight,"right" if j else "left")

def results(r):
    m=r["macro"]
    sbi=m["sbi"]["auc"]
    change=m["sbi_change_pp"]["auc"]
    fig=page(1,"UCF và ảnh tự ghép trên dữ liệu ngoài","KẾT QUẢ")
    text(38,102,"Chỉ số chính là trung bình AUC theo ảnh của Celeb-DF v2, DFD và DFDC. Mỗi tập có\ntrọng số 1/3. Mục tiêu 90,80% cao hơn kết quả FF-ALL của bài báo 5 điểm phần trăm.")
    for i,(caption,number) in enumerate([("UCF công bố","85,80%"),("Tái lập mới",pct(m["paper"]["auc"])+"%"),
                                       ("Tái lập + SBI",pct(sbi)+"%")]):
        x=38+176*i
        box(x,146,167,65,PALE if i==2 else "#F0F5F8")
        text(x+12,157,caption,9,SLATE,True)
        text(x+12,176,number,17,TEAL if i==2 else NAVY,True)
    text(38,233,"AUC theo ảnh trên 251.077 ảnh từ 8.651 video (%)",12,TEAL,True)
    rows=[]
    for k in [*MAIN,"macro"]:
        v=r["datasets"][k] if k!="macro" else m
        ref=v.get("published_ucf_auc",r["published_auc"])
        rows.append([LABELS.get(k,"Trung bình"),pct(ref),pct(v["previous_ucf"]["auc"]),
                     pct(v["paper"]["auc"]),pct(v["sbi"]["auc"]),delta(v["sbi_change_pp"]["auc"])])
    table(257,["Dữ liệu","Bài báo","UCF cũ","Tái lập","+ SBI","Δ SBI"],rows,[206,292,376,459,546],4)
    text(38,394,"UCF cũ dùng DeepfakeBench của thí nghiệm 01. Cột Δ SBI là chênh lệch theo điểm phần\ntrăm so với bản tái lập mới. Các chênh lệch được tính trước khi làm tròn.",9.3,SLATE)
    ll,hh=m["sbi_change_ci95_pp"]["auc"]
    text(38,444,"Khoảng cách tới mục tiêu",12,TEAL,True)
    text(38,469,f"Thêm SBI làm AUC trung bình thay đổi {delta(change)} điểm. Khoảng bootstrap 95% cho\nchênh lệch là [{delta(ll)}, {delta(hh)}] điểm. So với UCF công bố, mô hình SBI chênh\n{delta(m['gap_vs_published_pp']['sbi'])} điểm. So với mục tiêu 90,80%, chênh lệch là {delta(r['sbi_minus_target_pp'])} điểm.")
    text(38,536,"Các chỉ số bổ sung trên ba tập chính (%)",12,TEAL,True)
    fields=["acc","balanced_acc","recall_real","recall_fake","video_auc"]
    rows=[[label]+[pct(m[k][metric]) for metric in fields]
          for k,label in [("previous_ucf","UCF cũ"),("paper","Tái lập"),("sbi","Tái lập + SBI")]]
    table(562,["Cấu hình","ACC","ACC CB","Thật","Giả","AUC video"],rows,[190,276,355,435,546])
    text(38,676,"ACC dùng ngưỡng xác suất 0,5. ACC CB là trung bình tỷ lệ nhận đúng hai lớp thật và giả.\nAUC video dùng trung bình xác suất của các ảnh cùng video. Bootstrap ghép cặp lấy\nmẫu lại theo video trong mỗi lớp 1.000 lần. Phép đo này chưa phản ánh biến động giữa\ncác lần huấn luyện. Mỗi cấu hình chạy một lần.",9.5,SLATE)
    ensemble=json.loads((RUNS/"ensemble.json").read_text())["macro"]
    text(38,750,f"Thử thêm sau khi xem kết quả. Lấy trung bình đều logit của hai mô hình đạt {pct(ensemble['auc'])}% AUC\nvà {pct(ensemble['acc'])}% ACC. Cách này cần hai lượt suy luận cho mỗi ảnh.",9,TEAL,True)
    return fig

def protocol(r):
    fig=page(2,"Kiểm soát dữ liệu và chọn checkpoint","PHƯƠNG PHÁP")
    text(38,105,"AUC validation FF++ c23 qua các epoch (%)",12,TEAL,True)
    chart=fig.add_axes([.135,.661,.775,.164])
    for k,label,c in [("paper","Tái lập",NAVY),("sbi","Tái lập + SBI",TEAL)]:
        rows=[json.loads(line) for line in (RUNS/k/("train.jsonl" if RUNS.name=="results" else "train.log")).read_text().splitlines() if line.startswith("{")]
        vals=[e for e in rows if e["event"]=="validation"]
        xs=[v["epoch"]-1+v["batch"]/5744 for v in vals]
        ys=[100*v["auc"] for v in vals]
        chart.plot(xs,ys,".-",lw=1.5,color=c,label=label)
        idx=np.argmax(ys)
        chart.plot(xs[idx],ys[idx],marker="*",ms=12,color=c)
    chart.set_xticks(range(1,10))
    chart.tick_params(labelsize=8,colors=SLATE)
    chart.spines[["right","top"]].set_visible(False)
    chart.grid(axis="y",alpha=.25)
    chart.legend(fontsize=8,ncol=2,loc="lower right",framealpha=.9)
    text(38,303,"Dấu sao chỉ checkpoint có AUC validation cao nhất. Tái lập đạt 98,27% cuối epoch 2\nvà dừng sau 6 epoch. SBI đạt 98,46% giữa epoch 9, dừng cuối epoch 9. Hai checkpoint\nđã được khóa trước khi chấm trên các tập test.",9.5,SLATE)
    text(38,367,"Kiểm tra bổ sung, tách khỏi trung bình chính (%)",12,TEAL,True)
    rows=[]
    for k in ("FaceForensics++","UADFV","DFDCP"):
        d=r["datasets"][k]
        rows.append([LABELS[k],str(d["videos"]),str(d["frames"]),pct(d["paper"]["auc"]),
                     pct(d["sbi"]["auc"]),delta(d["sbi_change_pp"]["auc"])])
    table(392,["Tập test","Video","Ảnh","Tái lập","+ SBI","Δ SBI"],rows,[202,278,371,456,546])
    text(38,506,"Chỉ tính các video có ảnh khuôn mặt. FF++ c23 khác mức nén c40 trong bảng 3 bài gốc.\nDFDC Preview dùng phân vùng test trong kho dữ liệu. UADFV có 49 cặp video.",9.2,SLATE)
    text(38,550,"Hai thay đổi cần phân biệt",12,TEAL,True)
    text(38,575,"1. Tái lập theo phụ lục UCF. Hai bộ mã hóa dừng ở block 12, đầu ra 1.024 kênh. Mỗi\nnhánh dấu vết có ba lớp 512 kênh rồi giảm còn 256. Bộ giải mã dùng hai tầng AdaIN.\nChiều ẩn bộ giải mã và một số tham số tăng cường dữ liệu là lựa chọn triển khai.",9.6)
    text(38,636,"2. Thêm Self-Blended Images (SBI). Khoảng một nửa số cặp huấn luyện dùng ảnh thật\nvà một phiên bản tự ghép từ chính ảnh đó. Đầu phân loại phương pháp có thêm một lớp.\nKhông dùng landmarks khi dự đoán. Danh sách ảnh gốc của tác giả chưa xác định, nên\nso sánh với điểm công bố chỉ mang tính tham chiếu.",9.6)
    text(38,723,"Yan và cộng sự, UCF, ICCV 2023 · Bảng 1, hình 3–4 và phụ lục.",8.6,TEAL,True,
         url="https://openaccess.thecvf.com/content/ICCV2023/papers/Yan_UCF_Uncovering_Common_Features_for_Generalizable_Deepfake_Detection_ICCV_2023_paper.pdf")
    text(38,746,"Shiohara & Yamasaki, Detecting Deepfakes With Self-Blended Images, CVPR 2022 · Mục 3.",8.6,TEAL,True,
         url="https://openaccess.thecvf.com/content/CVPR2022/papers/Shiohara_Detecting_Deepfakes_With_Self-Blended_Images_CVPR_2022_paper.pdf")
    return fig


if __name__=="__main__":
    results_data=json.loads((RUNS/"results.json").read_text())
    with PdfPages(REPORT,metadata={"Title":"UCF và SBI · Thí nghiệm 05"}) as doc:
        for draw in [results,protocol]:
            fig=draw(results_data)
            doc.savefig(fig)
            plt.close(fig)
