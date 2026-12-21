"""Build the Vietnamese PDF from the measured results with Matplotlib."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from evaluate import EXTERNAL, HEADS, HERE

matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
NAVY, TEAL, GREY, RED = "#152F46", "#006E69", "#43596B", "#AB3B24"
PALE, LIGHT = "#E6F5F1", "#F1F5F8"
NAMES = ["Celeb-DF v2", "DFD", "DFDC"]
LABELS = ["UCF gốc", "TB cục bộ", "WILDCAT", "Kết hợp"]
REPORT = HERE.parents[1] / "documents/report/ucf_wildcat.pdf"


def read(path):
    return json.loads((HERE / path).read_text())


def txt(x, y, msg, size=10, color=NAVY, bold=False, align="left", **kw):
    ax.text(x, y, msg, fontsize=size, color=color, va="top", ha=align,
            weight="bold" if bold else "normal", linespacing=1.5, **kw)


def box(x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, color=color, linewidth=0))


def page(n, title, topic):
    global ax
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 595)
    ax.set_ylim(842, 0)
    ax.axis("off")
    box(0, 0, 595, 7, TEAL)
    txt(39, 32, "UCF    /    THÍ NGHIỆM 03", 9, TEAL, True)
    txt(556, 32, topic.upper(), 9, GREY, True, "right")
    txt(39, 59, title, 21, NAVY, True)
    box(39, 800, 517, 1, "#C6D5DA")
    txt(39, 812, "FF++ c23    /    20.12.2026", 8, GREY)
    txt(556, 812, f"{n}   /   3", 8, GREY, True, "right")
    return fig


def table(y, columns, rows, right, height=24, emphasis=(), size=9):
    for i, row in enumerate([columns] + rows):
        top = y + i * height
        box(39, top, 517, height, NAVY if i == 0 else PALE if i in emphasis
            else LIGHT if i % 2 else "white")
        for j, value in enumerate(row):
            txt(([48] + right)[j], top + (height - size) / 2 - 1, value, size,
                "white" if i == 0 else TEAL if i in emphasis else NAVY,
                i == 0 or i in emphasis, "right" if j else "left")


def percent(value):
    return f"{value*100:.2f}".replace(".", ",")


def change(value):
    return f"{value*100:+.2f}".replace(".", ",")


def first():
    fig = page(1, "Từ dấu vết chung đến điểm từng vùng", "Kiến trúc")
    txt(39, 104, "Mục tiêu", 13, TEAL, True)
    txt(39, 127, "Tăng ít nhất 5 điểm phần trăm ACC trung bình trên ba bộ test ngoài. Kiểm tra thêm\nAUC, độ chính xác cân bằng và một bộ dữ liệu riêng để đánh giá khả năng tổng quát hóa.")
    txt(39, 180, "UCF học gì?", 13, TEAL, True)
    txt(39, 205, "Hai bộ mã hóa Xception độc lập tách nội dung khuôn mặt và dấu vết giả mạo. Nhánh\nđặc thù phân biệt phương pháp làm giả. Nhánh chung phân biệt thật và giả. Khi huấn\nluyện, bộ giải mã dùng AdaIN để tái tạo ảnh với dấu vết gốc hoặc hoán đổi.")
    box(39, 267, 517, 45, LIGHT)
    txt(51, 279, "L = CE chung + 0,1 × CE đặc thù + 0,3 × L tái tạo + 0,05 × L tương phản", 10, NAVY, True)
    txt(39, 334, "Thay đổi ở nhánh chung khi suy luận", 13, TEAL, True)
    box(39, 364, 517, 37, NAVY)
    txt(297, 376, "Ảnh RGB 256 × 256    →    Xception    →    bản đồ chung 256 × 8 × 8", 10, "white", True, "center")
    for x in (164, 430):
        ax.annotate("", (x, 423), (x, 401), arrowprops=dict(arrowstyle="->", color=GREY))
    for x, color, label, desc in [(39, LIGHT, "UCF gốc", "Trung bình 64 vùng → MLP\n→ chênh lệch logit g"),
                                   (305, PALE, "WILDCAT", "MLP dùng chung cho 64 vùng\n→ 64 chênh lệch logit → điểm w")]:
        box(x, 424, 251, 76, color)
        txt(x+125, 436, label, 11, TEAL, True, "center")
        txt(x+125, 458, desc, 9.5, NAVY, False, "center")
    txt(39, 520, "Mỗi điểm cục bộ bằng logit giả trừ logit thật. Gọi T và B là trung bình của 16 điểm cao\nnhất và 16 điểm thấp nhất. Điểm WILDCAT là w = (T + 0,25 × B) / 1,25. Bản kết hợp\ndùng (g + w) / 2. Điểm lớn hơn 0 được phân loại là giả.")
    txt(39, 587, "Đây là cách áp dụng phép gộp không gian ở công thức (3) của WILDCAT vào UCF.\nMô hình giữ nguyên trọng số, dùng một bản đồ chênh lệch và chuẩn hóa thang điểm.\nCác hệ số trên là lựa chọn của thí nghiệm này.")
    txt(39, 655, "Đối chiếu với bài gốc", 12, TEAL, True)
    txt(39, 678, "UCF thử FF-ALL và bốn lần bỏ một phương pháp làm giả. Các bảng 4–7 kiểm tra tách\nđặc trưng, đa nhiệm, loss tương phản, bộ giải mã và backbone. AUC trung bình FF-ALL\ntính từ ba ô bảng 1 là 85,80%. Lần tái lập đạt 75,64% trên danh sách ảnh cục bộ.", 9.5)
    txt(39, 747, "Yan và cộng sự, UCF, ICCV 2023 · Hình 3–4, bảng 1, 3–7 và phụ lục.", 8.5, GREY,
        url="https://openaccess.thecvf.com/content/ICCV2023/html/Yan_UCF_Uncovering_Common_Features_for_Generalizable_Deepfake_Detection_ICCV_2023_paper.html")
    txt(39, 767, "Durand và cộng sự, WILDCAT, CVPR 2017 · Mục 3, công thức (3).", 8.5, GREY,
        url="https://openaccess.thecvf.com/content_cvpr_2017/papers/Durand_WILDCAT_Weakly_Supervised_CVPR_2017_paper.pdf")
    return fig


def second(primary, auc_ci):
    fig = page(2, "Kết quả trên ba bộ dữ liệu ngoài", "Checkpoint FF-ALL ban đầu")
    macro = primary["macro"]
    base, wild = macro["ucf"], macro["wildcat"]
    delta = wild["acc"] - base["acc"]
    txt(39, 105, "251.077 ảnh từ 8.651 video. Mỗi bộ dữ liệu có trọng số 1/3. Cả bốn cách tính điểm\ndùng đúng cùng ảnh và checkpoint. Ngưỡng xác suất cố định là 0,5.", 10)
    for i, (label, value) in enumerate([("ACC ban đầu", percent(base["acc"]) + "%"),
                                      ("ACC WILDCAT", percent(wild["acc"]) + "%"),
                                      ("Chênh lệch ACC", change(delta) + " điểm")]):
        x = 39 + i * 175
        box(x, 157, 167, 66, PALE if i == 2 else LIGHT)
        txt(x+12, 168, label, 9, GREY, True)
        txt(x+12, 187, value, 17, TEAL if i == 2 else NAVY, True)
    txt(39, 246, "ACC và AUC theo bộ dữ liệu (%)", 12, TEAL, True)
    rows = []
    for ds, label in zip(EXTERNAL, NAMES):
        result = primary["datasets"][ds]
        rows.append([label] + [percent(result[h]["acc"]) for h in ["ucf","wildcat","hybrid"]] +
                    [percent(result[h]["auc"]) for h in ["ucf","wildcat","hybrid"]])
    table(270, ["Dữ liệu","ACC gốc","ACC W","ACC K","AUC gốc","AUC W","AUC K"], rows,
          [199, 265, 331, 413, 480, 545])
    txt(39, 374, "W = WILDCAT. K = kết hợp. Tất cả các cột trên đều tính theo ảnh.", 8.5, GREY)
    txt(39, 403, "Điểm trung bình và tỷ lệ nhận đúng từng lớp (%)", 12, TEAL, True)
    metrics = ["acc", "balanced_acc", "recall_real", "recall_fake", "auc", "video_auc"]
    rows = [[label] + [percent(macro[h][m]) for m in metrics] for h, label in zip(HEADS, LABELS)]
    table(428, ["Mô hình", "ACC", "ACC CB", "Thật", "Giả", "AUC", "AUC video"], rows,
          [196, 266, 330, 390, 450, 545], emphasis=(3,))
    txt(39, 560, "ACC CB là trung bình của tỷ lệ nhận đúng hai lớp. TB cục bộ lấy trung bình 64 điểm\nsau MLP. AUC video dùng trung bình xác suất của các ảnh thuộc cùng video.", 9, GREY)
    txt(39, 608, "Độ bất định của chênh lệch so với UCF gốc", 12, TEAL, True)
    rows = []
    for h, label in [("wildcat", "WILDCAT"), ("hybrid", "Kết hợp")]:
        ci = primary["paired_video_ci95_pp"]["macro"][h]
        values = [ci["acc"], ci["balanced_acc"], auc_ci[f"original_{h}_vs_single_ucf"]]
        rows.append([label] + [f"[{l:+.2f}  →  {r:+.2f}]".replace(".", ",") for l, r in values])
    table(632, ["Khoảng 95%", "Δ ACC", "Δ ACC CB", "Δ AUC"], rows, [271, 408, 545])
    txt(39, 720, "Bootstrap theo video, lấy mẫu riêng trong hai lớp và dùng chung mẫu cho các mô hình.\nĐơn vị là điểm phần trăm. Dùng 2.000 lần cho ACC và 1.000 lần cho AUC. Khoảng này\nchưa bao gồm biến động từ quá trình huấn luyện hay sự trùng danh tính giữa video.", 9.4, GREY)
    return fig


def third(primary, rerun, combined):
    fig = page(3, "Kiểm tra khả năng tổng quát hóa", "Phân tích bổ sung")
    txt(39, 105, "Hai lần huấn luyện và tổ hợp hai mô hình", 12, TEAL, True)
    txt(39, 128, "Checkpoint A được chọn theo AUC validation của lần chạy FF-ALL thứ hai, cùng seed\n1024, dừng ở epoch 6. Tổ hợp lấy trung bình logit của hai lần chạy trên từng ảnh.\nĐây là phân tích bổ sung sau khi đã xem một phần kết quả của lần đầu.", 9.6)
    rows = []
    for label, r in [("FF-ALL", primary), ("Lần A", rerun), ("Tổ hợp", combined)]:
        for head, method in [("ucf","gốc"), ("wildcat","W"), ("hybrid","K")]:
            metrics = r["macro"][head]
            rows.append([f"{label} · {method}"] + [percent(metrics[m]) for m in
                        ["acc","balanced_acc","auc","video_auc","val_acc_optimal_acc"]])
    table(194, ["Cấu hình", "ACC", "ACC CB", "AUC", "AUC video", "ACC đổi ngưỡng"],
          rows, [200, 275, 342, 435, 546], 21, (1,4,7), 8.8)
    txt(39, 416, "Cột cuối dùng ngưỡng tối đa hóa ACC trên 22.354 ảnh validation FF++, tính riêng cho\ntừng cấu hình. Tập validation có gần 80% ảnh giả. Thay đổi ngưỡng có thể tăng ACC\nkhi tỷ lệ giả cao, trong khi thứ tự xếp hạng của mô hình vẫn giữ nguyên.", 9.3, GREY)
    txt(39, 481, "Kiểm tra riêng trên UADFV (%)", 12, TEAL, True)
    rows = []
    for label, h in [("FF-ALL", read("holdout.json")["metrics"]),
                     ("Lần A", read("replicate/holdout.json")["metrics"]),
                     ("Tổ hợp", combined["extra_UADFV"])]:
        rows.append([label] + [percent(h[k][metric]) for metric in ["acc", "auc"]
                               for k in ["ucf", "wildcat", "hybrid"]])
    table(505, ["Mô hình","ACC gốc","ACC W","ACC K","AUC gốc","AUC W","AUC K"], rows,
          [199, 265, 331, 413, 480, 545], 22)
    txt(39, 606, "UADFV có 3.099 ảnh từ 49 cặp video thật và giả. Không có ảnh PNG trùng đồng thời\nkích thước tệp và CRC với 114.884 ảnh train trong kho FF++. Phép kiểm tra này chưa\nloại trừ trùng người hoặc video nguồn. Bộ này không tham gia trung bình ba tập.", 9.3, GREY)
    box(39, 677, 517, 102, PALE)
    txt(52, 691, "Tổ hợp K đạt mục tiêu ACC. Phần lớn mức tăng AUC đến từ việc dùng hai mô hình.", 9.5, TEAL, True)
    txt(52, 715, "So với FF-ALL gốc, tổ hợp K tăng 5,43 điểm ACC và 1,15 điểm AUC. So với tổ hợp\nUCF gốc cùng chi phí hai backbone, AUC chỉ tăng 0,08 điểm, khoảng 95% có chứa 0.\nACC trên UADFV giảm. WILDCAT làm tăng tỷ lệ báo nhầm ảnh thật là giả.", 9.4)
    return fig


if __name__ == "__main__":
    primary = read("results.json")
    auc_ci = read("auc_intervals.json")["delta_auc_ci95_pp"]["macro"]
    with PdfPages(REPORT, metadata={"Title": "UCF và WILDCAT · Thí nghiệm 03"}) as doc:
        for fig in [first(), second(primary, auc_ci),
                    third(primary, read("replicate/results.json"), read("ensemble/results.json"))]:
            doc.savefig(fig)
            plt.close(fig)
