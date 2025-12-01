!pip -q install ultralytics openpyxl

from pathlib import Path
import os, glob, yaml
import pandas as pd
from collections import Counter
import numpy as np

from ultralytics import YOLO
import torch

def step(i, n, msg):
    print(f"\n[{i}/{n}] {msg}")

TOTAL_STEPS = 9

from google.colab import files

print(" Odaberi ZIP sa svojim datasetom (npr. TEST1.zip)...")
uploaded = files.upload()

zip_name = list(uploaded.keys())[0]
print(" Uploadano:", zip_name)

DATASET_ROOT = "/content/datasets"
os.makedirs(DATASET_ROOT, exist_ok=True)

print(f" Raspakiravam {zip_name} u {DATASET_ROOT} ...")
!unzip -q "$zip_name" -d "$DATASET_ROOT"
print(" Raspakirano.")

root = Path(DATASET_ROOT)
data_yaml_list = list(root.rglob("data.yaml"))

if not data_yaml_list:
    raise FileNotFoundError("Nisam našao nijedan data.yaml ispod /content/datasets!")

print("\n Pronađeni data.yaml fajlovi:")
for i, p in enumerate(data_yaml_list):
    print(f"[{i}] {p}")

DATA_YAML = data_yaml_list[0]
print("\n Koristim DATA_YAML =", DATA_YAML)

DO_TRAIN       = True
DO_GRID_SEARCH = True

SPLIT     = "val"
CONF_TH   = 0.5
IOU_TH    = 0.6

IOU_VALUES  = [0.40, 0.50, 0.60, 0.70, 0.80]
CONF_VALUES = np.arange(0.05, 0.96, 0.05)

step(2, TOTAL_STEPS, "Provjeravam data.yaml i strukturu dataseta...")

if not DATA_YAML.exists():
    raise FileNotFoundError(f"data.yaml ne postoji na: {DATA_YAML}")

with open(DATA_YAML, "r") as f:
    y = yaml.safe_load(f)

print("   Ključevi u data.yaml:", list(y.keys()))
print("   Train path (iz yaml):", y.get("train"))
print("   Val path   (iz yaml):", y.get("val") or y.get("valid"))
print("   Test path  (iz yaml):", y.get("test"))

yaml_base = DATA_YAML.parent
print("   Root folder dataseta (yaml_base):", yaml_base)

step(3, TOTAL_STEPS, "Pripremam model (trenutne težine ili trening)...")

device_id = 0 if torch.cuda.is_available() else "cpu"
print(f"   Uređaj: {device_id}")

found_runs = sorted(glob.glob("runs/detect/train*/weights/best.pt"), key=os.path.getmtime)
latest_best = Path(found_runs[-1]) if found_runs else None

if DO_TRAIN:
    print("   Pokrećem trening (YOLOv8s) na LOKALNOM skupu (SAMO train slike)...")
    model = YOLO("yolov8s.pt")
    results_train = model.train(
        data=str(DATA_YAML),
        imgsz=608,
        epochs=100,
        patience=0,
        batch=8,
        device=device_id,
        optimizer='AdamW',
        lr0=0.003, lrf=0.01, weight_decay=0.0005,
        warmup_epochs=3, cos_lr=True,
        mosaic=0.0, mixup=0.0,
        hsv_h=0.015, hsv_s=0.30, hsv_v=0.30,
        fliplr=0.20, degrees=0.0, translate=0.10, scale=0.50, shear=0.0,
        seed=42, cache=True, workers=2,
        val=False
    )
    WEIGHTS = results_train.save_dir / "weights" / "best.pt"
    print(f"    Trening gotov. Težine: {WEIGHTS}")
else:
    if latest_best is None:
        raise FileNotFoundError("Nema pronađenih 'best.pt' u runs/detect/train*/weights/")
    WEIGHTS = latest_best
    print(f"    Preskačem trening. Koristim težine: {WEIGHTS}")

model = YOLO(str(WEIGHTS))

step(4, TOTAL_STEPS, f"Validacija s početnim parametrima (conf={CONF_TH}, IoU={IOU_TH})...")

results_ref = model.val(
    data=str(DATA_YAML),
    split=SPLIT,
    conf=CONF_TH,
    iou=IOU_TH,
    verbose=False,
    plots=True
)

print(f"    Rezultati početne validacije: {results_ref.save_dir}")
print("    U tom folderu nađi npr. 'val_batch0_pred.jpg' (početni parametri).")

step(5, TOTAL_STEPS, "Dohvaćam per-class P/R za početne parametre...")

metrics_ref = results_ref.box
names      = results_ref.names
num_classes = len(names)

try:
    P_per_cls_ref = metrics_ref.p
    R_per_cls_ref = metrics_ref.r
except AttributeError:
    P_per_cls_ref = getattr(metrics_ref, "precisions", None)
    R_per_cls_ref = getattr(metrics_ref, "recalls",    None)
    if P_per_cls_ref is None or R_per_cls_ref is None:
        raise RuntimeError("Ova verzija 'ultralytics' nema .p/.r (precisions/recalls).")

print(f"    Broj klasa: {num_classes}")

step(6, TOTAL_STEPS, "Brojim GT (stvarne) objekte iz .txt label datoteka...")

if SPLIT in ["val", "valid"]:
    split_dir_name = "valid"
else:
    split_dir_name = SPLIT

images_dir_abs = (yaml_base / split_dir_name / "images").resolve()
labels_dir_abs = (yaml_base / split_dir_name / "labels").resolve()

print(f"    images_dir (ABS): {images_dir_abs}")
print(f"    labels_dir (ABS): {labels_dir_abs}")

if not labels_dir_abs.exists():
    raise FileNotFoundError(f"Direktorij s labelama ne postoji: {labels_dir_abs}")

label_files = sorted(labels_dir_abs.glob("*.txt"))
if not label_files:
    raise FileNotFoundError(f"Nema .txt labela u: {labels_dir_abs}")

GT_counter = Counter()
for lbl in label_files:
    with lbl.open("r") as f:
        for line in f:
            if not line.strip():
                continue
            cls_id = int(line.split()[0])
            GT_counter[cls_id] += 1

GT_counts = [GT_counter.get(i, 0) for i in range(num_classes)]
print("   GT po klasi:", GT_counts)

step(7, TOTAL_STEPS, "Računam TP/FP/FN i F1 za početne parametre...")

rows_ref, tot_TP_ref, tot_FP_ref, tot_FN_ref = [], 0, 0, 0
id2name = [names[i] for i in range(num_classes)]

for i in range(num_classes):
    GT = GT_counts[i]
    P  = float(P_per_cls_ref[i]) if i < len(P_per_cls_ref) else 0.0
    R  = float(R_per_cls_ref[i]) if i < len(R_per_cls_ref) else 0.0

    TP = R * GT
    FN = GT - TP
    FP = TP * (1.0 / P - 1.0) if P > 0 else (0.0 if TP == 0 else GT)

    TP_i = int(round(TP))
    FN_i = max(0, int(round(FN)))
    FP_i = max(0, int(round(FP)))

    prec = TP_i / (TP_i + FP_i) if (TP_i + FP_i) > 0 else 0.0
    rec  = TP_i / (TP_i + FN_i) if (TP_i + FN_i) > 0 else 0.0
    F1   = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0

    rows_ref.append({
        "class": id2name[i],
        "GT": GT,
        "TP": TP_i,
        "FP": FP_i,
        "FN": FN_i,
        "Precision": round(prec,3),
        "Recall": round(rec,3),
        "F1": round(F1,3),
    })

    tot_TP_ref += TP_i; tot_FP_ref += FP_i; tot_FN_ref += FN_i

df_ref = pd.DataFrame(rows_ref).sort_values("class").reset_index(drop=True)
print("\n PER-CLASS METRIKE – POČETNI PARAMETRI (conf=%.2f, IoU=%.2f, split=%s):"
      % (CONF_TH, IOU_TH, SPLIT))
print(df_ref.to_string(index=False))

micro_prec_ref = tot_TP_ref / (tot_TP_ref + tot_FP_ref) if (tot_TP_ref + tot_FP_ref) else 0.0
micro_rec_ref  = tot_TP_ref / (tot_TP_ref + tot_FN_ref) if (tot_TP_ref + tot_FN_ref) else 0.0
micro_f1_ref   = 2*micro_prec_ref*micro_rec_ref/(micro_prec_ref+micro_rec_ref) if (micro_prec_ref+micro_rec_ref) else 0.0

print("\n TOTALS – POČETNI PARAMETRI (micro):")
print(f"   TP={tot_TP_ref}  FP={tot_FP_ref}  FN={tot_FN_ref}")
print(f"   Precision={micro_prec_ref:.3f}  Recall={micro_rec_ref:.3f}  F1={micro_f1_ref:.3f}")
print("\n    Ovo je performansa modela za konf. prag %.2f i IoU prag %.2f na cijelom %s skupu."
      % (CONF_TH, IOU_TH, SPLIT))

print(f"\n   mp={metrics_ref.mp:.3f} | mr={metrics_ref.mr:.3f} | mAP@50={metrics_ref.map50:.3f} | mAP@50-95={metrics_ref.map:.3f}")

OUT_CSV_REF = Path("per_class_metrics_ref.csv")
df_ref.to_csv(OUT_CSV_REF, index=False)
print(f"   Spremljeno: {OUT_CSV_REF.resolve()}")

best_overall = {"f1": -1.0, "conf": None, "iou": None,
                "precision": None, "recall": None}

all_rows = []

if DO_GRID_SEARCH:
    step(8, TOTAL_STEPS, "GRID SEARCH po conf i IoU (bez spremanja slika)...")

    for iou in IOU_VALUES:
        conf_list = []
        f1_list   = []

        print(f"\n🧪 IoU = {iou:.2f} (split={SPLIT})")
        print(f"{'conf':<6} {'TP':<5} {'FP':<5} {'FN':<5} {'Prec':<9} {'Rec':<9} {'F1':<9}")

        for conf in CONF_VALUES:
            res = model.val(
                data=str(DATA_YAML),
                split=SPLIT,
                conf=float(conf),
                iou=float(iou),
                verbose=False,
                plots=False
            )
            m = res.box
            P_cls = m.p
            R_cls = m.r

            tot_TP_c, tot_FP_c, tot_FN_c = 0, 0, 0

            for i in range(num_classes):
                GT = GT_counts[i]
                P  = float(P_cls[i]) if i < len(P_cls) else 0.0
                R  = float(R_cls[i]) if i < len(R_cls) else 0.0

                TP = R * GT
                FN = GT - TP
                FP = TP * (1.0 / P - 1.0) if P > 0 else (0.0 if TP == 0 else GT)

                TP_i = int(round(TP))
                FN_i = max(0, int(round(FN)))
                FP_i = max(0, int(round(FP)))

                tot_TP_c += TP_i
                tot_FP_c += FP_i
                tot_FN_c += FN_i

            prec_c = tot_TP_c / (tot_TP_c + tot_FP_c) if (tot_TP_c + tot_FP_c) else 0.0
            rec_c  = tot_TP_c / (tot_TP_c + tot_FN_c) if (tot_TP_c + tot_FN_c) else 0.0
            f1_c   = 2*prec_c*rec_c/(prec_c+rec_c) if (prec_c+rec_c) else 0.0

            conf_list.append(float(conf))
            f1_list.append(f1_c)

            all_rows.append({
                "IoU": round(float(iou),2),
                "conf": round(float(conf),3),
                "TP": tot_TP_c,
                "FP": tot_FP_c,
                "FN": tot_FN_c,
                "Precision": round(prec_c,3),
                "Recall": round(rec_c,3),
                "F1": round(f1_c,3),
            })

            print(f"{conf:<6.2f} {tot_TP_c:<5d} {tot_FP_c:<5d} {tot_FN_c:<5d} {prec_c:<9.3f} {rec_c:<9.3f} {f1_c:<9.3f}")

        conf_arr = np.array(conf_list)
        f1_arr   = np.array(f1_list)

        conf_fine = np.linspace(conf_arr.min(), conf_arr.max(), 1001)
        f1_fine   = np.interp(conf_fine, conf_arr, f1_arr)

        best_idx_iou   = f1_fine.argmax()
        best_conf_iou  = conf_fine[best_idx_iou]
        best_f1_iou    = f1_fine[best_idx_iou]

        print(f"\n   👉 Za IoU={iou:.2f}: najbolji (interpolirani) conf = {best_conf_iou:.4f}, F1 = {best_f1_iou:.4f}")

        if best_f1_iou > best_overall["f1"]:
            best_overall["f1"]   = float(best_f1_iou)
            best_overall["conf"] = float(best_conf_iou)
            best_overall["iou"]  = float(iou)

            idx_best_discrete = int(np.argmax(f1_arr))
            best_overall["precision"] = all_rows[-len(CONF_VALUES) + idx_best_discrete]["Precision"]
            best_overall["recall"]    = all_rows[-len(CONF_VALUES) + idx_best_discrete]["Recall"]

    grid_df = pd.DataFrame(all_rows)
    grid_csv = Path("grid_conf_iou_F1.csv")
    grid_df.to_csv(grid_csv, index=False)
    print(f"\n    Grid search CSV: {grid_csv.resolve()}")

    print("\n GLOBALNI OPTIMUM (prema F1):")
    print(f"   IoU*  = {best_overall['iou']:.2f}")
    print(f"   conf* = {best_overall['conf']:.4f}")
    print(f"   F1*   = {best_overall['f1']:.4f}")
else:
    print("\n[8/9] Preskačem GRID SEARCH (DO_GRID_SEARCH=False).")
    grid_df = pd.DataFrame()


if DO_GRID_SEARCH and best_overall["f1"] > 0:
    step(9, TOTAL_STEPS, "Završna validacija s globalnim optimumom...")

    conf_opt = float(best_overall["conf"])
    iou_opt  = float(best_overall["iou"])

    results_opt = model.val(
        data=str(DATA_YAML),
        split=SPLIT,
        conf=conf_opt,
        iou=iou_opt,
        verbose=False,
        plots=True
    )

    print(f"    Rezultati optimalne validacije: {results_opt.save_dir}")
    print("    U tom folderu nađi 'val_batch0_pred.jpg' (OPTIMALNI parametri).")

    metrics_opt = results_opt.box
    P_per_cls_opt = metrics_opt.p
    R_per_cls_opt = metrics_opt.r

    rows_opt, tot_TP_opt, tot_FP_opt, tot_FN_opt = [], 0, 0, 0

    for i in range(num_classes):
        GT = GT_counts[i]
        P  = float(P_per_cls_opt[i]) if i < len(P_per_cls_opt) else 0.0
        R  = float(R_per_cls_opt[i]) if i < len(R_per_cls_opt) else 0.0

        TP = R * GT
        FN = GT - TP
        FP = TP * (1.0 / P - 1.0) if P > 0 else (0.0 if TP == 0 else GT)

        TP_i = int(round(TP))
        FN_i = max(0, int(round(FN)))
        FP_i = max(0, int(round(FP)))

        prec = TP_i / (TP_i + FP_i) if (TP_i + FP_i) > 0 else 0.0
        rec  = TP_i / (TP_i + FN_i) if (TP_i + FN_i) > 0 else 0.0
        F1   = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0

        rows_opt.append({
            "class": id2name[i],
            "GT": GT,
            "TP": TP_i,
            "FP": FP_i,
            "FN": FN_i,
            "Precision": round(prec,3),
            "Recall": round(rec,3),
            "F1": round(F1,3),
        })

        tot_TP_opt += TP_i; tot_FP_opt += FP_i; tot_FN_opt += FN_i

    df_opt = pd.DataFrame(rows_opt).sort_values("class").reset_index(drop=True)

    micro_prec_opt = tot_TP_opt / (tot_TP_opt + tot_FP_opt) if (tot_TP_opt + tot_FP_opt) else 0.0
    micro_rec_opt  = tot_TP_opt / (tot_TP_opt + tot_FN_opt) if (tot_TP_opt + tot_FN_opt) else 0.0
    micro_f1_opt   = 2*micro_prec_opt*micro_rec_opt/(micro_prec_opt+micro_rec_opt) if (micro_prec_opt+micro_rec_opt) else 0.0

    print("\n PER-CLASS METRIKE – OPTIMALNI PARAMETRI (conf*=%.4f, IoU*=%.2f):"
          % (conf_opt, iou_opt))
    print(df_opt.to_string(index=False))

    print("\n TOTALS – OPTIMALNI PARAMETRI (micro):")
    print(f"   TP={tot_TP_opt}  FP={tot_FP_opt}  FN={tot_FN_opt}")
    print(f"   Precision={micro_prec_opt:.3f}  Recall={micro_rec_opt:.3f}  F1={micro_f1_opt:.3f}")

    print("\n USPOREDBA POČETNIH I OPTIMALNIH POSTAVKI:")
    print(f"   Početno:  conf={CONF_TH:.2f}, IoU={IOU_TH:.2f}")
    print(f"      → Precision={micro_prec_ref:.3f}, Recall={micro_rec_ref:.3f}, F1={micro_f1_ref:.3f}")
    print(f"   Optimalno: conf*={conf_opt:.4f}, IoU*={iou_opt:.2f}")
    print(f"      → Precision={micro_prec_opt:.3f}, Recall={micro_rec_opt:.3f}, F1={micro_f1_opt:.3f}")
    print("\n   Objašnjenje:")
    print("   - Ako F1_opt > F1_ref → globalni optimum stvarno daje bolje ukupne performanse.")
    print("   - Početna slika (val_batch0_pred) prikazuje detekcije za prvi odabrani prag.")
    print("   - Druga slika (optimalni prag) pokazuje kako isti model radi kad se pragovi prilagode.")
else:
    df_opt = pd.DataFrame()
    micro_prec_opt = micro_rec_opt = micro_f1_opt = None

OUT_XLSX = Path("all_metrics.xlsx")
with pd.ExcelWriter(OUT_XLSX) as writer:
    df_ref.to_excel(writer, sheet_name="per_class_ref", index=False)
    if DO_GRID_SEARCH and not grid_df.empty:
        grid_df.to_excel(writer, sheet_name="grid_search", index=False)
    if DO_GRID_SEARCH and not df_opt.empty:
        df_opt.to_excel(writer, sheet_name="per_class_opt", index=False)

    summary_rows = [{
        "tip": "pocetno",
        "conf": CONF_TH,
        "iou": IOU_TH,
        "Precision": micro_prec_ref,
        "Recall": micro_rec_ref,
        "F1": micro_f1_ref,
    }]
    if DO_GRID_SEARCH and best_overall["f1"] > 0:
        summary_rows.append({
            "tip": "optimalno",
            "conf": best_overall["conf"],
            "iou": best_overall["iou"],
            "Precision": micro_prec_opt,
            "Recall": micro_rec_opt,
            "F1": micro_f1_opt,
        })
    pd.DataFrame(summary_rows).to_excel(writer, sheet_name="summary", index=False)

print(f"\n Excel (sve metrike): {OUT_XLSX.resolve()}")
print("\n GOTOVO.")
print("    U 'runs/detect/...' naći ćeš točno DVIJE mape od validacija sa slikama:")
print("      - jedna za početne parametre (conf, IoU)")
print("      - jedna za optimalne (conf*, IoU*)")
print("   U svakoj od njih je 'val_batch0_pred.jpg' za vizualnu usporedbu.")