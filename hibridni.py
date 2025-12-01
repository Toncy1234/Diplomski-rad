!pip install -q "ultralytics>=8.2" opencv-python-headless

import os
import glob
import cv2
import math
import numpy as np
import zipfile
import shutil

from ultralytics import YOLO
from IPython.display import Image as IPyImage, display
from google.colab import files

CONF_TH = 0.25
IOU_TH  = 0.5

EDGE_MARGIN_RATIO   = 0.05
COVERAGE_MIN        = 0.40
RING_INNER_DELTA    = 5.0
RING_OUTER_DELTA    = 1.5
CIRCULARITY_MIN     = 0.10

HOUGH_DP            = 1.2
HOUGH_PARAM1        = 120
HOUGH_PARAM2        = 25
OPEN_ITERS          = 1

RADIUS_REL_TOL      = 0.20
BORDER_FACTOR       = 1.5

PROVRT_CLASS_ID = 3

IOU_EVAL_TH = 0.5

def nms_boxes(boxes, iou_thr=0.45):
    keep = []
    boxes_sorted = sorted(boxes, key=lambda x: (x[2] - x[0]) * (x[3] - x[1]), reverse=True)
    for b in boxes_sorted:
        ok = True
        for q in keep:
            x1,y1,x2,y2 = b
            X1,Y1,X2,Y2 = q
            ix1 = max(x1,X1)
            iy1 = max(y1,Y1)
            ix2 = min(x2,X2)
            iy2 = min(y2,Y2)
            iw = max(0, ix2-ix1)
            ih = max(0, iy2-iy1)
            inter = iw*ih
            ua = (x2-x1)*(y2-y1)+(X2-X1)*(Y2-Y1)-inter+1e-6
            if inter / ua > iou_thr:
                ok=False
                break
        if ok:
            keep.append(b)
    return keep

def mean_in_ring(gray, cx, cy, r1, r2):
    mask = np.zeros(gray.shape[:2], np.uint8)
    cv2.circle(mask, (cx,cy), int(r2), 255, -1)
    cv2.circle(mask, (cx,cy), int(r1), 0, -1)
    vals = gray[mask == 255]
    return float(vals.mean()) if vals.size else 255.0

def arc_coverage(edge_img, cx, cy, r, tol=2, samples=72):
    h,w = edge_img.shape
    ok=0
    for t in np.linspace(0,2*np.pi,samples,endpoint=False):
        x=int(cx+r*np.cos(t))
        y=int(cy+r*np.sin(t))
        x1=max(0,x-tol); x2=min(w-1,x+tol)
        y1=max(0,y-tol); y2=min(h-1,y+tol)
        if np.any(edge_img[y1:y2+1, x1:x2+1] > 0):
            ok+=1
    return ok/samples

def center_in_damage(gx, gy, damage_boxes):
    for dx1,dy1,dx2,dy2 in damage_boxes:
        if dx1 <= gx <= dx2 and dy1 <= gy <= dy2:
            return True
    return False

def load_gt_provrt_boxes(image_path, img_w, img_h, labels_root):
    img_name = os.path.basename(image_path)
    stem, _ = os.path.splitext(img_name)
    label_path = os.path.join(labels_root, stem + ".txt")

    if not os.path.exists(label_path):
        return []

    boxes = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            if cls_id != PROVRT_CLASS_ID:
                continue
            cx_n, cy_n, w_n, h_n = map(float, parts[1:])
            cx = cx_n * img_w
            cy = cy_n * img_h
            bw = w_n * img_w
            bh = h_n * img_h
            x1 = cx - bw / 2.0
            y1 = cy - bh / 2.0
            x2 = cx + bw / 2.0
            y2 = cy + bh / 2.0
            boxes.append([x1,y1,x2,y2])
    return boxes

def box_iou(b1, b2):
    x1g,y1g,x2g,y2g = b1
    x1p,y1p,x2p,y2p = b2

    ix1 = max(x1g, x1p)
    iy1 = max(y1g, y1p)
    ix2 = min(x2g, x2p)
    iy2 = min(y2g, y2p)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih

    ag = (x2g - x1g) * (y2g - y1g)
    ap = (x2p - x1p) * (y2p - y1p)
    union = ag + ap - inter + 1e-6

    return inter / union

def match_provrti(gt_boxes, pred_boxes, iou_thr=0.5):

    matched_gt = set()
    tp = 0
    fp = 0

    for pb in pred_boxes:
        best_iou = 0.0
        best_gt_idx = -1
        for i, gb in enumerate(gt_boxes):
            if i in matched_gt:
                continue
            iou = box_iou(gb, pb)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = i
        if best_iou >= iou_thr:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn

def process_image(image_path, model, names, output_dir, labels_root):

    img = cv2.imread(image_path)
    if img is None:
        print(f"[WARN] Ne mogu pročitati sliku: {image_path}")
        return None, 0, 0, 0

    H, W = img.shape[:2]

    yres = model.predict(
        source=image_path,
        imgsz=640,
        conf=CONF_TH,
        iou=IOU_TH,
        device="cpu",
        save=False
    )[0]

    boxes = yres.boxes.xyxy.cpu().numpy()
    clses = yres.boxes.cls.cpu().numpy().astype(int)
    confs = yres.boxes.conf.cpu().numpy()

    det_yolo = []
    kutije_roi = []
    damage_type2_boxes = []

    for b, k, c in zip(boxes, clses, confs):
        x1, y1, x2, y2 = map(float, b)
        cname = names[k]
        if cname in ["crna_kutija", "siva_kutija"]:
            kutije_roi.append((int(x1), int(y1), int(x2), int(y2), cname))
            det_yolo.append([x1, y1, x2, y2, cname, float(c)])
        elif cname == "ostecenje_tipa_2":
            damage_type2_boxes.append((x1, y1, x2, y2))
            det_yolo.append([x1, y1, x2, y2, cname, float(c)])
        elif cname == "ostecenje_tipa_1":
            det_yolo.append([x1, y1, x2, y2, cname, float(c)])

    det_provrt = []

    for (x1,y1,x2,y2,tip) in kutije_roi:
        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        roi_h, roi_w = roi.shape[:2]

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        L,a,b = cv2.split(lab)
        L = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(L)
        lab = cv2.merge([L,a,b])
        norm = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 7, 50, 7)
        blur = cv2.GaussianBlur(blur, (5,5), 0)

        edges = cv2.Canny(blur, int(HOUGH_PARAM1*0.5), HOUGH_PARAM1, L2gradient=True)
        h,w = blur.shape
        edge_margin = int(EDGE_MARGIN_RATIO * min(h,w))
        safe_mask = np.zeros_like(edges)
        safe_mask[edge_margin:h-edge_margin, edge_margin:w-edge_margin] = 255
        edges = cv2.bitwise_and(edges, safe_mask)

        dyn_min_r = 15
        dyn_max_r = 30

        circles = cv2.HoughCircles(
            edges,
            cv2.HOUGH_GRADIENT,
            dp=HOUGH_DP,
            minDist=max(22, dyn_min_r*2),
            param1=HOUGH_PARAM1,
            param2=HOUGH_PARAM2,
            minRadius=dyn_min_r,
            maxRadius=dyn_max_r
        )

        if circles is None:
            continue

        circles_arr = np.around(circles[0]).astype(int)
        median_r = float(np.median(circles_arr[:,2]))
        accepted = []

        for (cx,cy,r) in circles_arr:
            cx = int(cx); cy = int(cy); r = int(r)

            if abs(r - median_r) > RADIUS_REL_TOL * median_r:
                continue

            min_border = min(cy, h-cy, cx, w-cx)
            if min_border < BORDER_FACTOR * r:
                continue

            gx = x1 + cx
            gy = y1 + cy
            if center_in_damage(gx, gy, damage_type2_boxes):
                continue

            cov = arc_coverage(edges, cx, cy, r)
            if cov < COVERAGE_MIN:
                continue

            xA, yA = max(0, cx-r), max(0, cy-r)
            xB, yB = min(w-1, cx+r), min(h-1, cy+r)
            patch = blur[yA:yB, xA:xB]
            patch_th = cv2.adaptiveThreshold(
                patch,255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                25,5
            )
            patch_th = cv2.morphologyEx(
                patch_th,
                cv2.MORPH_OPEN,
                np.ones((3,3),np.uint8),
                iterations=OPEN_ITERS
            )
            cnts,_ = cv2.findContours(patch_th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            circ_ok = False
            for cnt in cnts:
                area = cv2.contourArea(cnt)
                if area < 25:
                    continue
                peri = cv2.arcLength(cnt, True)
                if peri > 0:
                    circ = 4*math.pi*area/(peri*peri)
                    if circ >= CIRCULARITY_MIN:
                        circ_ok=True
                        break
            if not circ_ok:
                continue

            inner_region = blur[
                max(0,cy-r//2):min(h,cy+r//2),
                max(0,cx-r//2):min(w,cx+r//2)
            ]
            inner = float(cv2.mean(inner_region)[0])
            ring = mean_in_ring(blur, cx, cy, r*0.7, 1.2*r)
            outer = mean_in_ring(blur, cx, cy, 1.3*r, 1.8*r)

            if tip == "crna_kutija":
                good_contrast = (inner + RING_INNER_DELTA < ring)
            else:
                good_inner  = (inner + RING_INNER_DELTA < ring)
                good_outer  = (ring + (RING_OUTER_DELTA * 0.5) < outer)
                good_contrast = good_inner and good_outer

            if not good_contrast:
                continue

            accepted.append((cx,cy,r))

        final = []
        for cx,cy,r in sorted(accepted, key=lambda t: t[2], reverse=True):
            ok=True
            for (px,py,pr) in final:
                d = math.hypot(cx - px, cy - py)
                if d <= 2*pr:
                    ok=False
                    break
            if ok:
                final.append((cx,cy,r))

        if not final:
            continue

        mid_x = roi_w / 2.0
        mid_y = roi_h / 2.0

        quadrant_best = {}

        for cx,cy,r in final:
            col = 0 if cx < mid_x else 1
            row = 0 if cy < mid_y else 1
            q_id = row*2 + col

            if q_id == 0:
                kx, ky = 0, 0
            elif q_id == 1: 
                kx, ky = roi_w, 0
            elif q_id == 2: 
                kx, ky = 0, roi_h
            else:
                kx, ky = roi_w, roi_h

            score = math.hypot(cx - kx, cy - ky)

            if q_id not in quadrant_best or score < quadrant_best[q_id][3]:
                quadrant_best[q_id] = (cx, cy, r, score)

        for q_id, (cx,cy,r,score) in quadrant_best.items():
            X1 = x1 + cx - r
            Y1 = y1 + cy - r
            X2 = x1 + cx + r
            Y2 = y1 + cy + r
            det_provrt.append([float(X1),float(Y1),float(X2),float(Y2),"provrt",1.0])

    gt_boxes = load_gt_provrt_boxes(image_path, W, H, labels_root)
    pred_boxes = [d[:4] for d in det_provrt]

    out = img.copy()

    for X1,Y1,X2,Y2,cname,conf in det_yolo:
        color = (0,255,0) if cname in ["crna_kutija","siva_kutija"] else (255,140,0)
        cv2.rectangle(out,(int(X1),int(Y1)),(int(X2),int(Y2)),color,2)
        cv2.putText(out,f"{cname} {conf:.2f}",(int(X1)+4,int(Y1)+18),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

    for gx1,gy1,gx2,gy2 in gt_boxes:
        cv2.rectangle(out, (int(gx1),int(gy1)), (int(gx2),int(gy2)), (255,0,0), 2)
        cv2.putText(out, "GT_provrt", (int(gx1), max(0,int(gy1)-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)

    for X1,Y1,X2,Y2,_,_ in det_provrt:

        cv2.rectangle(out, (int(X1),int(Y1)), (int(X2),int(Y2)), (0,255,255), 1)

        cx = int((X1+X2)/2)
        cy = int((Y1+Y2)/2)
        r  = int(0.5*max(X2-X1, Y2-Y1))
        cv2.circle(out,(cx,cy),r,(0,0,255),2)
        cv2.putText(out,"provrt",(cx-20,cy-r-6),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)

    os.makedirs(output_dir, exist_ok=True)
    base = os.path.basename(image_path)
    name, ext = os.path.splitext(base)
    out_path = os.path.join(output_dir, f"{name}_out.png")
    cv2.imwrite(out_path, out)

    tp_img, fp_img, fn_img = match_provrti(gt_boxes, pred_boxes, iou_thr=IOU_EVAL_TH)

    return out_path, tp_img, fp_img, fn_img

print(" Uploadaj ZIP datoteku (koja sadrži valid/images i valid/labels)...")
up = files.upload()
zip_filename = list(up.keys())[0]

root_dir = "dataset_root"
output_dir = "results"

if os.path.exists(root_dir):
    shutil.rmtree(root_dir)
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)

os.makedirs(root_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
    zip_ref.extractall(root_dir)

images_root = os.path.join(root_dir, "valid", "images")
labels_root = os.path.join(root_dir, "valid", "labels")

assert os.path.isdir(images_root),  "Ne postoji valid/images u ZIP-u!"
assert os.path.isdir(labels_root),  "Ne postoji valid/labels u ZIP-u!"

manual_weight = "runs/detect/train2/weights/best.pt"
if os.path.exists(manual_weight):
    weight_path = manual_weight
else:
    tdirs = glob.glob("runs/detect/train*")
    assert tdirs, "Nema treniranih modela!"
    latest = max(tdirs, key=os.path.getmtime)
    weight_path = os.path.join(latest, "weights", "best.pt")

model = YOLO(weight_path)
names = model.names

valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
image_paths = []
for fname in os.listdir(images_root):
    if fname.lower().endswith(valid_exts):
        image_paths.append(os.path.join(images_root, fname))

image_paths.sort()
print(f"📷 Pronađeno {len(image_paths)} slika u valid/images.")

tp_total = 0
fp_total = 0
fn_total = 0

for p in image_paths:
    print(f"    Obrada: {p}")
    _, tp_img, fp_img, fn_img = process_image(p, model, names, output_dir, labels_root)
    tp_total += tp_img
    fp_total += fp_img
    fn_total += fn_img

prec = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
rec  = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
f1   = 2*prec*rec / (prec+rec) if (prec + rec) > 0 else 0.0

print("\n===== METRIKA ZA KLASU 'provrt' =====")
print(f"TP = {tp_total}, FP = {fp_total}, FN = {fn_total}")
print(f"Preciznost = {prec:.3f}")
print(f"Odziv      = {rec:.3f}")
print(f"F1         = {f1:.3f}")

results_zip = "results.zip"
if os.path.exists(results_zip):
    os.remove(results_zip)

shutil.make_archive("results", 'zip', output_dir)
files.download(results_zip)
