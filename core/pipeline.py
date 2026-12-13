"""Backend inferensi 4 tahap untuk penghitungan otomatis benih ikan.

Seluruh parameter dan rumus fitur disinkronkan persis dengan notebook utama
``PCD_Penghitungan_Benih_Ikan.ipynb`` (CLAHE CIELAB, Adaptive + Delta E,
Morfologi + Watershed Selektif, Fusi 87-dim ResNet18 + Geometri/Skeleton/GLCM,
dan klasifikasi SVM-RBF + estimasi klaster SVR 3+).
"""

from __future__ import annotations

import pathlib
import time
from typing import Any

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
import torchvision
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageOps
from skimage.feature import peak_local_max
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

# Hyperparameter terverifikasi dari notebook final
CLIP_LIMIT = 1.5
TILE_GRID = (8, 8)
KERNEL_FILTER = 5
ADAPT_BLOCK = 51
ADAPT_C = 10
DELTA_E_THRESH = 18.0
CHROMA_THRESH = 14.0
SE_OPEN = 3
SE_CLOSE = 3
MIN_AREA_FRAC = 0.0004
WS_AREA_MULT = 1.85
WS_REL_THRESH = 0.48
TARGET_PATCH = 128
MAX_CLASS = 3
CLASS_NAMES = ["0", "1", "2", "3+"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_GLCM_CMAP = LinearSegmentedColormap.from_list(
    "poster_glcm", ["#091E35", "#1D7AB2", "#F5A623", "#FFF6D1"]
)


def load_models(output_dir: str | pathlib.Path) -> tuple[dict[str, Any], nn.Module]:
    """Memuat bundel pipeline sklearn dan bobot ResNet18 fine-tuned."""
    out_path = pathlib.Path(output_dir)
    bundle = joblib.load(out_path / "pipeline_bundle.joblib")

    cnn_model = torchvision.models.resnet18(weights=None)
    cnn_model.fc = nn.Linear(cnn_model.fc.in_features, MAX_CLASS + 1)
    state = torch.load(
        out_path / "resnet18_ft_best.pt", map_location=DEVICE, weights_only=True
    )
    cnn_model.load_state_dict(state)
    cnn_model = cnn_model.to(DEVICE).eval()
    return bundle, cnn_model


def prepare_rgb_image(
    pil_img: Image.Image, margin_crop_pct: int = 0, max_side: int = 1600
) -> np.ndarray:
    """Menormalisasi orientasi EXIF, alpha PNG, crop tepi baki, dan skala aman."""
    img = ImageOps.exif_transpose(pil_img)
    if img.mode == "RGBA":
        rgba = np.array(img)
        alpha = rgba[:, :, 3:4] > 30
        rgb = np.where(alpha, rgba[:, :, :3], 245).astype(np.uint8)
    else:
        rgb = np.array(img.convert("RGB"), dtype=np.uint8)

    if margin_crop_pct > 0:
        h, w = rgb.shape[:2]
        dy = int(round(h * (margin_crop_pct / 100.0)))
        dx = int(round(w * (margin_crop_pct / 100.0)))
        if h - 2 * dy >= 64 and w - 2 * dx >= 64:
            rgb = rgb[dy : h - dy, dx : w - dx]

    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        rgb = cv2.resize(
            rgb,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def praproses_tahap1(img_bgr: np.ndarray):
    """Tahap 1: Konversi CIELAB, CLAHE pada kanal L*, dan filter Median 5x5."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID).apply(l_ch)
    l_clean = cv2.medianBlur(l_clahe, KERNEL_FILTER)
    lab_clean = cv2.merge(
        [l_clean, cv2.medianBlur(a_ch, KERNEL_FILTER), cv2.medianBlur(b_ch, KERNEL_FILTER)]
    )
    return l_ch, l_clahe, l_clean, lab_clean, hsv


def buat_mask_objek(
    l_clean: np.ndarray,
    lab_clean: np.ndarray,
    use_cielab: bool = True,
    use_multicolor: bool = False,
):
    """Tahap 2: Segmentasi Adaptive Threshold dipadukan jarak warna CIELAB."""
    del use_cielab, use_multicolor  # Dipertahankan agar tanda tangan selaras notebook
    ih, iw = l_clean.shape
    _, otsu = cv2.threshold(l_clean, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    adapt_dark = cv2.adaptiveThreshold(
        l_clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, ADAPT_BLOCK, ADAPT_C
    )
    small = cv2.resize(lab_clean, (max(16, iw // 8), max(16, ih // 8)), interpolation=cv2.INTER_AREA)
    bg_lab = cv2.resize(
        cv2.GaussianBlur(small, (11, 11), 0), (iw, ih), interpolation=cv2.INTER_LINEAR
    ).astype(np.float32)
    diff = lab_clean.astype(np.float32) - bg_lab
    delta_e = np.sqrt(diff[:, :, 0] ** 2 + 1.5 * (diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2))
    chroma_diff = np.sqrt(diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)

    gc_half = cv2.resize(l_clean, (max(16, iw // 2), max(16, ih // 2)), interpolation=cv2.INTER_AREA)
    adapt_half = cv2.resize(
        cv2.adaptiveThreshold(
            gc_half, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 75, ADAPT_C
        ),
        (iw, ih),
        interpolation=cv2.INTER_NEAREST,
    )
    lab_gate = ((delta_e > DELTA_E_THRESH) | (chroma_diff > CHROMA_THRESH)).astype(np.uint8) * 255
    mask_dark = cv2.bitwise_and(cv2.bitwise_or(adapt_dark, adapt_half), lab_gate)
    return otsu, mask_dark, delta_e


def bersihkan_morfologi(mask_bin: np.ndarray, iw: int, ih: int, c_sz: int = SE_CLOSE):
    """Tahap 3A: Opening/Closing morfologi serta pembuangan noise & tepi wadah."""
    opened = cv2.morphologyEx(
        mask_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SE_OPEN, SE_OPEN))
    )
    closed = cv2.morphologyEx(
        opened, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c_sz, c_sz))
    )
    num_cc, cc, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    min_area = max(60, int(MIN_AREA_FRAC * ih * iw))
    mask_clean = np.zeros_like(closed)

    for cid in range(1, num_cc):
        ar = float(st[cid, cv2.CC_STAT_AREA])
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        w = int(st[cid, cv2.CC_STAT_WIDTH])
        h = int(st[cid, cv2.CC_STAT_HEIGHT])
        if ar < min_area or (w > 0.85 * iw and h > 0.85 * ih):
            continue
        touches = x <= 2 or y <= 2 or (x + w) >= iw - 2 or (y + h) >= ih - 2
        if (
            touches
            and (max(w, h) > 0.45 * max(iw, ih))
            and (min(w, h) < 0.05 * min(iw, ih))
            and (ar / max(1.0, w * h) < 0.15)
        ):
            continue
        mask_clean[cc == cid] = 255
    return opened, closed, mask_clean, min_area


def _coba_belah_watershed(comp_u8: np.ndarray, med_area: float, min_area: int):
    dist = cv2.GaussianBlur(cv2.distanceTransform(comp_u8, cv2.DIST_L2, 5), (7, 7), 0)
    if dist.max() < 3.5:
        return None, None
    min_d = max(12, int(round(0.55 * np.sqrt(max(med_area, 200)))))
    coords = peak_local_max(
        dist, min_distance=min_d, threshold_rel=WS_REL_THRESH, threshold_abs=3.0, labels=(comp_u8 > 0)
    )
    if not (2 <= len(coords) <= 35):
        return None, None
    markers = np.zeros(dist.shape, dtype=np.int32)
    for i_m, (ry, rx) in enumerate(coords, start=1):
        markers[ry, rx] = i_m
    ws = watershed(-dist, markers, mask=(comp_u8 > 0))
    min_sub = max(40, int(min_area * 0.7))
    subs = [
        (lbl, float((ws == lbl).sum()), np.where(ws == lbl))
        for lbl in range(1, len(coords) + 1)
        if (ws == lbl).sum() >= min_sub
    ]
    return (ws, subs) if len(subs) >= 2 else (None, None)


def pisahkan_komponen_watershed(
    mask_clean: np.ndarray,
    min_area: int,
    use_watershed: bool = True,
    drop_rim: bool = False,
):
    """Tahap 3B: Connected-Component Labeling dan pemecahan klaster Watershed selektif."""
    ih, iw = mask_clean.shape
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(mask_clean, connectivity=8)
    areas_all = [float(st[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)]
    plausible = [a for a in areas_all if a >= min_area * 2.0]
    med_area = (
        float(np.median(plausible))
        if len(plausible) >= 3
        else (float(np.median(areas_all)) if areas_all else 1e9)
    )

    label_map = np.zeros((ih, iw), dtype=np.int32)
    rois, areas, comp_ids, next_id = [], [], [], 1

    for cid in range(1, n_cc):
        ar = float(st[cid, cv2.CC_STAT_AREA])
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        w = int(st[cid, cv2.CC_STAT_WIDTH])
        h = int(st[cid, cv2.CC_STAT_HEIGHT])
        is_rim = (max(w, h) > 0.55 * max(iw, ih)) and (ar / max(1.0, w * h) < 0.20)
        if drop_rim and is_rim:
            continue
        ws, subs = (None, None)
        if use_watershed and (not is_rim) and ar > max(med_area * WS_AREA_MULT, min_area * 5.0):
            comp_u8 = (cc == cid)[y : y + h, x : x + w].astype(np.uint8) * 255
            ws, subs = _coba_belah_watershed(comp_u8, med_area, min_area)

        if subs is not None:
            for lbl, s_ar, (ys_s, xs_s) in subs:
                label_map[y : y + h, x : x + w][ws == lbl] = next_id
                rois.append(
                    [
                        float(x + xs_s.min()),
                        float(y + ys_s.min()),
                        float(x + xs_s.max() + 1),
                        float(y + ys_s.max() + 1),
                    ]
                )
                areas.append(s_ar)
                comp_ids.append(next_id)
                next_id += 1
        else:
            label_map[cc == cid] = next_id
            rois.append([float(x), float(y), float(x + w), float(y + h)])
            areas.append(ar)
            comp_ids.append(next_id)
            next_id += 1

    return label_map, rois, areas, comp_ids


def _luruskan_elips(patch: np.ndarray, m: np.ndarray):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return patch, m
    cnt = max(cnts, key=cv2.contourArea)
    rot_deg = None
    if len(cnt) >= 5:
        try:
            _, _, ang = cv2.fitEllipse(cnt)
            rot_deg = ang if ang <= 90.0 else ang - 180.0
        except cv2.error:
            rot_deg = None
    if rot_deg is None and len(cnt) >= 3:
        _, (rw, rh), ang = cv2.minAreaRect(cnt)
        rot_deg = ang + 90.0 if rw > rh else ang
    if rot_deg is None or (not np.isfinite(rot_deg)) or abs(rot_deg) <= 1.0:
        return patch, m

    ph, pw = patch.shape[:2]
    pad_col = tuple(
        int(v)
        for v in np.median(
            np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]], axis=0), axis=0
        )
    )
    diag = int(np.ceil(np.hypot(ph, pw))) + 8
    pt = (diag - ph) // 2
    pb = diag - ph - pt
    pl = (diag - pw) // 2
    pr = diag - pw - pl
    rot_m_mat = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), rot_deg, 1.0)
    rot_img = cv2.warpAffine(
        cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=pad_col),
        rot_m_mat,
        (diag, diag),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=pad_col,
    )
    rot_m = cv2.warpAffine(
        cv2.copyMakeBorder(m, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0),
        rot_m_mat,
        (diag, diag),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    rys, rxs = np.where(rot_m > 0)
    if len(rxs) > 0:
        rx1 = max(0, int(rxs.min()) - 4)
        ry1 = max(0, int(rys.min()) - 4)
        rx2 = min(diag, int(rxs.max()) + 5)
        ry2 = min(diag, int(rys.max()) + 5)
        if rx2 - rx1 >= 4 and ry2 - ry1 >= 4:
            return rot_img[ry1:ry2, rx1:rx2], rot_m[ry1:ry2, rx1:rx2]
    return patch, m


def potong_roi_skala_asli(
    bgr: np.ndarray,
    label_map: np.ndarray,
    comp_id: int,
    box: list[float],
    rotate_ellipse: bool = True,
    target_size: int = TARGET_PATCH,
):
    """Memotong patch ROI, meluruskan elips, dan menormalisasi ke kanvas 128x128."""
    ih, iw = bgr.shape[:2]
    x1 = max(0, int(box[0]) - 4)
    y1 = max(0, int(box[1]) - 4)
    x2 = min(iw, int(box[2]) + 4)
    y2 = min(ih, int(box[3]) + 4)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None, None
    patch = bgr[y1:y2, x1:x2]
    m = (label_map[y1:y2, x1:x2] == comp_id).astype(np.uint8) * 255
    if rotate_ellipse:
        patch, m = _luruskan_elips(patch, m)
    ph, pw = patch.shape[:2]
    scale = min(1.0, target_size / float(max(ph, pw)))
    nw = min(target_size, max(1, int(round(pw * scale))))
    nh = min(target_size, max(1, int(round(ph * scale))))
    patch_s = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA) if scale < 1.0 else patch
    pad_col = tuple(
        int(v)
        for v in np.median(
            np.concatenate(
                [patch_s[0, :], patch_s[-1, :], patch_s[:, 0], patch_s[:, -1]], axis=0
            ),
            axis=0,
        )
    )
    canvas = np.full((target_size, target_size, 3), pad_col, dtype=np.uint8)
    y0, x0 = (target_size - nh) // 2, (target_size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = patch_s
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), (patch, m)


def glcm_cepat(gray_u8: np.ndarray, levels: int = 16):
    """Menghitung Contrast, Homogeneity, dan Energy dari matriks GLCM 4 orientasi."""
    q = np.clip(
        (cv2.resize(gray_u8, (32, 32), interpolation=cv2.INTER_AREA) // (256 // levels)).astype(
            np.int32
        ),
        0,
        levels - 1,
    )
    idx_a = np.concatenate([q[:, :-1].ravel(), q[:, 1:].ravel(), q[:-1, :].ravel(), q[1:, :].ravel()])
    idx_b = np.concatenate([q[:, 1:].ravel(), q[:, :-1].ravel(), q[1:, :].ravel(), q[:-1, :].ravel()])
    mat_p = np.bincount(idx_a * levels + idx_b, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    mat_p /= max(1.0, mat_p.sum())
    ii, jj = np.indices((levels, levels))
    diff = ii - jj
    return (
        float((mat_p * (diff * diff)).sum()),
        float((mat_p / (1.0 + np.abs(diff))).sum()),
        float(np.sqrt((mat_p * mat_p).sum())),
        mat_p,
    )


def _ciri_skeleton_defek(cnt, comp_m: np.ndarray, med_area: float):
    defek = 0.0
    if cnt is not None:
        try:
            hidx = cv2.convexHull(cnt, returnPoints=False)
            if hidx is not None and len(hidx) >= 3 and len(cnt) >= 4:
                dfs = cv2.convexityDefects(cnt, hidx)
                if dfs is not None:
                    thresh = max(2.0, 0.10 * np.sqrt(max(1.0, med_area)))
                    defek = float(((dfs.reshape(-1, 4)[:, 3] / 256.0) >= thresh).sum())
        except cv2.error:
            defek = 0.0
    mh, mw = comp_m.shape[:2]
    sc_m = min(1.0, 96.0 / float(max(mh, mw)))
    sk_in = (
        cv2.resize(
            comp_m,
            (max(4, int(round(mw * sc_m))), max(4, int(round(mh * sc_m)))),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
        if sc_m < 1.0
        else (comp_m > 0)
    )
    sk = skeletonize(sk_in).astype(np.uint8)
    deg = (
        cv2.filter2D(
            sk, -1, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8), borderType=cv2.BORDER_CONSTANT
        )
        * sk
    )
    return (
        (float(sk.sum()) / max(1e-6, sc_m)) / max(1.0, np.sqrt(max(1.0, med_area))),
        float((deg == 1).sum()),
        float((deg >= 3).sum()),
        defek,
    )


def ekstrak_ciri_cepat(
    pm_pair: tuple[np.ndarray, np.ndarray],
    box: list[float],
    area: float,
    iw: int,
    ih: int,
    med_area: float,
    med_bbox: float,
) -> list[float]:
    """Mengekstrak 19 fitur klasik geometri, skeleton, concavity, dan GLCM."""
    patch_bgr, comp_m = pm_pair
    bw = max(1.0, box[2] - box[0])
    bh = max(1.0, box[3] - box[1])
    img_area = float(ih * iw)
    cnts, _ = cv2.findContours(comp_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea) if cnts else None

    aspect, ecc, sol, circ, pnorm = 1.0, 0.0, 0.0, 0.0, 0.0
    if cnt is not None:
        ca = max(1.0, float(cv2.contourArea(cnt)))
        perim = float(cv2.arcLength(cnt, True))
        sol = min(1.0, ca / max(1.0, float(cv2.contourArea(cv2.convexHull(cnt)))))
        circ = float((4.0 * np.pi * ca) / (perim ** 2)) if perim > 0 else 0.0
        pnorm = perim / max(1.0, np.sqrt(img_area))
        mom = cv2.moments(cnt)
        if mom["m00"] > 0:
            mu20 = mom["mu20"] / mom["m00"]
            mu02 = mom["mu02"] / mom["m00"]
            mu11 = mom["mu11"] / mom["m00"]
            com = np.sqrt(max(0.0, 4.0 * mu11 * mu11 + (mu20 - mu02) ** 2))
            lam1 = max(1e-6, 0.5 * (mu20 + mu02 + com))
            lam2 = max(1e-6, 0.5 * (mu20 + mu02 - com))
            aspect = float(np.sqrt(lam1 / lam2))
            ecc = float(np.sqrt(max(0.0, 1.0 - lam2 / lam1)))

    sk_len, sk_ep, sk_br, defek = _ciri_skeleton_defek(cnt, comp_m, med_area)
    c_val, h_val, e_val, _ = glcm_cepat(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY))
    return [
        area / max(1.0, med_area),
        (bw * bh) / max(1.0, med_bbox),
        float(np.log1p((area / img_area) * 10000.0)),
        (bw * bh) / img_area,
        max(bw, bh) / max(ih, iw),
        min(bw, bh) / min(ih, iw),
        area / max(1.0, bw * bh),
        aspect,
        ecc,
        sol,
        circ,
        pnorm,
        sk_len,
        sk_ep,
        sk_br,
        defek,
        c_val,
        h_val,
        e_val,
    ]


@torch.no_grad()
def ekstrak_fitur_cnn_batch(crops_list: list[np.ndarray], mdl_cnn: nn.Module):
    """Mengekstrak embedding 512-dim dan probabilitas softmax 4 kelas dari ResNet18."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    arr = np.stack(crops_list, axis=0).astype(np.float32) / 255.0
    tensor_in = (torch.from_numpy(arr).permute(0, 3, 1, 2).to(DEVICE) - mean) / std
    x = mdl_cnn.maxpool(mdl_cnn.relu(mdl_cnn.bn1(mdl_cnn.conv1(tensor_in))))
    x = mdl_cnn.layer4(mdl_cnn.layer3(mdl_cnn.layer2(mdl_cnn.layer1(x))))
    emb = mdl_cnn.avgpool(x).flatten(1)
    logits = mdl_cnn.fc(emb)
    return emb.float().cpu().numpy(), torch.softmax(logits.float(), dim=1).cpu().numpy()


def estimasi_kontribusi_roi(
    pred_cls: np.ndarray,
    x_tab: np.ndarray,
    c2c_fin: np.ndarray,
    area_3p_scale: Any = None,
    svr_3p: dict[str, Any] | None = None,
) -> np.ndarray:
    """Mengonversi prediksi kelas ROI ke estimasi ekor (dengan kalibrasi SVR untuk kelas 3+)."""
    del area_3p_scale
    cnt = np.array([c2c_fin[int(c)] for c in pred_cls], dtype=np.float32)
    m3 = np.asarray(pred_cls) == 3
    if len(cnt) and m3.any() and svr_3p is not None:
        est = np.clip(
            svr_3p["model"].predict(svr_3p["scaler"].transform(x_tab[m3])), 3.0, 25.0
        ).astype(np.float32)
        cnt[m3] = 0.35 * cnt[m3] + 0.65 * est
    return cnt


def _fit_square_tile(arr_rgb: np.ndarray, tile_sz: int, bg_col: tuple[int, int, int]) -> Image.Image:
    ih_t, iw_t = arr_rgb.shape[:2]
    sc = min((tile_sz - 12) / float(max(1, iw_t)), (tile_sz - 12) / float(max(1, ih_t)))
    nw, nh = max(1, int(iw_t * sc)), max(1, int(ih_t * sc))
    res = Image.fromarray(arr_rgb).resize((nw, nh), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (tile_sz, tile_sz), bg_col)
    tile.paste(res, ((tile_sz - nw) // 2, (tile_sz - nh) // 2))
    return tile


def build_roi_feature_mosaic(
    patch_bgr: np.ndarray, comp_m: np.ndarray, med_area: float, tile_sz: int = 220
) -> np.ndarray:
    """Membuat mozaik 2x2 visual ciri ROI: patch asli, skeleton, defek, dan matriks GLCM."""
    cnts, _ = cv2.findContours(comp_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vis_def = cv2.cvtColor(patch_bgr.copy(), cv2.COLOR_BGR2RGB)
    if cnts:
        cnt = max(cnts, key=cv2.contourArea)
        cv2.drawContours(vis_def, [cnt], -1, (0, 210, 95), 2)
        hull_pts = cv2.convexHull(cnt)
        cv2.drawContours(vis_def, [hull_pts], -1, (245, 166, 35), 2)
        hidx = cv2.convexHull(cnt, returnPoints=False)
        if hidx is not None and len(hidx) >= 3 and len(cnt) >= 4:
            dfs = cv2.convexityDefects(cnt, hidx)
            if dfs is not None:
                thresh = max(2.0, 0.10 * np.sqrt(max(1.0, med_area)))
                for row in dfs.reshape(-1, 4):
                    if row[3] / 256.0 >= thresh:
                        cv2.circle(vis_def, tuple(cnt[row[2]][0]), 4, (235, 65, 50), -1)

    sk = skeletonize(comp_m > 0).astype(np.uint8) * 255
    sk = cv2.dilate(sk, np.ones((3, 3), np.uint8), iterations=1)
    vis_skel = np.full((comp_m.shape[0], comp_m.shape[1], 3), (9, 30, 53), dtype=np.uint8)
    vis_skel[sk > 0] = (255, 255, 255)

    _, _, _, p_glcm = glcm_cepat(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY))
    p_norm = np.power(np.clip(p_glcm / max(1e-6, p_glcm.max()), 0.0, 1.0), 0.55)
    glcm_rgb = (_GLCM_CMAP(p_norm)[:, :, :3] * 255).astype(np.uint8)
    glcm_big = cv2.resize(glcm_rgb, (tile_sz, tile_sz), interpolation=cv2.INTER_NEAREST)

    gap = 12
    side = tile_sz * 2 + gap * 3
    canvas = Image.new("RGB", (side, side), (244, 249, 253))
    canvas.paste(_fit_square_tile(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB), tile_sz, (232, 236, 240)), (gap, gap))
    canvas.paste(_fit_square_tile(vis_skel, tile_sz, (9, 30, 53)), (gap * 2 + tile_sz, gap))
    canvas.paste(_fit_square_tile(vis_def, tile_sz, (232, 236, 240)), (gap, gap * 2 + tile_sz))
    canvas.paste(Image.fromarray(glcm_big), (gap * 2 + tile_sz, gap * 2 + tile_sz))
    return np.array(canvas)


def draw_detection_overlay(
    bgr_img: np.ndarray, boxes: list[list[float]], pred_cls: np.ndarray
) -> np.ndarray:
    """Menggambar kotak deteksi hijau + label kelas (1, 2, 3+) di atas citra asli."""
    out = bgr_img.copy()
    ih, iw = out.shape[:2]
    thick = max(2, int(round(min(ih, iw) / 280.0)))
    font_sc = max(0.55, min(ih, iw) / 1100.0)
    tag_h = max(22, int(round(28 * font_sc)))

    for bx, cls in zip(boxes, pred_cls):
        if int(cls) <= 0:
            continue
        x1, y1, x2, y2 = int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])
        box_col = (0, 200, 80) if int(cls) == 1 else ((35, 166, 245) if int(cls) == 2 else (50, 90, 235))
        cv2.rectangle(out, (x1, y1), (x2, y2), box_col, thick)
        lbl = CLASS_NAMES[int(cls)]
        tag_w = max(24, int(round(24 * len(lbl) * font_sc + 10)))
        ty1 = max(0, y1 - tag_h)
        cv2.rectangle(out, (x1, ty1), (min(iw, x1 + tag_w), max(tag_h, y1)), box_col, -1)
        cv2.putText(
            out,
            lbl,
            (x1 + 5, max(tag_h - 6, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_sc,
            (255, 255, 255),
            max(2, thick - 1),
            cv2.LINE_AA,
        )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def run_inference(
    pil_img: Image.Image,
    bundle: dict[str, Any],
    cnn_model: nn.Module,
    margin_crop_pct: int = 0,
    inspect_fish_idx: int = 0,
    drop_rim: bool = False,
) -> dict[str, Any]:
    """Menjalankan seluruh pipeline 4 tahap dari citra input hingga total benih ikan."""
    t0 = time.perf_counter()
    rgb_in = prepare_rgb_image(pil_img, margin_crop_pct=margin_crop_pct)
    bgr_u = cv2.cvtColor(rgb_in, cv2.COLOR_RGB2BGR)

    best_cfg = bundle["BEST_CFG"]
    _, _, l_clean, lab_clean, _ = praproses_tahap1(bgr_u)
    ih, iw = l_clean.shape

    _, mask_bin, _ = buat_mask_objek(l_clean, lab_clean, best_cfg[0], best_cfg[1])
    _, _, mask_clean, min_area = bersihkan_morfologi(mask_bin, iw, ih, SE_CLOSE)
    label_map, rois, areas, comp_ids = pisahkan_komponen_watershed(
        mask_clean, min_area, best_cfg[2], drop_rim=drop_rim
    )

    crops_u, xtab_u, boxes_u, pms_u, valid_areas = [], [], [], [], []
    med_a = float(np.median(areas)) if areas else 1.0
    med_b = float(np.median([(q[2] - q[0]) * (q[3] - q[1]) for q in rois])) if rois else 1.0

    for cid, bx, ar in zip(comp_ids, rois, areas):
        rgb_p, pm_p = potong_roi_skala_asli(
            bgr_u, label_map, cid, bx, rotate_ellipse=best_cfg[3]
        )
        if rgb_p is not None and pm_p is not None:
            crops_u.append(rgb_p)
            boxes_u.append(bx)
            pms_u.append(pm_p)
            valid_areas.append(ar)
            xtab_u.append(ekstrak_ciri_cepat(pm_p, bx, ar, iw, ih, med_a, med_b))

    vis_praproses = cv2.cvtColor(l_clean, cv2.COLOR_GRAY2RGB)
    vis_mask = cv2.cvtColor(mask_clean, cv2.COLOR_GRAY2RGB)

    if not crops_u:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "total_ikan": 0,
            "total_rois": 0,
            "class_counts": [0, 0, 0, 0],
            "elapsed_ms": elapsed_ms,
            "input_rgb": rgb_in,
            "vis_praproses": vis_praproses,
            "vis_mask": vis_mask,
            "vis_mosaic": None,
            "vis_pred": rgb_in.copy(),
            "inspected_roi_num": 0,
            "fish_roi_options": [],
            "roi_records": [],
        }

    xtab_arr = np.vstack(xtab_u)
    emb_u, prob_u = ekstrak_fitur_cnn_batch(crops_u, cnn_model)
    tab_weight = float(bundle.get("tab_weight", 1.0))
    feats = np.hstack(
        [
            bundle["pca_ft"].transform(bundle["sc_e_ft"].transform(emb_u)),
            bundle["sc_t_ft"].transform(xtab_arr) * tab_weight,
            prob_u * 3.0,
        ]
    )
    pr_cls = bundle["svm_clf"].predict(feats)
    contribs = estimasi_kontribusi_roi(
        pr_cls, xtab_arr, bundle["c2c_fin"], bundle.get("area_3p_scale"), bundle.get("svr_3p")
    )

    total_ikan = int(round(float(contribs.sum())))
    class_counts = np.bincount(pr_cls.astype(int), minlength=4).tolist()
    vis_pred = draw_detection_overlay(bgr_u, boxes_u, pr_cls)

    fish_indices = [i for i, c in enumerate(pr_cls) if int(c) > 0]
    if fish_indices:
        pos = min(max(0, inspect_fish_idx), len(fish_indices) - 1)
        chosen_idx = fish_indices[pos]
    else:
        chosen_idx = int(np.argmax(valid_areas))

    patch_bgr, comp_m = pms_u[chosen_idx]
    vis_mosaic = build_roi_feature_mosaic(patch_bgr, comp_m, med_a)

    roi_records = []
    for idx, (bx, cls, cntr, xrow, pvec) in enumerate(
        zip(boxes_u, pr_cls, contribs, xtab_arr, prob_u)
    ):
        roi_records.append(
            {
                "ROI": idx + 1,
                "Kelas": CLASS_NAMES[int(cls)],
                "Kontribusi": round(float(cntr), 2),
                "Skel_Norm": round(float(xrow[12]), 2),
                "Defek": int(round(float(xrow[15]))),
                "GLCM_Contrast": round(float(xrow[16]), 2),
                "Prob_CNN": round(float(pvec[int(cls)]), 3),
                "BBox": f"[{int(bx[0])}, {int(bx[1])}, {int(bx[2])}, {int(bx[3])}]",
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "total_ikan": total_ikan,
        "total_rois": len(boxes_u),
        "class_counts": class_counts,
        "elapsed_ms": elapsed_ms,
        "input_rgb": rgb_in,
        "vis_praproses": vis_praproses,
        "vis_mask": vis_mask,
        "vis_mosaic": vis_mosaic,
        "vis_pred": vis_pred,
        "fish_roi_options": [i + 1 for i in fish_indices],
        "inspected_roi_num": chosen_idx + 1,
        "roi_records": roi_records,
    }


def read_yolo_gt_count(label_path: pathlib.Path) -> int | None:
    """Menghitung jumlah objek Ground Truth dari file label YOLO (.txt)."""
    if not label_path.exists():
        return None
    lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return len(lines)


def list_sample_test_images(dataset_dir: str | pathlib.Path) -> list[dict[str, Any]]:
    """Mengambil daftar contoh citra uji perwakilan di berbagai kepadatan dari dataset/test/."""
    ds_path = pathlib.Path(dataset_dir)
    img_dir = ds_path / "test" / "images"
    lbl_dir = ds_path / "test" / "labels"
    if not img_dir.exists():
        return []

    buckets: dict[str, list[dict[str, Any]]] = {
        "Kosong (0 ekor)": [],
        "Rendah (1–5 ekor)": [],
        "Sedang (6–15 ekor)": [],
        "Tinggi (>15 ekor)": [],
    }
    for img_p in sorted(img_dir.glob("*.*")):
        if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        gt = read_yolo_gt_count(lbl_dir / f"{img_p.stem}.txt")
        if gt is None:
            continue
        if gt == 0:
            key = "Kosong (0 ekor)"
        elif gt <= 5:
            key = "Rendah (1–5 ekor)"
        elif gt <= 15:
            key = "Sedang (6–15 ekor)"
        else:
            key = "Tinggi (>15 ekor)"
        if len(buckets[key]) < 4:
            buckets[key].append(
                {
                    "label": f"{key} · {img_p.name} (GT: {gt} ekor)",
                    "path": img_p,
                    "gt": gt,
                    "category": key,
                }
            )

    samples = []
    for key in ["Rendah (1–5 ekor)", "Sedang (6–15 ekor)", "Tinggi (>15 ekor)", "Kosong (0 ekor)"]:
        samples.extend(buckets[key])
    return samples


def list_dataset_images(
    dataset_dir: str | pathlib.Path,
    split: str = "test",
) -> list[dict[str, Any]]:
    """Mengambil seluruh citra beserta ground truth dari split dataset (test/valid/train)."""
    ds_path = pathlib.Path(dataset_dir)
    img_dir = ds_path / split / "images"
    lbl_dir = ds_path / split / "labels"
    if not img_dir.exists():
        return []

    items: list[dict[str, Any]] = []
    for img_p in sorted(img_dir.glob("*.*")):
        if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        gt = read_yolo_gt_count(lbl_dir / f"{img_p.stem}.txt")
        if gt is None:
            cat = "Tanpa Label"
            gt_txt = "-"
        elif gt == 0:
            cat = "Kosong (0 ekor)"
            gt_txt = "0 ekor"
        elif gt <= 5:
            cat = "Rendah (1–5 ekor)"
            gt_txt = f"{gt} ekor"
        elif gt <= 15:
            cat = "Sedang (6–15 ekor)"
            gt_txt = f"{gt} ekor"
        else:
            cat = "Tinggi (>15 ekor)"
            gt_txt = f"{gt} ekor"

        items.append(
            {
                "label": f"{img_p.name} · {cat} (GT: {gt_txt})",
                "path": img_p,
                "gt": gt,
                "category": cat,
                "split": split,
            }
        )
    return items
