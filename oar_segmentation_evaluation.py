import os
import shutil
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from rt_utils import RTStructBuilder

# =========================================================
# 路径配置
# =========================================================
WORK_DIR = ""

# 是否备份原始 RTSTRUCT
MAKE_BACKUP = True

# 是否输出一个重命名后的新 RTSTRUCT
SAVE_AS_NEW_RTSTRUCT = True

# 重命名后文件后缀
RENAMED_SUFFIX = "_renamed"

# 输出文件
OUT_METRICS_CSV = "all_metrics_with_missing.csv"
OUT_QC_CSV = "qc_log_with_missing.csv"

# =========================================================
# ROI命名映射
# 你TPS里的原始命名  -> 标准命名
# =========================================================
RENAME_MAP = {
    "Duodenum": "Duodenum_AI",
    "Duodenum_Copy": "Duodenum_REF",

    "Stomach": "Stomach_AI",
    "Stomach_Copy": "Stomach_REF",

    "Liver": "Liver_AI",
    "Liver_Copy": "Liver_REF",

    "SpinalCord": "SpinalCord_AI",
    "SpinalCord_Copy": "SpinalCord_REF",

    "Kidney_L": "Kidney_L_AI",
    "Kidney_L_Copy": "Kidney_L_REF",

    "Kidney_R": "Kidney_R_AI",
    "Kidney_R_Copy": "Kidney_R_REF",
}

ORGANS = [
    "Duodenum",
    "Stomach",
    "Liver",
    "SpinalCord",
    "Kidney_L",
    "Kidney_R",
]


# =========================================================
# 工具函数
# =========================================================
def find_rtstruct(case_dir: str) -> str:
    """
    在病例目录中寻找 RTSTRUCT 文件
    """
    for f in os.listdir(case_dir):
        if not f.lower().endswith(".dcm"):
            continue
        path = os.path.join(case_dir, f)
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
            if getattr(ds, "Modality", "") == "RTSTRUCT":
                return path
        except Exception:
            continue

    # 若Modality识别失败，退一步按文件名找
    for f in os.listdir(case_dir):
        if f.lower().endswith(".dcm") and "RTSTRUCT" in f.upper():
            return os.path.join(case_dir, f)

    raise FileNotFoundError(f"RTSTRUCT not found in {case_dir}")


def load_ct(case_dir: str) -> sitk.Image:
    """
    读取CT序列
    """
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(case_dir)
    if not series_ids:
        raise RuntimeError(f"No DICOM CT series found in {case_dir}")

    series_files = reader.GetGDCMSeriesFileNames(case_dir, series_ids[0])
    reader.SetFileNames(series_files)
    return reader.Execute()


def rename_roi(rt_path: str) -> str:
    """
    重命名 RTSTRUCT 中的 ROIName
    返回重命名后的 RTSTRUCT 路径
    """
    ds = pydicom.dcmread(rt_path)

    if MAKE_BACKUP:
        backup_path = rt_path.replace(".dcm", "_backup.dcm")
        if not os.path.exists(backup_path):
            shutil.copy2(rt_path, backup_path)

    # 改 StructureSetROISequence 中的 ROIName
    if hasattr(ds, "StructureSetROISequence"):
        for roi in ds.StructureSetROISequence:
            old_name = str(roi.ROIName)
            if old_name in RENAME_MAP:
                new_name = RENAME_MAP[old_name]
                print(f"    {old_name} -> {new_name}")
                roi.ROIName = new_name

    # 改 RTROIObservationsSequence 中的 ROIObservationLabel（若存在）
    if hasattr(ds, "RTROIObservationsSequence"):
        for obs in ds.RTROIObservationsSequence:
            if hasattr(obs, "ROIObservationLabel"):
                old_label = str(obs.ROIObservationLabel)
                if old_label in RENAME_MAP:
                    obs.ROIObservationLabel = RENAME_MAP[old_label]

    if SAVE_AS_NEW_RTSTRUCT:
        new_path = rt_path.replace(".dcm", f"{RENAMED_SUFFIX}.dcm")
    else:
        new_path = rt_path

    ds.save_as(new_path)
    return new_path


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    inter = np.logical_and(a, b).sum()
    denom = a.sum() + b.sum()
    if denom == 0:
        return np.nan
    return 2.0 * inter / denom


def volume(mask: np.ndarray, spacing) -> float:
    voxel_vol_mm3 = float(spacing[0] * spacing[1] * spacing[2])
    return mask.sum() * voxel_vol_mm3 / 1000.0


def rve(mask_ai: np.ndarray, mask_ref: np.ndarray, spacing) -> float:
    v_ai = volume(mask_ai, spacing)
    v_ref = volume(mask_ref, spacing)
    if v_ref == 0:
        return np.nan
    return (v_ai - v_ref) / v_ref * 100.0


def mask_to_img(mask: np.ndarray, spacing):
    arr = np.transpose(mask, (2, 0, 1)).astype(np.uint8)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(tuple(float(x) for x in spacing))
    return sitk.Cast(img > 0, sitk.sitkUInt8)


def hd95_asd(mask_a: np.ndarray, mask_b: np.ndarray, spacing):
    """
    对称HD95和ASD
    """
    img_a = mask_to_img(mask_a, spacing)
    img_b = mask_to_img(mask_b, spacing)

    surf_a = sitk.LabelContour(img_a)
    surf_b = sitk.LabelContour(img_b)

    # A -> B
    dist_b = sitk.Abs(
        sitk.SignedMaurerDistanceMap(
            surf_b,
            squaredDistance=False,
            useImageSpacing=True
        )
    )
    arr_dist_b = sitk.GetArrayFromImage(dist_b)
    arr_surf_a = sitk.GetArrayFromImage(surf_a) > 0
    d_ab = arr_dist_b[arr_surf_a]

    # B -> A
    dist_a = sitk.Abs(
        sitk.SignedMaurerDistanceMap(
            surf_a,
            squaredDistance=False,
            useImageSpacing=True
        )
    )
    arr_dist_a = sitk.GetArrayFromImage(dist_a)
    arr_surf_b = sitk.GetArrayFromImage(surf_b) > 0
    d_ba = arr_dist_a[arr_surf_b]

    if len(d_ab) == 0 or len(d_ba) == 0:
        return np.nan, np.nan

    hd95 = max(np.percentile(d_ab, 95), np.percentile(d_ba, 95))
    asd = (d_ab.mean() + d_ba.mean()) / 2.0
    return float(hd95), float(asd)


# =========================================================
# 主流程
# =========================================================
def main():
    results = []
    qc_logs = []

    case_dirs = [
        d for d in os.listdir(WORK_DIR)
        if os.path.isdir(os.path.join(WORK_DIR, d)) and not d.startswith(".")
    ]
    case_dirs = sorted(case_dirs)

    print("将处理以下病例：")
    for c in case_dirs:
        print(" -", c)

    for case in case_dirs:
        print(f"\n====== {case} ======")
        case_dir = os.path.join(WORK_DIR, case)

        try:
            rt = find_rtstruct(case_dir)
            print("  RTSTRUCT:", os.path.basename(rt))

            rt_new = rename_roi(rt)
            print("  重命名后:", os.path.basename(rt_new))

            ct = load_ct(case_dir)
            spacing = ct.GetSpacing()

            rtstruct = RTStructBuilder.create_from(
                dicom_series_path=case_dir,
                rt_struct_path=rt_new
            )

            rois = rtstruct.get_roi_names()
            print("  ROI:", rois)

            for organ in ORGANS:
                ai = f"{organ}_AI"
                ref = f"{organ}_REF"

                # 1. 缺少ROI
                if ai not in rois or ref not in rois:
                    results.append({
                        "case": case,
                        "organ": organ,
                        "DSC": None,
                        "HD95": None,
                        "ASD": None,
                        "RVE": None,
                        "AI_volume_cc": None,
                        "REF_volume_cc": None,
                        "note": "missing ROI"
                    })
                    qc_logs.append({
                        "case": case,
                        "organ": organ,
                        "issue": "missing ROI"
                    })
                    print(f"  {organ}: missing ROI")
                    continue

                try:
                    mask_ai = rtstruct.get_roi_mask_by_name(ai)
                    mask_ref = rtstruct.get_roi_mask_by_name(ref)

                    # 2. 空mask
                    if mask_ai.sum() == 0 or mask_ref.sum() == 0:
                        results.append({
                            "case": case,
                            "organ": organ,
                            "DSC": None,
                            "HD95": None,
                            "ASD": None,
                            "RVE": None,
                            "AI_volume_cc": None,
                            "REF_volume_cc": None,
                            "note": "empty mask"
                        })
                        qc_logs.append({
                            "case": case,
                            "organ": organ,
                            "issue": "empty mask"
                        })
                        print(f"  {organ}: empty mask")
                        continue

                    # 3. 正常计算
                    dsc = dice(mask_ai, mask_ref)
                    hd95, asd = hd95_asd(mask_ai, mask_ref, spacing)
                    r = rve(mask_ai, mask_ref, spacing)
                    v_ai = volume(mask_ai, spacing)
                    v_ref = volume(mask_ref, spacing)

                    results.append({
                        "case": case,
                        "organ": organ,
                        "DSC": dsc,
                        "HD95": hd95,
                        "ASD": asd,
                        "RVE": r,
                        "AI_volume_cc": v_ai,
                        "REF_volume_cc": v_ref,
                        "note": ""
                    })

                    print(f"  {organ}: DSC={dsc:.3f}, HD95={hd95:.3f}, ASD={asd:.3f}, RVE={r:.2f}%")

                except Exception as e:
                    results.append({
                        "case": case,
                        "organ": organ,
                        "DSC": None,
                        "HD95": None,
                        "ASD": None,
                        "RVE": None,
                        "AI_volume_cc": None,
                        "REF_volume_cc": None,
                        "note": f"error: {str(e)}"
                    })
                    qc_logs.append({
                        "case": case,
                        "organ": organ,
                        "issue": f"error: {str(e)}"
                    })
                    print(f"  {organ}: error -> {e}")

        except Exception as e:
            print("  整例失败:", e)
            for organ in ORGANS:
                results.append({
                    "case": case,
                    "organ": organ,
                    "DSC": None,
                    "HD95": None,
                    "ASD": None,
                    "RVE": None,
                    "AI_volume_cc": None,
                    "REF_volume_cc": None,
                    "note": f"case failed: {str(e)}"
                })
                qc_logs.append({
                    "case": case,
                    "organ": organ,
                    "issue": f"case failed: {str(e)}"
                })

    df = pd.DataFrame(results)
    qc = pd.DataFrame(qc_logs)

    out_metrics = os.path.join(WORK_DIR, OUT_METRICS_CSV)
    out_qc = os.path.join(WORK_DIR, OUT_QC_CSV)

    df.to_csv(out_metrics, index=False, encoding="utf-8-sig")
    qc.to_csv(out_qc, index=False, encoding="utf-8-sig")

    print("\n====================")
    print("处理完成")
    print("结果文件：", out_metrics)
    print("QC日志：", out_qc)
    print("====================")

    print("\n缺失/异常统计：")
    print(df["note"].value_counts(dropna=False))


if __name__ == "__main__":
    main()