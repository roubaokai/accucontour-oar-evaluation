# OAR Segmentation Evaluation

This repository contains the analysis code for the following study:

> **Evaluation of Automatic Segmentation for Abdominal Organs at Risk in Pancreatic Cancer Radiotherapy: A Geometric and Dosimetric Analysis with Focus on the Duodenum**

## Overview

`oar_segmentation_evaluation.py` performs batch geometric evaluation of automatic versus manually corrected organ-at-risk (OAR) contours from DICOM RTSTRUCT files. For each case, it computes:

- **DSC** – Dice Similarity Coefficient
- **HD95** – 95th percentile Hausdorff Distance (computed as the maximum of the 95th percentile distances in both directions, A→B and B→A)
- **ASD** – Average Surface Distance
- **RVE** – Relative Volume Error

Results are exported as CSV files for downstream statistical analysis.

## Requirements

- Python 3.10+
- [pydicom](https://pydicom.github.io/)
- [SimpleITK](https://simpleitk.org/)
- [rt_utils](https://github.com/qurit/rt-utils)
- [numpy](https://numpy.org/)
- [pandas](https://pandas.pydata.org/)

Install dependencies:

```bash
pip install pydicom SimpleITK rt_utils numpy pandas
```

## Usage

1. Set `WORK_DIR` in the script to the path of your data directory. Each subdirectory should contain one patient's planning CT DICOM series and the corresponding RTSTRUCT file.

2. Update `RENAME_MAP` if your TPS uses different ROI naming conventions.

3. Run:

```bash
python oar_segmentation_evaluation.py
```

4. Outputs:
   - `all_metrics_with_missing.csv` – geometric metrics for all cases and organs
   - `qc_log_with_missing.csv` – log of missing ROIs, empty masks, or processing errors

## Data Availability

Patient data are not publicly available due to privacy regulations. The code is provided to ensure transparency and reproducibility of the reported methodology.

## Citation

If you use this code, please cite the corresponding paper (citation to be updated upon publication).

## License

MIT License
