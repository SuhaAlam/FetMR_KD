# FetMR-KD

Code for **FetMR-KD: Adaptive Multi-Teacher Vision–Language Knowledge Distillation Framework for Fetal Brain MRI Analysis**.

FetMR-KD trains a 3D segmentation network (SwinUNETR) for 32 fetal brain structures with the help of two frozen
vision–language teachers: MedSAM with a small few-shot head, applied to axial slices, and VoxTell, a text-promptable
3D model used zero-shot. The two teachers are combined with a reliability-adaptive fusion and distilled into the
student. The trained student is then reused for gestational age (GA) estimation, including a language-guided head
built on BiomedCLIP age prompts, and for a normative clinical analysis that produces a PDF report per subject.
External validation is done on FeTA 2.4.

This repository covers the proposed framework only. The supervised baseline networks and the full zero-/few-shot
VLM benchmark from the paper are not included, apart from the two scripts needed to build the teachers.

## Repository contents

| Part | Files |
|---|---|
| Shared code | `seg_common.py` (data pipeline, training, metrics), `zs_common.py` (targets, data split, evaluation), `vlm_helpers.py`, `transunet.py` |
| Teachers | `fs_common.py`, `fs_run.py` (MedSAM few-shot head), `zs_voxtell.py` (VoxTell zero-shot), `make_teachers.py` |
| Distillation (C0–C5) | `kd_common.py`, `kd_c0_baseline_seed.py`, `kd_c1_medsam.py`, `kd_c2_voxtell.py`, `kd_c3_dual.py`, `kd_c4_adaptive.py`, `kd_c5_full.py`, `kd_lowlabel.py`, `kd_compare.py` |
| GA estimation | `ga_regression.py` (seven heads, H1–H7) |
| Clinical analysis | `report_common.py`, `clinical_report.py` |
| External validation | `feta_eval.py`, `feta_voxtell.py`, `feta_eval2.py`, `feta_finetune.py` |
| Web app | `app.py`, `app_voxtell.py` |
| Run scripts | `run_teachers.sh`, `run_ablation.sh`, `run_seeds.sh`, `run_lowlabel.sh`, `run_ga_clinical.sh`, `run_feta.sh` |
| Data split | `data/split.csv` (fetus-level train/val/test split used in the paper) |

The configurations of the ablation are:

| Config | Teachers | Fusion | Alignment |
|---|---|---|---|
| C0 | none | – | – |
| C1 | MedSAM | single | – |
| C2 | VoxTell | single | – |
| C3 | MedSAM + VoxTell | equal weights | – |
| **C4 (proposed)** | MedSAM + VoxTell | reliability-adaptive | – |
| C5 | MedSAM + VoxTell | reliability-adaptive | text anchors |

## Installation

Two conda environments are used, because VoxTell has its own dependencies.

```bash
conda create -n fetmr python=3.11 && conda activate fetmr
pip install -r requirements.txt

conda create -n voxtell python=3.11 && conda activate voxtell
pip install voxtell
```

The pretrained weights of MedSAM (`flaviagiammarino/medsam-vit-base`), BiomedCLIP and VoxTell are downloaded
automatically on first use. All experiments in the paper were run on a single NVIDIA RTX 4090 GPU.

## Data

1. **CRL-2025.** Download the subject reconstructions and the T2w atlas from Harvard Dataverse
   (doi:10.7910/DVN/A7YSH7 and doi:10.7910/DVN/QOO75G). The subject scans come without labels; the silver labels
   used in the paper were produced by age-matched multi-atlas propagation from the atlas (ANTsPy affine + SyN,
   majority voting), as described in Section 3.1 of the paper.
2. **FeTA 2.4.** Request access from the FeTA organisers. It is only needed for the external validation.

All paths are relative to one working folder, set with `FETMR_ROOT` (default: `./workspace`):

```
workspace/
  Data/
    crl2025_split/
      split.csv                 # copy of data/split.csv
      train/images, train/labels
      val/images,   val/labels
      test/images,  test/labels
    T2W Atlas/GA21 ... GA37/    # t2w_GA<week>_atlas.nii.gz, t2w_GA<week>_tissue.nii.gz
    feta_2.4/                   # sub-xxx/anat/*_T2w.nii.gz, participants.tsv
```

Each folder can also be set on its own (`FETAL_DATA`, `FETAL_ATLAS`, `FETA_DIR`, `KD_RESULTS`, `GA_RESULTS`, ...).
Results are written next to the data in `workspace/` (`results_kd/`, `results_ga/`, `results_clinical_reports/`,
`results_feta/`, `results_feta2/`, `results_feta_ft/`).

## Running the experiments

Run the steps in this order from the repository folder, in the `fetmr` environment unless noted otherwise.

```bash
export FETMR_ROOT=/path/to/workspace

bash run_teachers.sh       # MedSAM head (K = 10), VoxTell maps, teacher reliability, text anchors
bash run_ablation.sh       # C0-C5, seed 42, plus tables and figures (results_kd/ablation_tables)
bash run_seeds.sh          # C0 and C4 with seeds 43 and 44
bash run_lowlabel.sh       # 10 % labelled scans: C0 vs C4
bash run_ga_clinical.sh    # GA heads H1-H7 and the clinical reports for the CRL-2025 test set
bash run_feta.sh           # external validation on FeTA 2.4
```

Every training script accepts `--quick` for a short check of the pipeline (2 epochs, a few scans,
results in `/tmp`). Finished runs are skipped, so a script can be restarted after an interruption.

A single configuration can be trained directly, for example the proposed model:

```bash
python kd_c4_adaptive.py --student SwinUNETR3D --seed 42
```

Each run folder (`results_kd/<student>_<config>_seed<seed>/`) contains the best weights, the training log, per-scan
and per-structure metrics (Dice, IoU, precision, recall, specificity, HD, HD95, ASSD, NSD@1 mm, volumetric
similarity, volume error), summary tables with confidence intervals and the predicted label maps.

### Main settings

| | |
|---|---|
| Student | SwinUNETR3D, 96³ patches (4 per scan), AdamW 1e-4, weight decay 1e-4, cosine schedule, up to 150 epochs, patience 50 |
| Distillation | 8 coarse targets, trust-weighted BCE, λ_KD = 0.5, reliability temperature τ = 0.05 |
| MedSAM head | two 3×3 conv blocks + 1×1 conv, 1500 iterations, batch 32, AdamW 1e-3 |
| GA head H7 | attention pooling, BiomedCLIP age prompts 20–38 weeks, five-seed ensemble |
| Clinical rules | 95th percentile of validation deviation scores, atrial width ≥ 10 mm with z ≥ 2, GA gap > 2 weeks |

## Web application

`app.py` starts a local Gradio interface (http://localhost:7860). It takes a reconstructed T2w volume (NIfTI) and,
optionally, the clinical GA, aligns it to the matching atlas week, runs both teachers, the student and the GA head,
and returns the segmentation and the PDF report.

```bash
python app.py                                  # web interface
python app.py --test /path/to/scan.nii.gz 30   # one case from the command line
```

It needs the trained C4 model, the MedSAM head and the normal reference created by `clinical_report.py`.
VoxTell is called in the `voxtell` environment through `VOXTELL_CMD`
(default `conda run --no-capture-output -n voxtell python`).

The reports are research output. They are not meant for clinical diagnosis.

## Citation

If you use this code, please cite:

```bibtex
@article{suha2026fetmrkd,
  title   = {FetMR-KD: Adaptive Multi-Teacher Vision--Language Knowledge Distillation Framework for Fetal Brain MRI Analysis},
  author  = {Suha, Sayma Alam and Shahriyar, Rifat},
  journal = {(under review)},
  year    = {2026}
}
```

Please also cite the datasets (CRL-2025, FeTA) and the models used as teachers (MedSAM, VoxTell, BiomedCLIP).

## License

MIT, see `LICENSE`. Datasets and pretrained models keep their own licences.
