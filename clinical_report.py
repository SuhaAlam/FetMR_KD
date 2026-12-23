"""
clinical_report.py — physician-facing fetal brain MRI report (PDF) for every CRL subject (test split by default)
==============================================================================================================
Per subject: pdf/<scan>_report.pdf (4 pages: summary with impression + abnormality index + confidence, GA, biometry and
volumes with GA-matched normal ranges; segmentation images with measurement lines; growth charts; explainability) +
subjects/<scan>/ (page PNGs, report.txt, report.json) + reports/<scan>_report.txt; cohort summary.csv, tables, figures.
The engine is report_common.py (also used by feta_eval.py, feta_eval2.py and app.py).
  conda activate voxtell && python clinical_report.py --voxtell     # VoxTell teacher maps for the report subjects
  conda activate base    && python clinical_report.py               # everything else
Options: CRL_REPORT_SPLIT=test (default) | val.  Output: results_clinical_reports/
"""
import os, sys
SPLIT = os.environ.get("CRL_REPORT_SPLIT", "test")
QUICK = "--quick" in sys.argv

if "--voxtell" in sys.argv:                                   # voxtell env: no monai / kd_common needed
    from zs_common import read_split
    import make_teachers as mk
    fs = read_split((SPLIT,))[SPLIT]; mk.voxtell_maps(fs[:4] if QUICK else fs); sys.exit(0)

import time, pickle
import numpy as np, pandas as pd
import kd_common as kc
import report_common as rc
from zs_common import read_split
import make_teachers as mk

OUT = "/tmp/clinical_quick" if QUICK else os.environ.get("CLINICAL_REPORTS", os.path.join(kc.SEG, "results_clinical_reports"))
for d in ("subjects", "pdf", "reports", "tables", "article_figures"):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)


def main():
    fs = read_split((SPLIT,))[SPLIT]; fs = fs[:4] if QUICK else fs
    mk.medsam_maps(fs)
    import ga_regression as gr
    crl = pickle.load(open(os.path.join(gr.GA_ROOT, "features_C4.pkl"), "rb"))
    if QUICK:
        gr.SEEDS[:] = [0]
    res, _ = gr.deep_head("LangGuided", crl, gr.age_anchors())
    keys, _, yp = res[SPLIT]
    H7 = {k: dict(ga_pred=float(p), ga_sd=float(res[f"{SPLIT}_sd"][i]), dist=res[f"{SPLIT}_dist"][i], att=res[f"{SPLIT}_att"][i],
                  pos=crl[k]["pos"]) for i, (k, p) in enumerate(zip(keys, yp))}
    cfg = kc.baseline_cfg("SwinUNETR3D"); model = rc.load_model(); ref = rc.Reference(model, cfg)
    rel = kc.teacher_reliability().numpy(); rows = []
    for i, f in enumerate(fs):
        t0 = time.time(); s = dict(id=f["scan"], ga=f["ga"], dataset=f"CRL-2025 ({SPLIT})", out=OUT,
                                   sequence="T2-weighted, super-resolution 3D reconstruction")
        r = rc.measure_file(model, cfg, f)
        teachers = {t: np.load(kc.teacher_path(t, s["id"]))[(slice(None),) + r["sl"]] for t in ("medsam", "voxtell")
                    if os.path.exists(kc.teacher_path(t, s["id"]))}
        info = rc.analyse(r, ref, s["ga"], teachers, H7.get(s["id"]), rel)
        gtc = rc.coarse_of(r["gt"]); co = r["coarse"]
        dsil = {x: float(2 * (co[j] & gtc[j]).sum() / max(1, co[j].sum() + gtc[j].sum())) for j, x in enumerate(rc.REG)}
        rc.write_outputs(s, r, info, ref, extra_json=dict(dice_vs_silver_labels=dsil,
                                                          teacher_weights={x: list(map(float, rel[:, j])) for j, x in enumerate(rc.REG)}))
        rows.append(dict(**rc.summary_row(s, info), **{f"dice_{x}": dsil[x] for x in rc.REG}))
        print(f"  [{i + 1}/{len(fs)}] {s['id']} GA {s['ga']:.1f}: {info['impression']} ({info['confidence']}), index {info['percentile']:.0f}  ({time.time() - t0:.0f} s)", flush=True)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    V = rc.cohort_figures(S, ref, os.path.join(OUT, "article_figures"), f"CRL-2025 {SPLIT}")
    V = pd.concat([V, pd.DataFrame([dict(check="specificity on normal CRL subjects (Normal-appearing / all)",
                                         value=(S.impression == "Normal-appearing").mean(), p=np.nan, n=len(S))])])
    V.to_csv(os.path.join(OUT, "tables", "explanation_validity.csv"), index=False)
    pd.DataFrame([dict(measure=rc.MEASURES[k][0], mean=S[k].mean(), sd=S[k].std(), mean_abs_z=S[f"z_{k}"].abs().mean(),
                       pct_outside_2sd=100 * (S[f"z_{k}"].abs() > 2).mean()) for k in rc.MEASURES]).to_csv(os.path.join(OUT, "tables", "measurements_summary.csv"), index=False)
    print("\n" + V.round(3).to_string(index=False)); print("\nPDF reports ->", os.path.join(OUT, "pdf"))


if __name__ == "__main__":
    main()
