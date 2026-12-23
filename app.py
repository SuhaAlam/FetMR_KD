"""
app.py — local web platform for the proposed model (Gradio, http://127.0.0.1:7860)
=================================================================================
Upload a reconstructed fetal brain T2w volume (.nii / .nii.gz) + clinical GA -> the platform runs
  1. rigid registration to the GA-matched CRL-2025 atlas (ANTs; no scaling, brain size preserved)
  2. VLM teachers: MedSAM few-shot head (this env) + VoxTell text-prompt maps (voxtell env, subprocess)
  3. C4 student segmentation (32 structures -> 8 regions), automatic biometry, volumes
  4. GA with the language-guided VLM head (H7) + uncertainty + attention
  5. CRL normal reference -> z-scores, findings, normal / atypical suggestion with abnormality index and confidence
  6. physician-style PDF (summary, images with measurement lines, growth charts, explainability) + JSON + segmentations
Each case is kept in results_platform/cases/<case id>/ (history tab lists all cases).

Run (main environment):
  python app.py                                             # then open http://127.0.0.1:7860
Options (env): FETAL_PLATFORM (output folder), FETAL_ATLAS (atlas folder), VOXTELL_CMD (how to call python in the
voxtell env; default "conda run --no-capture-output -n voxtell python"), APP_PORT (7860).
First start trains + saves the H7 GA head once (results_platform/h7_langguided.pt) and needs the CRL normal reference
(results_clinical_reports/cache/normal_reference.csv; computed automatically if missing, ~30 min once).
Research prototype — not for clinical diagnosis.
"""
import os, sys, json, time, re, glob, shutil, pickle, subprocess, shlex, traceback
import numpy as np, pandas as pd, nibabel as nib, torch
import kd_common as kc
import seg_common as sc
import report_common as rc
import ga_regression as gr
import make_teachers as mk

SEG = kc.SEG
PLATFORM = os.environ.get("FETAL_PLATFORM", os.path.join(SEG, "results_platform"))
CASES = os.path.join(PLATFORM, "cases"); os.makedirs(CASES, exist_ok=True)
ATLAS_DIR = os.environ.get("FETAL_ATLAS", os.path.join(SEG, "Data", "T2W Atlas"))
VOXTELL_CMD = os.environ.get("VOXTELL_CMD", "conda run --no-capture-output -n voxtell python")
HERE = os.path.dirname(os.path.abspath(__file__))
H7_PATH = os.path.join(PLATFORM, "h7_langguided.pt")


class Engine:
    """Loads everything once (model, normal reference, teacher reliability, GA head)."""
    def __init__(self):
        self.ready = False

    def load(self, log=print):
        if self.ready:
            return
        log("loading C4 model ..."); self.cfg = kc.baseline_cfg("SwinUNETR3D"); self.model = rc.load_model()
        log("loading CRL normal reference ..."); self.ref = rc.Reference(self.model, self.cfg)
        self.rel = kc.teacher_reliability().numpy()
        if not os.path.exists(H7_PATH):
            log("training the language-guided GA head once (saved for later) ...")
            crl = pickle.load(open(os.path.join(gr.GA_ROOT, "features_C4.pkl"), "rb"))
            res, _ = gr.deep_head("LangGuided", crl, gr.age_anchors(), save_path=H7_PATH)
            self.gap_thr = float(np.percentile(np.abs(res["val"][2] - res["val"][1]), 95))
            json.dump(dict(gap_thr=self.gap_thr), open(H7_PATH + ".json", "w"))
        self.gap_thr = json.load(open(H7_PATH + ".json"))["gap_thr"] if os.path.exists(H7_PATH + ".json") else 2.0
        self.h7 = gr.load_lang_head(H7_PATH); self.ready = True; log("engine ready")


ENGINE = Engine()


def atlas_file(ga):
    wk = int(np.clip(round(ga), 21, 37)); return os.path.join(ATLAS_DIR, f"GA{wk}", f"t2w_GA{wk}_atlas.nii.gz")


def register(src, ga, case):
    import ants
    out = os.path.join(case, "atlas_space_T2w.nii.gz"); xf = os.path.join(case, "rigid.mat")
    mov = ants.image_read(src); mov = mov.new_image_like(np.clip(mov.numpy(), 0, None))
    fix = ants.image_read(atlas_file(ga))
    if fix.dimension == 4:
        fix = ants.slice_image(fix, axis=3, idx=0)
    reg = ants.registration(fixed=fix, moving=mov, type_of_transform="Rigid")
    shutil.copy(reg["fwdtransforms"][0], xf); ants.image_write(reg["warpedmovout"], out)
    return out, xf


def to_native(lab_full, aff, native, xf, path):
    import ants
    tmp = path.replace(".nii.gz", "_atlas.nii.gz"); nib.save(nib.Nifti1Image(lab_full.astype(np.int16), aff), tmp)
    back = ants.apply_transforms(fixed=ants.image_read(native), moving=ants.image_read(tmp), transformlist=[xf], whichtoinvert=[True], interpolator="genericLabel")
    ants.image_write(back, path)


def run_case(path, ga_clin, cid, in_atlas, log, ga_from_model=False):
    E = ENGINE; E.load(log)
    cid = re.sub(r"[^A-Za-z0-9_\-]", "_", cid.strip()) or "case"
    cid = f"{cid}_{time.strftime('%Y%m%d-%H%M%S')}"; case = os.path.join(CASES, cid); os.makedirs(case)
    ext = ".nii.gz" if path.endswith(".gz") else ".nii"; src = os.path.join(case, "input" + ext); shutil.copy(path, src)
    ga_known = ga_clin is not None and not np.isnan(ga_clin) and ga_clin > 0 and not ga_from_model
    ga_ref = float(ga_clin) if (ga_known or ga_from_model) else 30.0
    # 1 registration
    if in_atlas:
        img_atlas, xf = src, None; log("input already in CRL atlas space - registration skipped")
    else:
        log(f"registering to the GA-{int(np.clip(round(ga_ref), 21, 37))} CRL atlas ..."); img_atlas, xf = register(src, ga_ref, case)
    # 2 teachers
    tdir = os.path.join(case, "teachers"); mk.TEACHER_ROOT = tdir
    log("VLM teacher 1/2: MedSAM ..."); mk.medsam_maps([dict(scan=cid, image=img_atlas, label=img_atlas)])
    vt_out = os.path.join(tdir, "VoxTell")
    log("VLM teacher 2/2: VoxTell (voxtell env) ...")
    cmd = shlex.split(VOXTELL_CMD) + [os.path.join(HERE, "app_voxtell.py"), "--image", img_atlas, "--out", vt_out, "--id", cid]
    pr = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if pr.returncode != 0 or not os.path.exists(os.path.join(vt_out, cid + ".npy")):
        log("VoxTell failed (report continues without it): " + (pr.stderr or pr.stdout)[-400:])
    # 3 segmentation + measurements
    log("C4 segmentation and biometry ...")
    im = nib.as_closest_canonical(nib.load(img_atlas)); a = np.squeeze(np.asarray(im.dataobj, np.float32)); zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
    a = np.clip(a, 0, None); r = rc.measure_array(E.model, E.cfg, a, zooms)
    full = np.zeros(a.shape, np.int16); full[r["sl"]] = r["pred"]; crl32 = np.array(sc.LABEL_IDS, np.int16)[full]
    nib.save(nib.Nifti1Image(crl32, im.affine), os.path.join(case, "segmentation_crl32_atlas_space.nii.gz"))
    lab8 = np.zeros(a.shape, np.int16); co = rc.coarse_of(full)
    for j in range(1, 8):
        lab8[co[j] & (lab8 == 0)] = j
    nib.save(nib.Nifti1Image(lab8, im.affine), os.path.join(case, "segmentation_8regions_atlas_space.nii.gz"))
    if xf:
        to_native(crl32, im.affine, src, xf, os.path.join(case, "segmentation_crl32_native.nii.gz"))
    # 4 GA (language-guided VLM head)
    log("GA estimation (vision-language head) ...")
    crop = r["img"].copy(); m = crop > 0; crop[m] = (crop[m] - crop[m].mean()) / (crop[m].std() + 1e-8)
    pooled, toks, pos = gr.encoder_features(E.model, torch.from_numpy(crop)[None])
    vml = np.array([(r["pred"] == c).sum() for c in range(1, sc.N_CLASSES)], float) * float(np.prod(zooms)) / 1000
    item = dict(pooled=pooled, tokens=toks, pos=pos / np.array(crop.shape, np.float32), vols=np.log(np.concatenate([vml, [vml.sum()]]) + 1e-3))
    h = E.h7(item)
    if not ga_known and not ga_from_model:
        ga_ref = h["ga_pred"]
        if not in_atlas and int(np.clip(round(ga_ref), 21, 37)) != 30:
            log(f"clinical GA not given -> re-running with the GA-{int(round(ga_ref))} atlas ...")
            shutil.rmtree(case); return run_case(path, ga_ref, cid.rsplit("_", 1)[0], in_atlas, log, ga_from_model=True)
    # 5 analysis + report
    log("normal reference comparison and report ...")
    maps = {}
    for t, d in (("medsam", os.path.join(tdir, "MedSAM")), ("voxtell", vt_out)):
        p = os.path.join(d, cid + ".npy")
        if os.path.exists(p):
            maps[t] = np.load(p)[(slice(None),) + r["sl"]]
    info = rc.analyse(r, E.ref, ga_ref, maps, h, E.rel, gap_limit=max(2.0, E.gap_thr))
    ds = "Uploaded case" + ("" if ga_known else " (clinical GA not provided: estimated GA used as reference)")
    s = dict(id=cid, ga=ga_ref, dataset=ds, out=case, sequence="T2-weighted 3D volume")
    rc.write_outputs(s, r, info, E.ref, extra_json=dict(clinical_ga_provided=bool(ga_known), registered=not in_atlas))
    log("done")
    return case, cid, info


# ============================================================================= web UI
def build_ui():
    import gradio as gradio_

    def history():
        rows = []
        for j in sorted(glob.glob(os.path.join(CASES, "*", "subjects", "*", "report.json")), reverse=True):
            d = json.load(open(j))
            rows.append([d["subject"], f"{d['clinical_ga']:.1f}", f"{d['estimated_ga']:.1f} ± {d['ga_uncertainty']:.1f}", d["impression"],
                         d["confidence"], f"{d['abnormality_index']:.0f}", len(d["findings"])])
        return pd.DataFrame(rows, columns=["case", "GA (ref)", "estimated GA", "impression", "confidence", "abnormality index", "findings"])

    def process(f, ga, cid, in_atlas):
        logs = []
        def log(m):
            logs.append(f"{time.strftime('%H:%M:%S')}  {m}"); print(m, flush=True)
        if f is None:
            yield "Please upload a .nii / .nii.gz file.", "", None, None, None, None; return
        path = f if isinstance(f, str) else f.name
        if not path.endswith((".nii", ".nii.gz")):
            yield "Only .nii or .nii.gz files are accepted.", "", None, None, None, None; return
        import threading
        out = {}
        def work():
            try:
                out["res"] = run_case(path, float(ga) if ga not in (None, "") else np.nan, cid or os.path.basename(path).split(".")[0], in_atlas, log)
            except Exception as e:
                out["err"] = traceback.format_exc(); log(f"ERROR: {e}")
        th = threading.Thread(target=work); th.start()
        while th.is_alive():
            yield "\n".join(logs[-12:]), "", None, None, None, None; time.sleep(1.5)
        if "err" in out:
            yield "\n".join(logs[-12:]) + "\n\n" + out["err"][-1500:], "", None, None, None, None; return
        case, cid2, info = out["res"]; sd = os.path.join(case, "subjects", cid2)
        col = "green" if info["impression"] == "Normal-appearing" else "red"
        md = (f"## <span style='color:{col}'>{info['impression']}</span>\n"
              f"**Confidence:** {info['confidence']} &nbsp;|&nbsp; **Abnormality index:** {info['percentile']:.0f}/100 &nbsp;|&nbsp; **Quality:** {info['quality']}\n\n"
              f"**Estimated GA:** {info['ga_pred']:.1f} ± {info['ga_sd']:.1f} weeks\n\n**Findings:**\n" +
              "\n".join(f"- {x}" for x in (info["findings"] or ["No measurement outside the normal range for GA."])) +
              f"\n\n*{rc.DISCLAIMER}*")
        pages = sorted(glob.glob(os.path.join(sd, "page*.png")))
        segs = [p for p in (os.path.join(case, "segmentation_crl32_native.nii.gz"), os.path.join(case, "segmentation_crl32_atlas_space.nii.gz")) if os.path.exists(p)]
        yield ("\n".join(logs[-12:]), md, pages, os.path.join(case, "pdf", f"{cid2}_report.pdf"), os.path.join(sd, "report.json"), segs[0] if segs else None)

    with gradio_.Blocks(title="Fetal brain MRI — VLM report platform") as demo:
        gradio_.Markdown("# Fetal brain MRI — automated analysis (VLM-guided)\nUpload a reconstructed T2-weighted fetal brain volume. "
                         "The platform segments the brain, estimates gestational age, compares with the CRL-2025 normal reference and "
                         f"writes a physician-style report. *{rc.DISCLAIMER}*")
        with gradio_.Tab("New case"):
            with gradio_.Row():
                with gradio_.Column(scale=1):
                    f = gradio_.File(label="T2w volume (.nii / .nii.gz)", file_types=[".nii", ".gz"])
                    ga = gradio_.Number(label="Clinical GA (weeks) — leave empty if unknown", value=None)
                    cid = gradio_.Textbox(label="Case ID (optional, no patient names)")
                    in_atlas = gradio_.Checkbox(label="Image is already in CRL atlas space (skip registration)", value=False)
                    btn = gradio_.Button("Generate report", variant="primary")
                    status = gradio_.Textbox(label="Progress", lines=12)
                with gradio_.Column(scale=2):
                    summary = gradio_.Markdown()
                    gallery = gradio_.Gallery(label="Report pages", columns=2, height=700, object_fit="contain")
                    with gradio_.Row():
                        pdf = gradio_.File(label="PDF report"); js = gradio_.File(label="JSON"); seg = gradio_.File(label="Segmentation (NIfTI)")
            btn.click(process, [f, ga, cid, in_atlas], [status, summary, gallery, pdf, js, seg])
        with gradio_.Tab("Case history"):
            tbl = gradio_.Dataframe(value=history, interactive=False); gradio_.Button("Refresh").click(history, None, tbl)
    return demo


if __name__ == "__main__":
    if "--test" in sys.argv:                                                       # command-line test without the UI
        i = sys.argv.index("--test"); print(run_case(sys.argv[i + 1], float(sys.argv[i + 2]), "test", "--in-atlas" in sys.argv, print)[0]); sys.exit(0)
    ENGINE.load()
    build_ui().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=int(os.environ.get("APP_PORT", "7860")))
