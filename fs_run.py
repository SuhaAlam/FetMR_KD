"""
fs_run.py — few-shot runs for ONE model (all K and seeds), main environment.
  python fs_run.py --model FetalCLIP                 # K = 1, 3, 5, 10 x seeds 0, 1, 2  (12 runs)
  python fs_run.py --model FetalCLIP --full          # + upper bound: head trained on ALL train scans
  python fs_run.py --model FetalCLIP --quick         # pipeline check (K=1, 1 seed, 50 iterations, 2 test scans)
Models (frozen image encoder -> features per slice):
  general          : CLIPSeg (CLIP ViT-B/16 of CIDAS/clipseg-rd64-refined, 22x22 grid)
                     SAM     (SAM ViT-H image encoder, 64x64 grid)
  fetal_ultrasound : FetalCLIP (ViT-L/14, 16x16), MobileFetalCLIP (FastViT, 8x8)
  medical          : BiomedCLIP (ViT-B/16, 14x14), MedSAM (SAM ViT-B fine-tuned on medical images, 64x64)
Finished runs are skipped, so the command can simply be started again after a crash.
"""
import sys, os, json
import numpy as np, torch
from PIL import Image
from fs_common import FeatureCache, run_fewshot, save_shot_table, SHOTS, SEEDS, DEVICE

GROUPS = dict(CLIPSeg="general", SAM="general", FetalCLIP="fetal_ultrasound", MobileFetalCLIP="fetal_ultrasound",
              BiomedCLIP="medical", MedSAM="medical")
SEG = os.environ.get("FETMR_ROOT", "workspace")


def clip_encoder(dense):
    @torch.no_grad()
    def enc(rgb):
        dense.set_image(rgb)
        return dense.patches.T.reshape(-1, dense.gh, dense.gw).float().cpu()       # [D, h, w], joint space
    return enc


def get_encoder(name):
    from vlm_helpers import DenseCLIP, SamBox
    if name == "CLIPSeg":
        from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
        mid = "CIDAS/clipseg-rd64-refined"
        proc, m = CLIPSegProcessor.from_pretrained(mid), CLIPSegForImageSegmentation.from_pretrained(mid).to(DEVICE).eval()

        @torch.no_grad()
        def enc(rgb):
            px = proc.image_processor(images=Image.fromarray(rgb), return_tensors="pt")["pixel_values"].to(DEVICE)
            h = m.clip.vision_model(pixel_values=px).last_hidden_state[0, 1:]        # [N, 768]
            g = int(round(np.sqrt(h.shape[0])))
            return h.T.reshape(-1, g, g).float().cpu()
        return enc
    if name in ("SAM", "MedSAM"):
        sam = SamBox("facebook/sam-vit-huge" if name == "SAM" else "flaviagiammarino/medsam-vit-base")

        @torch.no_grad()
        def enc(rgb):
            sam.set_image(rgb)
            return sam.emb[0].float().cpu()                                          # [256, 64, 64]
        return enc
    if name == "FetalCLIP":
        import open_clip
        d = os.environ.get("FETALCLIP_DIR", f"{SEG}/FetalCLIP")
        open_clip.factory._MODEL_CONFIGS["FetalCLIP"] = json.load(open(os.path.join(d, "FetalCLIP_config.json")))
        model, _, pre = open_clip.create_model_and_transforms("FetalCLIP", pretrained=os.path.join(d, "FetalCLIP_weights.pt"))
        return clip_encoder(DenseCLIP(model, pre, open_clip.get_tokenizer("FetalCLIP"), kind="openclip_vit"))
    if name == "MobileFetalCLIP":
        from mobile_fetal_clip.models.factory import create_fetal_clip_model, get_tokenizer, load_pretrained_weights
        d = os.environ.get("MOBILEFETALCLIP_DIR", f"{SEG}/MobileFetalCLIP")
        cfg = os.path.join(d, "configs", "model", "mobileclip2_s0_fetal.json")
        model, _, pre = create_fetal_clip_model(cfg, pretrained=None, precision="fp32", device=str(DEVICE))
        load_pretrained_weights(model, os.path.join(d, "checkpoints", "mobile_fetal_clip_weights.pt"))
        return clip_encoder(DenseCLIP(model, pre, get_tokenizer(cfg), kind="openclip_fastvit"))
    if name == "BiomedCLIP":
        import open_clip
        hub = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        model, pre = open_clip.create_model_from_pretrained(hub)
        return clip_encoder(DenseCLIP(model, pre, open_clip.get_tokenizer(hub), kind="openclip_timm"))
    raise ValueError(f"unknown model {name}; choose from {list(GROUPS)}")


if __name__ == "__main__":
    a = sys.argv
    name = a[a.index("--model") + 1]
    quick = "--quick" in a
    shots = [int(k) for k in a[a.index("--shots") + 1].split(",")] if "--shots" in a else SHOTS
    seeds = [int(s) for s in a[a.index("--seeds") + 1].split(",")] if "--seeds" in a else SEEDS
    save_shot_table()
    cache = FeatureCache(name, get_encoder(name))
    if quick:
        run_fewshot(name + "_quick", GROUPS[name], cache, 1, 0, splits=("test",), max_scans=2, iters=50)
        sys.exit()
    for K in shots:
        for s in seeds:
            run_fewshot(name, GROUPS[name], cache, K, s)
    if "--full" in a:
        run_fewshot(name, GROUPS[name], cache, "all", 0)
