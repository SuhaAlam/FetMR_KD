"""
vlm_helpers.py — shared building blocks
  SamBox      : SAM / MedSAM (Hugging Face transformers) box-prompted segmentation, image embedding cached per slice
  DenseCLIP   : patch-level text similarity heat-maps from CLIP-style models (FetalCLIP, BiomedCLIP, OpenAI CLIP)
                (MaskCLIP-style: patch tokens projected to the joint image-text space, compared with text embeddings)
"""
import numpy as np, torch
from PIL import Image
from scipy import ndimage

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SamBox:
    """Box-prompted SAM. model_id: 'facebook/sam-vit-huge' (SAM) or 'flaviagiammarino/medsam-vit-base' (MedSAM)."""
    def __init__(self, model_id="facebook/sam-vit-huge"):
        from transformers import SamModel, SamProcessor
        self.model = SamModel.from_pretrained(model_id).to(DEVICE).eval()
        self.proc = SamProcessor.from_pretrained(model_id)
        self.emb, self.inp = None, None

    @torch.no_grad()
    def set_image(self, rgb):
        self.inp = self.proc(images=Image.fromarray(rgb), return_tensors="pt")
        self.emb = self.model.get_image_embeddings(self.inp["pixel_values"].to(DEVICE))
        self.S = rgb.shape[0]

    @torch.no_grad()
    def predict(self, box):
        if box is None:
            return None
        scale = float(self.inp["reshaped_input_sizes"][0][0]) / self.S        # square image -> same scale on x and y
        b = torch.tensor([[[float(v) * scale for v in box]]], device=DEVICE)
        out = self.model(image_embeddings=self.emb, input_boxes=b, multimask_output=False)
        m = self.proc.image_processor.post_process_masks(out.pred_masks.cpu(), self.inp["original_sizes"],
                                                         self.inp["reshaped_input_sizes"])[0]
        return m[0, 0].numpy().astype(bool)


class DenseCLIP:
    """
    kind = 'openclip_vit'  : open_clip VisionTransformer (FetalCLIP, OpenAI CLIP via open_clip)
    kind = 'openclip_timm' : open_clip TimmModel with a ViT trunk (BiomedCLIP)
    kind = 'openclip_fastvit': open_clip TimmModel with a FastViT-MCi conv trunk (MobileFetalCLIP)
    """
    BG_PROMPTS = ["background", "black background", "maternal tissue", "noise", "an empty image"]

    def __init__(self, model, preprocess, tokenizer, kind, template="{}", grid=None):
        self.m, self.pre, self.tok, self.kind, self.template = model.to(DEVICE).eval(), preprocess, tokenizer, kind, template
        self.text_cache, self.patches = {}, None
        if kind == "openclip_vit":
            self.m.visual.output_tokens = True

    @torch.no_grad()
    def text_emb(self, prompt):
        if prompt not in self.text_cache:
            t = self.tok([self.template.format(prompt)]).to(DEVICE)
            e = self.m.encode_text(t).float()
            self.text_cache[prompt] = e / e.norm(dim=-1, keepdim=True)
        return self.text_cache[prompt]

    @torch.no_grad()
    def set_image(self, rgb):
        x = self.pre(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
        gh = gw = None
        if self.kind == "openclip_vit":
            pooled, tokens = self.m.visual(x)                     # tokens: [1, N, width] (after ln_post)
            p = tokens @ self.m.visual.proj if self.m.visual.proj is not None else tokens
        elif self.kind == "openclip_timm":                        # TimmModel: ViT trunk + head (projection)
            feats = self.m.visual.trunk.forward_features(x)       # [1, 1+N, width]
            p = self.m.visual.head(feats[:, 1:])
        else:                                                     # FastViT-MCi: per-location head (GAP is linear)
            tr = self.m.visual.trunk
            f = tr.conv_exp(tr.forward_tokens(tr.forward_embeddings(x)))   # [1, C, h, w]
            gh, gw = f.shape[-2:]
            p = tr.head(f.flatten(2).transpose(1, 2))
            p = self.m.visual.head(p)
        p = p.float()[0]
        self.patches = p / p.norm(dim=-1, keepdim=True)           # [N, D]
        if gh is None:
            gh = gw = int(round(np.sqrt(self.patches.shape[0])))
        self.gh, self.gw = int(gh), int(gw)
        self.S = rgb.shape[0]

    @torch.no_grad()
    def heatmap(self, prompt):
        """Per-pixel probability that the pixel shows `prompt` rather than background (softmax over prompts)."""
        T = torch.cat([self.text_emb(prompt)] + [self.text_emb(b) for b in self.BG_PROMPTS])   # [1+B, D]
        logits = 100.0 * self.patches @ T.T                                                   # [N, 1+B]
        prob = logits.softmax(-1)[:, 0].reshape(self.gh, self.gw).cpu().numpy()
        return ndimage.zoom(prob, (self.S / self.gh, self.S / self.gw), order=1)[:self.S, :self.S]

    def mask(self, prompt, thr=0.5):
        h = self.heatmap(prompt)
        return h > thr, h


def box_from_heatmap(mask):
    """Bounding box of the largest connected region of a heat-map mask (xyxy) or None."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    ys, xs = np.nonzero(lab == 1 + int(np.argmax(sizes)))
    return [xs.min(), ys.min(), xs.max(), ys.max()]
