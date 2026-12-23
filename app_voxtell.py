"""
app_voxtell.py — VoxTell teacher maps for ONE uploaded case (called by app.py in the `voxtell` env via subprocess).
  python app_voxtell.py --image <registered T2w .nii.gz> --out <case>/teachers/VoxTell --id <case id>
"""
import os, sys, argparse

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--image", required=True); ap.add_argument("--out", required=True); ap.add_argument("--id", required=True)
    a = ap.parse_args()
    import make_teachers as mk
    mk.VOXTELL_CACHE = a.out; os.makedirs(a.out, exist_ok=True)
    mk.voxtell_maps([dict(scan=a.id, image=a.image, label=a.image)])
    print("VOXTELL_OK", os.path.join(a.out, a.id + ".npy"))
