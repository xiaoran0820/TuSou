#!/usr/bin/env python3
"""Convert an Apple MobileCLIP2 PyTorch checkpoint into two Core ML packages that TuSou can load
in place of its MobileCLIP-S2 models (same inputs and outputs as Apple's MobileCLIP Core ML release).

  <prefix>_image.mlpackage  input  "image": RGB image, 256 x 256; pixel values are multiplied by 1/255
                                    (MobileCLIP2-S0/S2 use mean 0 / std 1 in open_clip's pretrained config,
                                    the same as Apple's MobileCLIP-S2 Core ML model, whose first op is x * 1/255)
                            output "final_emb_1": Float32 [1, 512], not normalized (the app normalizes)
  <prefix>_text.mlpackage   input  "text": Int32 [1, 77], CLIP BPE token ids (start 49406, end 49407, zero padding),
                                    as produced by the app's CLIPTokenizer
                            output "final_emb_1": Float32 [1, 512], not normalized

What it does, offline (no network access is needed or attempted):
  1. builds the model from the config bundled with open_clip (pretrained=None);
  2. loads the checkpoint with open_clip.load_checkpoint(..., weights_only=True, strict=True), which reads it
     with torch.load(weights_only=True) and renames Apple's keys to open_clip's;
  3. re-parameterizes the image tower for inference (timm.utils.reparameterize_model: MobileOne / RepMixer
     branches fused into single convolutions), as Apple's model card asks before exporting;
  4. traces both towers and converts them with coremltools to mlprogram, float16 weights and compute,
     minimum deployment target iOS 16 (the app's minimum is iOS 17); the aten::Int / aten::Bool converters are
     re-registered to work with NumPy 2.5 (see _cast_scalar below; the conversion is otherwise coremltools' own);
  5. checks Core ML against PyTorch (float32) on the images in --check-images (center-cropped and resized
     like the app) and on a few captions: cosine similarity of the output vectors.

Usage:
  python -I Tools/convert_mobileclip2.py --checkpoint <mobileclip2_s0.pt> --arch MobileCLIP2-S0 \
      --prefix mobileclip2_s0 --out <dir> [--check-images <dir with .jpg>] [--check-count 32]
      [--image-size 192 | --image-sizes 192,256] [--image-only] [--target iOS16|iOS17|iOS18]
  --image-size converts the image encoder for another square input (the network has no fixed-size position table);
  --image-sizes puts several input sizes into one package (enumerated shapes; the last one is the default);
  --target sets the minimum deployment target (default iOS16, specification version 7; iOS17 gives version 8);
  without them the output is the same as in round 2 (256 x 256).

Versions used on 2026-12-04: Python 3.13.5, torch 2.7.1, torchvision 0.22.1, open_clip_torch 4.2.2, timm 1.0.31,
coremltools 9.0, numpy 2.5.5, pillow 13.0.0.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never let open_clip / timm reach the network

import numpy as np
import torch
from PIL import Image

import coremltools as ct
import open_clip
import timm
from timm.utils import reparameterize_model
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op


# coremltools 9.0 with NumPy >= 2.5: the converters for aten::Int / aten::Bool call int(x.val) / bool(x.val) on
# constants that can be 1-element 1-D arrays, which NumPy 2.5 refuses ("only 0-dimensional arrays can be converted
# to Python scalars"; it was a DeprecationWarning before). The image towers hit this. Re-register the two converters
# (coremltools' supported override mechanism) with the same logic plus .item() on array constants.
def _cast_scalar(context, node, dtype, dtype_name):
    x = _get_inputs(context, node, expected=1)[0]
    if not (len(x.shape) == 0 or all(d == 1 for d in x.shape)):
        raise ValueError("input to cast must be either a scalar or a length 1 tensor")
    if x.can_be_folded_to_const():
        val = x.val.item() if isinstance(x.val, np.ndarray) else x.val
        res = x if isinstance(x.val, dtype) else mb.const(val=dtype(val), name=node.name)
    elif len(x.shape) > 0:
        res = mb.cast(x=mb.squeeze(x=x, name=node.name + "_item"), dtype=dtype_name, name=node.name)
    else:
        res = mb.cast(x=x, dtype=dtype_name, name=node.name)
    context.add(res, node.name)


@register_torch_op(torch_alias=["int"], override=True)
def _int(context, node):
    _cast_scalar(context, node, int, "int32")


@register_torch_op(torch_alias=["bool"], override=True)
def _bool(context, node):
    _cast_scalar(context, node, bool, "bool")


class ImageTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.visual = model.visual

    def forward(self, image):
        return self.visual(image)


class TextTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, text):
        return self.model.encode_text(text, normalize=False)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def center_crop_resize(path, size=256):
    """Square center crop, then resize to size x size (bilinear) - what the app asks Core ML to do."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.BILINEAR)


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--arch", required=True, help="open_clip model name, e.g. MobileCLIP2-S0")
    ap.add_argument("--prefix", required=True, help="file name prefix, e.g. mobileclip2_s0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-images", help="folder with .jpg images for the PyTorch vs Core ML check")
    ap.add_argument("--check-count", type=int, default=32)
    ap.add_argument("--image-size", type=int,
                    help="square input size of the image encoder (default: the model's own, 256 for MobileCLIP2)")
    ap.add_argument("--image-sizes",
                    help="several square input sizes in one image encoder package (Core ML enumerated shapes), "
                         "comma-separated, e.g. 192,256; the last one is traced and is the default size")
    ap.add_argument("--image-only", action="store_true", help="convert (and check) only the image encoder")
    ap.add_argument("--target", default="iOS16", choices=["iOS16", "iOS17", "iOS18"],
                    help="minimum deployment target of both packages (default iOS16)")
    args = ap.parse_args()
    target = getattr(ct.target, args.target)

    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    model = open_clip.create_model(args.arch, pretrained=None)
    missing = open_clip.load_checkpoint(model, args.checkpoint, strict=True, weights_only=True)
    print("checkpoint loaded:", missing)
    model.eval()
    model = reparameterize_model(model)
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.arch)
    cfg = open_clip.get_model_config(args.arch)
    image_size = cfg["vision_cfg"]["image_size"]
    sizes = [int(s) for s in args.image_sizes.split(",")] if args.image_sizes else [args.image_size or image_size]
    image_size = sizes[-1]
    n_params = {
        "image": sum(p.numel() for p in model.visual.parameters()),
        "text": sum(p.numel() for n, p in model.named_parameters() if not n.startswith("visual.")),
    }
    print("parameters after re-parameterization:", n_params)

    example_image = torch.rand(1, 3, image_size, image_size)
    example_text = tokenizer(["a photo of a dog"]).to(torch.int32)
    image_tower, text_tower = ImageTower(model).eval(), TextTower(model).eval()
    with torch.no_grad():
        traced_image = torch.jit.trace(image_tower, example_image)
        traced_text = torch.jit.trace(text_tower, example_text.long())

    if len(sizes) > 1:
        image_shape = ct.EnumeratedShapes(shapes=[(1, 3, s, s) for s in sizes], default=(1, 3, image_size, image_size))
    else:
        image_shape = (1, 3, image_size, image_size)
    image_ml = ct.convert(
        traced_image,
        inputs=[ct.ImageType(name="image", shape=image_shape, scale=1 / 255.0,
                             bias=[0.0, 0.0, 0.0], color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="final_emb_1", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=target,
    )
    text_ml = None if args.image_only else ct.convert(
        traced_text,
        inputs=[ct.TensorType(name="text", shape=(1, 77), dtype=np.int32)],
        outputs=[ct.TensorType(name="final_emb_1", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=target,
    )
    for m, kind in ((image_ml, "image"), (text_ml, "text")):
        if m is None:
            continue
        m.short_description = f"{args.arch} {kind} encoder, converted from Apple's {os.path.basename(args.checkpoint)}"
        m.license = "Apple Machine Learning Research Model License (research, non-commercial use only)"
        m.version = "converted 2026-12-04 by Tools/convert_mobileclip2.py"
    image_path = os.path.join(args.out, f"{args.prefix}_image.mlpackage")
    text_path = os.path.join(args.out, f"{args.prefix}_text.mlpackage")
    image_ml.save(image_path)
    if text_ml is not None:
        text_ml.save(text_path)
    print("saved", image_path, "" if text_ml is None else text_path)

    # PyTorch (float32) vs Core ML (float16, computeUnits ALL) on real images and captions
    report = {"arch": args.arch, "checkpoint": os.path.basename(args.checkpoint),
              "checkpoint_sha256": sha256(args.checkpoint), "parameters": n_params,
              "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "open_clip": open_clip.__version__,
                           "timm": timm.__version__, "coremltools": ct.__version__, "numpy": np.__version__}}
    if len(sizes) > 1 or args.image_size:
        report["image_sizes"] = sizes
    if args.target != "iOS16":
        report["minimum_deployment_target"] = args.target
    if args.check_images:
        files = sorted(glob.glob(os.path.join(args.check_images, "*.jpg")))[: args.check_count]
        by_size = {}
        for size in sizes:   # every enumerated size is checked against PyTorch run at that size
            sims = []
            for f in files:
                img = center_crop_resize(f, size)
                x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
                with torch.no_grad():
                    ref = image_tower(x).numpy()
                got = image_ml.predict({"image": img})["final_emb_1"]
                sims.append(cosine(ref, got))
            by_size[str(size)] = {"count": len(sims), "min": min(sims), "mean": float(np.mean(sims))}
        report["check_image_cosine"] = by_size[str(image_size)] if len(sizes) == 1 else by_size
    if text_ml is None:
        print(json.dumps(report, indent=2))
        with open(os.path.join(args.out, f"{args.prefix}_conversion.json"), "w") as f:
            json.dump(report, f, indent=2)
        return
    captions = ["a photo of a dog", "two people riding bicycles down a city street",
                "a plate of food with broccoli and rice", "a red double decker bus parked next to a building",
                "a cat sleeping on a laptop keyboard", "a man surfing a large wave in the ocean"]
    sims = []
    for c in captions:
        ids = tokenizer([c]).to(torch.int32)
        with torch.no_grad():
            ref = text_tower(ids.long()).numpy()
        got = text_ml.predict({"text": ids.numpy().astype(np.int32)})["final_emb_1"]
        sims.append(cosine(ref, got))
    report["check_text_cosine"] = {"count": len(sims), "min": min(sims), "mean": float(np.mean(sims))}
    report["token_ids_example"] = tokenizer(["a photo of a dog"])[0][:8].tolist()
    print(json.dumps(report, indent=2))
    with open(os.path.join(args.out, f"{args.prefix}_conversion.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
