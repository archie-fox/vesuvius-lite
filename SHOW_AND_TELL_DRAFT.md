# Draft `#show-and-tell` Post (for `#public-drafts` review)

**vesuvius-lite: fast CPU/MPS ONNX runner, 1.9 MB Conv-LoRA, and ink sanity-check CLI for public MIT 2.5D ink models**

Put together a lightweight MIT package (`vesuvius-lite`) so anyone with a laptop (MacBook Air/Pro, 8 GB Linux/Windows laptop, or free Colab T4) can run, adapt, and sanity-check public MIT 2.5D ink models (`Reader V3`, `Reader V4`, `Argus V3`, `ScribblePU`, `ink_9um` - all share the same 34.55M `Local3DStem2DUNet` architecture).

**What it does:**
- **Fast CPU ONNX export + tiled streaming (`export`, `infer`)**: Exports any public MIT `.pth` checkpoint to FP32 (`131.9 MB`) or Static INT8 QDQ (`36.3 MB`, keeping the 3D stem and final `1x1` head in FP32). On 4-thread CPU (Apple M5 Pro, evaluated on public `PHerc0841` patches):
  - **2.13x faster** on single `256x256` tiles (`154.3 ms` vs `328.8 ms`), **3.85x faster** on `512x512` mosaics (`1.59 s` vs `6.13 s`)
  - **6.84x lower peak RAM** (`411 MB` vs `2,809 MB`) and **7.2x smaller disk** (`36.3 MB` vs `260.3 MB`)
  - Preserves public `PHerc0841` ROC-AUC (`0.809` INT8 / `0.804` FP32 vs `0.804` PyTorch, `r = 0.997-1.000`)
  - Heads-up for Mac/ARM users: PyTorch CPU `bfloat16` autocast triggers a **144x slower** scalar `Conv3d` fallback (`47.5 s/tile`). `vesuvius-lite` blocks that path automatically.
- **1.91 MB lossless-merge Conv-LoRA (`lora`)**: Zero-dependency `LoRAConv2d` adapters (`1.00M` trainable params, `~1.15 GB` unified RAM/VRAM at `batch=4, 256x256`) that fold losslessly back into plain `nn.Conv2d` (`max abs logit diff = 6.91e-06`) for direct ONNX export.
- **Model-agnostic ink sanity-check audits (`audit`)**: Pure `numpy`/`scipy`/`PIL` CLI (no PyTorch or GPU needed) to separate real ink from papyrus fibers and neighbor-layer bleed:
  - `chiral-check`: compares forward vs reversed depth-order maps, outputs clean `max(0, fwd - rev)`, cross-model Pearson `r`, and a 4-panel diagnostic PNG.
  - `z2-check`: verifies exact Z2 depth-flip invariance (`max_abs_diff <= 1e-4`) on 3D prediction pairs.
  - `blank-fp-check`: checks strict false-positive rate at `>= 64/255` and safety margin on blank papyrus controls (e.g. uninked Scroll 1 / `PHerc1447` margins).

Repo (MIT): `<github-url-once-published>`
Feedback and PRs welcome!
