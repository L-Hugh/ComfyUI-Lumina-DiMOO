# ComfyUI-Lumina-DiMOO

A set of **ComfyUI custom nodes** that wrap the official **[Alpha-VLLM/Lumina-DiMOO](https://github.com/Alpha-VLLM/Lumina-DiMOO)** project into an easy-to-use, node-based workflow.

## Installation

### A) Install via ComfyUI-Manager — *not in the catalog yet*

This repo isn’t in the Manager catalog yet. Please use **Install from URL**:

1. Open ComfyUI → **Manager**.
2. Click **Install from URL** and paste:
```
https://github.com/L-Hugh/ComfyUI-Lumina-DiMOO.git
````
3. Click **Install**, then **restart ComfyUI**.

### B) Manual install

```bash
# Replace with your ComfyUI root
COMFY_ROOT=~/ComfyUI

cd "$COMFY_ROOT/custom_nodes"
git clone https://github.com/L-Hugh/ComfyUI-Lumina-DiMOO.git
cd ComfyUI-Lumina-DiMOO

# Install Python deps (install the right PyTorch first!)
pip install -r requirements.txt
````

> After installation, **restart ComfyUI**.


## Download model weights (Hugging Face Hub CLI — `hf`)

Download the full Lumina-DiMOO snapshot (including the `vqvae/` subfolder) to your **ComfyUI/models** directory:

```bash
mkdir -p "$COMFY_ROOT/models/lumina_dimoo"
hf download Alpha-VLLM/Lumina-DiMOO --local-dir "$COMFY_ROOT/models/lumina_dimoo"
```


## Example workflows

This repo ships example workflows under:

```
custom_nodes/ComfyUI-Lumina-DiMOO/example_workflows/
```

Open ComfyUI → **Workflow → Browse Templates** (restart after installing).
If your build doesn’t show template cards, use **Workflow → Load** and select the JSON files directly.
