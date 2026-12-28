# Joint Spatiotemporal Training for Compositional 4D Reconstruction

This repository contains the code and reproduction materials for the thesis *Joint Spatiotemporal Training for Compositional 4D Reconstruction*. The thesis PDF is available in the repository: [read the thesis](<docs/JST4D Thesis.pdf>). Also, the thesis presentation slides can be found in: [the thesis presentation](<docs/JST4D Presentation.pdf>). The implementation, data preparation, training variants, and evaluation workflow are described in the [thesis reproduction guide](docs/thesis_reproduction.md).

The thesis extends [COM4D](https://github.com/insait-institute/COM4D), a method for compositional 4D reconstruction from monocular video, with joint spatiotemporal training on simulated rigid-body interactions and HUMOTO. The extensions include Full-Grid Spatiotemporal Training (FGST), Inference-Aligned Blockwise Training (IABT), Diffusion Forcing (DF), and a REPA-inspired auxiliary objective.

The underlying COM4D method is described in [“Inferring Compositional 4D Scenes without Ever Seeing One”](https://arxiv.org/abs/2512.05272) by Ahmet Berke Gokmen, Ajad Chhatkuli, Luc Van Gool, and Danda Pani Paudel. See the [paper](https://arxiv.org/abs/2512.05272) and [COM4D project website](https://com4d.insait.ai) for the original work.

## Repository workflows

| Task | Entry point | Notes |
| --- | --- | --- |
| Original COM4D training | `sh/train.sh` | Uses the original configuration schedule under `configs/sdemb/`. See the script and configs for available options. |
| Thesis training variants | `sh/train_thesis_variant.sh` | Runs `ST1`, `ST+DF`, `ST+DF+RA`, or `IA`; requires a starting transformer EMA checkpoint and prepared datasets. |
| Synthetic physics preprocessing | `sh/preprocess_synthetic_physics.sh` | Builds the thesis rigid-body interaction data. See `datasets/synthetic/physics/README.md` for inputs and outputs. |
| Video preparation | `sh/process_video.sh` | Prepares frames and masks for inference. Configure the SAM2 paths near the top of the script for your machine. |
| COM4D inference | `sh/infer.sh` | Reads an inference entry from `infer.json`; configure model, input, and output paths for your machine. |
| Thesis evaluation | `sh/evaluate_thesis.sh` | Runs the selected physics, extended-sequence, and 3D-FRONT evaluation stages. See the reproduction guide for arguments and data requirements. |
| SAM3D first-frame initialization | `sh/infer_sam3d_first_frame.sh` | Supplementary initialization experiment; details are in the reproduction guide. |

## Setup and data

The environment setup script is `sh/env.sh`. It targets the project’s CUDA/PyTorch stack and may require adjustment for your system. Datasets, pretrained weights, generated predictions, and machine-specific manifests are not included in this repository. Prepare the required data and checkpoint paths before training or evaluation; the scripts do not download all of these inputs automatically.

For dataset preparation, start with [datasets/README_preprocess.md](datasets/README_preprocess.md). For synthetic physics inputs and generated files, see [datasets/synthetic/physics/README.md](datasets/synthetic/physics/README.md). Training and evaluation details specific to the thesis are in the [thesis reproduction guide](docs/thesis_reproduction.md).

## Inference quick start

After preparing an inference entry in `infer.json`, activate the configured environment and run:

```bash
bash sh/infer.sh <config_key> [image_size]
```

For example, `bash sh/infer.sh teaser2048` requires the corresponding `teaser2048` entry in `infer.json` and local teaser inputs. Teaser frames, masks, and model weights are not tracked in this repository.

To prepare a video, the launcher syntax is:

```bash
bash sh/process_video.sh <video_path> <start_frame> <end_frame> <dynamic_object_prompt> [static_object_prompt]
```

This step requires the external segmentation dependencies and valid SAM2 checkpoint/configuration paths. The script currently uses paths configured in the script itself.

## Citation

If you use the thesis extensions, cite the thesis and this repository. If you use the underlying COM4D method, please also cite its paper:

```bibtex
@article{gokmen2025inferring,
  title   = {Inferring Compositional 4D Scenes without Ever Seeing One},
  author  = {Gokmen, Ahmet Berke and Chhatkuli, Ajad and Van Gool, Luc and Paudel, Danda Pani},
  journal = {arXiv preprint arXiv:2512.05272},
  year    = {2025}
}
```

The thesis PDF and reproduction guide are linked at the top of this README. Add a formal thesis citation here when the final institutional record or DOI is available.

## Acknowledgements

This repository builds on [COM4D](https://github.com/insait-institute/COM4D) and its dependencies, including [TripoSG](https://github.com/VAST-AI-Research/TripoSG), [SAM 2](https://github.com/facebookresearch/sam2), and [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects), as well as the datasets and tools described in the paper and reproduction documentation. Please follow each project’s license and data-use terms.
