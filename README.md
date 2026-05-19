# Make Image

Synthetic image generation scripts for deepfake-image detection experiments.

This repository contains the data-generation side of the project: scripts for producing fake image domains from COCO captions using diffusion and image-generation models such as Stable Diffusion, FLUX, OpenJourney, Imagen/Veo, CogVideo, and Nano Banana/Gemini image generation.

## Purpose

The generated outputs from this project are used as fake domains for downstream deepfake detection and domain-generalization experiments, including:

- DINOv2 layer-wise CNN analysis
- LaRE + FIRE based detection
- Master-Replica experiments
- mold data and input-domain performance evaluation

## Files

```text
.
├── stable_diffusion_*.py          # Stable Diffusion family generation scripts
├── flux_*.py                      # FLUX generation scripts
├── openjourney.py                 # OpenJourney generation script
├── imagen.py                      # Imagen/Vertex AI generation script
├── veo.py                         # Veo generation script
├── cogvideo.py                    # CogVideo generation script
├── run_nano_banana.py             # Nano Banana/Gemini image generation script
├── export_captions_to_excel.py    # COCO caption export utility
├── image_align.py                 # Image alignment utility
├── random_compression.py          # Compression/noise augmentation utility
└── captions_train2017.xlsx        # Exported COCO caption table
```

## Credentials

Do not commit API keys, service-account JSON files, or Hugging Face tokens.

For Hugging Face gated models, set:

```bash
export HF_TOKEN="your_huggingface_token"
```

For Google/Vertex AI scripts, set `GOOGLE_APPLICATION_CREDENTIALS` to a local service-account JSON file. The key files are intentionally ignored by git.

## Notes

Generated images, logs, local model caches, and credentials are excluded from the repository. Keep large generated datasets in external storage and reference them from downstream experiment configs.
