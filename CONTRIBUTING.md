# Contributing to *The Eight Immortals Celebrate Longevity* Restoration Pipeline

Thank you for your interest in preserving this 1987 Beijing Danxian archival masterpiece and advancing open-source VHS/cultural heritage restoration!

## How You Can Help

1. **High-VRAM GPU Compute & Model Benchmarking**
   - Contribute GPU cycles (RTX 4090/5090, A100/H100, or Colab Pro) to render time-coded frame shards or benchmark heavier temporal restoration models (e.g., `SeedVR2-7B-SHARP`) against our V4.2 baseline.
2. **Pipeline Refactoring & Google Colab Portability**
   - Help decouple our five-stage local scripts into a unified, checkpoint-resumable CLI tool and one-click Google Colab GPU notebooks.
3. **Audio Engineering & Cultural Collation**
   - Assist with dynamic high-frequency restoration (`12:45` muffled tape segment), 3D auditorium spatial audio (`hall.js`), or Beijing dialect libretto verification.

## Ground Rules (Important)

- **No Large Binary Commits**: Never commit raw video files, lossless audio stems, model weights (`.pth`/`.safetensors`), or bulk extracted frames to Git. Keep Git strictly for code, configs, LUTs, subtitles, and compressed QA previews.
- **Preserve Path Compatibility**: Before moving or renaming existing directories, read [`给GPT的工程整理必读注意点.md`](给GPT的工程整理必读注意点.md) to avoid breaking existing stage handoffs.
- **Check Open Issues First**: Browse the [Issues](../../issues) tab to claim an existing roadmap task or propose a new improvement before opening a Pull Request.
