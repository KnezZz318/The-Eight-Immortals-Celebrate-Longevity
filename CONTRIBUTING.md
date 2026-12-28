# Contributing to *The Eight Immortals Celebrate Longevity* Restoration Pipeline

Thank you for your interest in preserving this 1987 Beijing Danxian archival masterpiece and advancing open-source VHS/cultural heritage restoration!

## How You Can Help

Start with the [current V8.9 workflow](colab/README.md), [handoff checklist](docs/HANDOFF.md) and [agent guide](AGENTS.md). Historical experiments are useful baselines. Confirm the active profile and inspect the current files before starting GPU work.

For a visual report, include the source timestamp, zero-based frame or chunk number, profile, commit and GPU if known. Describe the issue at normal speed and when stepping through adjacent frames. For audio, include the track version and compare at matched loudness. Share only cleared excerpts. Keep private links and identification logs out of public reports.

1. **High-VRAM GPU Compute & Model Benchmarking**
   - Compare difficult shots with the standard V8.9 render. Use separate output directories and report the active window, tile layout, time per frame and observed artifacts.
2. **Pipeline Refactoring & Google Colab Portability**
   - Test the CPU handoff, clean-runtime recovery and missing chunk detection. Include reproduction steps and regression tests.
3. **Audio Engineering & Cultural Collation**
   - Assist with dynamic high-frequency restoration (`12:45` muffled tape segment), 3D auditorium spatial audio (`hall.js`), or Beijing dialect libretto verification.

## Ground Rules (Important)

- **No Large Binary Commits**: Never commit raw video files, lossless audio stems, model weights (`.pth`/`.safetensors`), or bulk extracted frames to Git. Keep Git strictly for code, configs, LUTs, subtitles, and compressed QA previews.
- **Preserve Path Compatibility**: Before moving or renaming existing directories, read [`给GPT的工程整理必读注意点.md`](给GPT的工程整理必读注意点.md) to avoid breaking existing stage handoffs.
- **Check Open Issues First**: Browse the [Issues](../../issues) tab to claim an existing roadmap task or propose a new improvement before opening a Pull Request.
