# PsychAudit-CM & AA-VCR

**Listen Before You Trust: Audio-Anchored Fact Verification and Coupled Recommendation Revision for Psychological Interview Reports**

This repository contains the official implementation, anonymized experiment pipeline, evaluation scripts, and CVPR 2026 LaTeX paper source built using the **ARIS** (Auto-Research-In-Sleep) research workflow.

## Repository Structure

```text
.
├── docs/                   # ARIS research artifacts (IDEA_REPORT.md, EXPERIMENT_PLAN.md, RESULTS_ANALYSIS.md)
├── src/
│   ├── 01_prepare_corpus.py        # Audio extraction & anonymized corpus manifest (S01-S20)
│   ├── 02_generate_drafts.py       # Frozen natural draft generation (Qwen2.5-7B-Instruct, draft_prompt_v1.0)
│   ├── 03_build_benchmark.py       # PsychAudit-CM cross-modal conflict benchmark construction
│   ├── 04_run_audit_experiments.py # Contexts A, B, C & proposed AA-VCR on Qwen2.5-Omni-7B
│   ├── 05_natural_asr_analysis.py  # Natural Qwen3-ASR-0.6B vs 1.7B divergence & risk-tier analysis
│   ├── 06_evaluate_results.py      # Detection P/R/F1, FPR, FCR, CRRR, SPRR & ASR Anchoring Bias
│   └── 07_generate_figures.py      # Publication-grade PDF/PNG figures
├── results/                # Evaluation summaries & natural ASR analysis (raw interview audio/text omitted for privacy)
└── paper/                  # CVPR 2026 LaTeX source & compiled PDF
```

## Privacy & Ethics
All campus psychological interview recordings and transcripts are strictly anonymized (`S01`–`S20`). Raw interview audio, video, and personally identifiable transcripts are excluded from this public repository.

## Reproduction

```bash
python src/01_prepare_corpus.py
python src/02_generate_drafts.py
python src/03_build_benchmark.py
python src/04_run_audit_experiments.py --limit 130
python src/05_natural_asr_analysis.py
python src/06_evaluate_results.py
python src/07_generate_figures.py
```
EOF"