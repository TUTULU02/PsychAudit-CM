# Results Analysis & Narrative Synthesis (ARIS Stage 3 & 4)

## 1. Natural ASR Divergence & Risk-Tier Under-Classification (20 Interviews)
- Across 20 real campus psychological interviews (`S01`–`S20`, 161.6 min, 2,581 turns), `Qwen3-ASR-0.6B` vs `Qwen3-ASR-1.7B` exhibits **4.25%** average character divergence, peaking at **4.75%** on `Critical_Alert` interviews.
- This 4.25% character divergence produces **47 high-impact clinical keyword divergences**: **28** `Negation`, **9** `Temporal`, **8** `SupportTarget`, and **2** `CrisisRisk`.
- Natural drafts generated from `Qwen3-ASR-0.6B` achieve only **35.0%** (`7/20`) exact risk-tier accuracy, under-classifying 4/5 `Critical_Alert` and 5/5 `Key_Alert` interviews.

## 2. PsychAudit-CM Controlled Cross-Modal Evaluation (130 Items, 12 Students)
1. **Audio Grounding Gain (`B_audio` vs `A_text` on `T_corrupt`)**: When ASR and Draft share the same error (`T_corrupt`), `A_text` drops **15.26%** in FCR (`71.19% -> 55.93%`). `B_audio` maintains **64.41%** FCR (`+8.48%` over `A_text`) and raises `CRRR` from `57.58%` to `71.05%`.
2. **ASR Anchoring Bias (`C_joint`)**: Under `T_clean`, `C_joint` achieves the highest FCR (**76.27%**) and CRRR (**77.78%**). Under `T_corrupt`, however, `C_joint` suffers an **11.86% FCR drop** (`76.27% -> 64.41%`) and a **11.99% CRRR drop** (`77.78% -> 65.79%`), proving that naive multimodal fusion anchors on corrupted ASR text.
3. **Over-Editing Crisis & AA-VCR Trade-off**: Single-pass auditors (`A_text`, `B_audio`, `C_joint`) suffer catastrophic over-editing on clean controls (`FPR = 83.33%–91.67%`). `AA_VCR` (blind summary) cuts `FPR` to **50.00%** with **0.00%** ASR anchoring, while `AA_VCR_Q` (question-guided blind audio QA) achieves **96.88% Precision**, cuts `FPR` to **16.67%** (`-75.0 pp` vs A/C), achieves **66.67% CRRR**, and maintains **0.00% ASR Anchoring Bias**, while revealing a precision–recall trade-off (`R = 52.54%`) due to audio QA information bottlenecks.
4. **Coupled Recommendation Revision**: Even when facts are fixed, single-pass auditors leave **27.71%–38.67%** of dependent Section 8 recommendations unrevised (`SPRR`), highlighting the necessity of explicit premise-link auditing.
