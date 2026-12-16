# Experiment Plan (ARIS Stage 2)

## 1. Corpus & Anonymization
- Source: 20 real campus psychological interviews (`S01`–`S20`, 161.6 minutes total, 2,581 speaker-diarized turns via `fsmn-vad` + `cam++` + `Qwen3-ASR-0.6B/1.7B`), balanced across 4 clinical risk tiers: `Healthy` (5), `Mild_Alert` (5), `Key_Alert` (5), `Critical_Alert` (5).
- Strict student-level grouping; all identifiers anonymized (`S01`–`S20`).

## 2. Benchmark Construction (`PsychAudit-CM`)
1. **Natural ASR Error Analysis**: Compare `Qwen3-ASR-0.6B` vs `Qwen3-ASR-1.7B` transcripts and frozen natural drafts (`Qwen2.5-7B-Instruct`, `draft_prompt_v1.0`, greedy decoding).
2. **Controlled Cross-Modal Conflict Suite**: From the 20 interviews, construct 5 targeted error-injected variants per interview across 5 clinically grounded categories (`Negation`, `Temporal`, `SupportTarget`, `CrisisRisk`, `OmissionFab`) plus 1 `Clean` control, evaluated under two transcript states:
   - `T_clean`: Draft-only error (ASR transcript is faithful).
   - `T_corrupt`: Cross-modal conflict (both ASR transcript and Draft share the same error, while Raw Audio contradicts them).

## 3. Baselines, Audit Contexts & Proposed Method
- **Context A (`Draft + ASR`)**: Text-only auditing with `Qwen2.5-7B-Instruct` (and `Qwen2.5-Omni-7B` text-only).
- **Context B (`Draft + Audio`)**: Audio-only auditing with `Qwen2.5-Omni-7B` on interview audio slices.
- **Context C (`Draft + Audio + ASR`)**: Naive joint multimodal auditing with `Qwen2.5-Omni-7B`.
- **Proposed `AA-VCR` (Audio-Anchored Verification & Coupled Revision)**:
  1. Claim-to-audio timestamp retrieval (using diarized turn boundaries as acoustic pointers only).
  2. Blind audio-first verification (auditing raw audio without exposing ASR text to eliminate ASR anchoring).
  3. Premise-linked recommendation propagation (updating Section 8 recommendations bound via `依据前提`).

## 4. Evaluation Metrics
- Error Detection: Precision, Recall, F1 (overall & per error category).
- Fact Correction Rate (`FCR`) & Clean Control Over-Editing Rate (`FPR`).
- **Coupled Recommendation Revision Rate (`CRRR`)** & **Stale-Premise Retention Rate (`SPRR`)**.
- **ASR Anchoring Bias (`AAB`)**: Performance drop from `T_clean` to `T_corrupt` under Context C vs `AA-VCR`.
