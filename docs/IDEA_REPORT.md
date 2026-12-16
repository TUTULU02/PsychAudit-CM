# Idea Discovery Report (ARIS Stage 1)

## 1. Research Problem & Clinical Motivation
Automated psychological interview documentation is increasingly used in campus mental health screening to summarize semi-structured counselor–student interviews into structured clinical assessment reports. However, automatic speech recognition (ASR) errors in spontaneous, emotionally charged, or dialect-accented speech (e.g., dropped negations, temporal scope shifts, misidentified help-seeking targets, or distorted crisis statements) frequently propagate into generated report drafts.

Existing clinical NLP fact-checking benchmarks suffer from three critical blind spots:
1. **Text-Only Verification**: Benchmarks such as MEDEC (Ben Abacha et al., Findings of ACL 2025) and OmissionBench (Fox et al., 2026) verify clinical notes against text records or text transcripts, without grounding verification in raw interview audio.
2. **Decoupled Fact and Recommendation Evaluation**: Prior work evaluates factual error detection in isolation, ignoring whether downstream clinical recommendations that explicitly depend on a corrupted factual premise are synchronously revised or retracted.
3. **Unmeasured Cross-Modal ASR Anchoring Bias**: When an audio-capable multimodal LLM (Audio-LLM) is given *both* raw audio and an erroneous ASR transcript (Context C), text-modality anchoring can cause the model to trust the corrupted transcript over the acoustic evidence.

## 2. Core Research Questions & Hypotheses
- **RQ1 (Audio Grounding Gain)**: Given a fixed psychological interview report draft, how much additional factual error detection and correction does raw interview audio (Context B: Draft + Audio) provide over text-only ASR verification (Context A: Draft + ASR)?
- **RQ2 (ASR Anchoring Bias in Cross-Modal Auditing)**: When raw audio and an erroneous ASR transcript are presented jointly (Context C: Draft + Audio + ASR), does the ASR transcript mislead the multimodal auditor into retaining transcript-consistent errors?
- **RQ3 (Coupled Fact-to-Recommendation Revision)**: When a factual error in Sections 1–6 is corrected, do auditors synchronously revise or retract dependent recommendations in Section 8, or leave dangerous stale recommendations intact?
- **RQ4 (Proposed Method — AA-VCR)**: Can an **Audio-Anchored Two-Stage Verification and Coupled Revision (AA-VCR)** framework—which uses ASR timestamps solely for segment retrieval, verifies atomic claims against raw audio *blind* to ASR text, and propagates revisions along explicit premise links—overcome ASR anchoring bias and eliminate stale-premise recommendations?

## 3. Novelty & Positioning
We verified against MEDEC (2025), OmissionBench (2026), Latif et al. (CHIL 2026), iCARE/iHOPE (Adhikary et al., 2025), MentalCLOUDS (2024), and Gülegen et al. (Frontiers in Psychiatry, 2026). No prior work jointly evaluates: (i) campus psychological interview report auditing, (ii) cross-modal conflict resolution between raw audio and ASR transcripts (Contexts A/B/C), (iii) ASR anchoring bias quantification, and (iv) coupled fact-to-recommendation revision.
