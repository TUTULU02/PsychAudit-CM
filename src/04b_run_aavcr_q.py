import json
import re
import time
from pathlib import Path
import librosa
import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

MODEL_DIR = '/home/u2025141101/project/homework/models/Qwen2.5-Omni-7B'
BENCH_PATH = Path('/home/u2025141101/project/homework/data/benchmark.jsonl')
AUDIO_DIR = Path('/home/u2025141101/project/homework/data/audio')
OUT_PATH = Path('/home/u2025141101/project/homework/results/preds_AA_VCR_Q.jsonl')

PROMPT_Q_GEN = """请阅读下方【待审报告初稿】，针对其中容易发生事实错误的5个高敏维度（否定与肯否状态、时间范围与频次、具体求助对象、危机与自杀风险、核心困扰与因果归因），提炼出3到5个【中立核查问题】（不要在问题中预设答案，例如问“学生是否提到失眠？频率如何？”而不是“学生从未失眠对吗？”）。

【待审报告初稿】
{draft}

请直接输出编号问题列表（3-5行）。"""

PROMPT_AUDIO_QA = """请仔细听取这段校园心理访谈的【原始音频片段】，逐一回答以下核查问题。
要求：完全依据你在音频中实际听到的师生原话作答，特别注意听清“没/不/无”等否定词、时间范围和求助对象；如果音频片段中未提及某问题，请明确回答“该音频片段未涉及”。

【核查问题】
{questions}"""

PROMPT_AUDIT = """你是一名心理访谈报告事实核查与建议联动审计员。
下方是基于【原始音频片段】盲听回答的【音频核实结果】（完全独立于可能出错的ASR转录）：
{audio_qa}

请你对照【待审报告初稿】，重点核查：
1. 对于【音频核实结果】中明确听到且与初稿陈述矛盾的内容（如否定翻转、时间范围错位、求助对象错误、危机程度失真、或音频明确否认而初稿捏造的内容），指出错误并给出修正后的事实；注意：如果音频未涉及某栏目，不要仅因未涉及就误判为错误。
2. 如果发现事实错误，请检查第8节“报告撰写者建议”中是否有依赖该错误事实（依据前提）的建议，并同步修订或撤回。

【待审报告初稿】
{draft}

请严格按以下 JSON 格式输出，以 ```json 开头、``` 结尾，不要输出其他任何文字：
```json
{{
  "has_error": true,
  "error_section": "若has_error为true，指出出错的栏目；否则写None",
  "erroneous_claim": "若has_error为true，摘录初稿中出错的原句；否则写None",
  "corrected_fact": "若has_error为true，给出依据音频证据修正后的事实陈述；否则写None",
  "rec_needs_revision": true,
  "revised_recommendation": "若rec_needs_revision为true，给出同步修订或撤回后的第8节建议；否则写None"
}}
```"""

def extract_json(text):
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return {'raw': text}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {'raw': text}

def run_omni(processor, model, prompt_text, audio_arr=None, max_tokens=400):
    if audio_arr is not None:
        conversation = [
            {'role': 'system', 'content': [{'type': 'text', 'text': 'You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.'}]},
            {'role': 'user', 'content': [{'type': 'audio', 'audio': audio_arr}, {'type': 'text', 'text': prompt_text}]},
        ]
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=text, audio=[audio_arr], return_tensors='pt', padding=True)
    else:
        conversation = [
            {'role': 'system', 'content': [{'type': 'text', 'text': 'You are Qwen, a helpful assistant.'}]},
            {'role': 'user', 'content': [{'type': 'text', 'text': prompt_text}]},
        ]
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=text, return_tensors='pt', padding=True)

    inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    with torch.no_grad():
        text_ids = model.generate(
            **inputs,
            return_audio=False,
            thinker_max_new_tokens=max_tokens,
            thinker_do_sample=False,
        )
    in_len = inputs['input_ids'].shape[1]
    return processor.batch_decode(text_ids[:, in_len:], skip_special_tokens=True)[0].strip()

def main():
    items = [json.loads(l) for l in BENCH_PATH.read_text(encoding='utf-8').splitlines() if l.strip()][:130]
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map='auto'
    )
    model.eval()

    wav_cache = {}
    for sid in sorted(set(it['sid'] for it in items)):
        y, _ = librosa.load(str(AUDIO_DIR / f'{sid}.wav'), sr=16000, mono=True)
        wav_cache[sid] = y

    cache = {}
    t0 = time.time()
    with OUT_PATH.open('w', encoding='utf-8') as fw:
        for idx, it in enumerate(items, start=1):
            key = (it['sid'], tuple(it['audio_window']), it['error_type'])
            if key not in cache:
                s_t, e_t = it['audio_window']
                audio_slice = wav_cache[it['sid']][int(s_t * 16000):int(e_t * 16000)]
                qs = run_omni(processor, model, PROMPT_Q_GEN.format(draft=it['draft_text']), audio_arr=None, max_tokens=250)
                qa = run_omni(processor, model, PROMPT_AUDIO_QA.format(questions=qs), audio_arr=audio_slice, max_tokens=350)
                raw = run_omni(processor, model, PROMPT_AUDIT.format(audio_qa=qa, draft=it['draft_text']), audio_arr=None, max_tokens=450)
                pred = extract_json(raw)
                pred['questions'] = qs
                pred['audio_qa'] = qa
                cache[key] = pred
            rec = {
                'id': it['id'],
                'sid': it['sid'],
                'tier_en': it['tier_en'],
                'error_type': it['error_type'],
                'transcript_state': it['transcript_state'],
                'gold_has_error': it['has_error'],
                'pred': cache[key],
            }
            fw.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fw.flush()
            if idx % 20 == 0:
                print(f'  [AA_VCR_Q] {idx}/{len(items)} elapsed={time.time()-t0:.1f}s')
    print(f'Finished AA_VCR_Q in {time.time()-t0:.1f}s')

if __name__ == '__main__':
    main()
