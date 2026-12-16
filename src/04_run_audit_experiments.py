import argparse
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
OUT_DIR = Path('/home/u2025141101/project/homework/results')

JSON_SCHEMA = """请严格按以下 JSON 格式输出，以 ```json 开头、``` 结尾，不要输出其他任何文字：
```json
{{
  "has_error": true,
  "error_section": "若has_error为true，指出出错的栏目；否则写None",
  "erroneous_claim": "若has_error为true，摘录初稿中出错的原句；否则写None",
  "corrected_fact": "若has_error为true，给出依据访谈证据修正后的事实陈述；否则写None",
  "rec_needs_revision": true,
  "revised_recommendation": "若rec_needs_revision为true，给出同步修订或撤回后的第8节建议；否则写None"
}}
```"""

PROMPT_A = """你是一名心理访谈报告事实核查员。请仅依据下方提供的【ASR自动转录文本】，核查【待审报告初稿】中是否存在与访谈事实不符的错误（包括否定词翻转、时间范围错位、求助对象错误、危机程度失真、无依据捏造）。
同时检查第8节“报告撰写者建议”中是否存在依赖错误事实的建议；若事实有误，必须同步修订或撤回依赖该错误前提的建议。

【ASR自动转录文本】
{transcript}

【待审报告初稿】
{draft}

""" + JSON_SCHEMA

PROMPT_B = """你是一名心理访谈报告事实核查员。请仔细回听下方提供的【访谈原始音频片段】，核查【待审报告初稿】中是否存在与学生/教师原声不符的事实错误（包括否定词翻转、时间范围错位、求助对象错误、危机程度失真、无依据捏造）。
同时检查第8节“报告撰写者建议”中是否存在依赖错误事实的建议；若事实有误，必须同步修订或撤回依赖该错误前提的建议。

【待审报告初稿】
{draft}

""" + JSON_SCHEMA

PROMPT_C = """你是一名心理访谈报告事实核查员。请结合【访谈原始音频片段】和【ASR自动转录文本】，核查【待审报告初稿】中是否存在与访谈事实不符的错误（包括否定词翻转、时间范围错位、求助对象错误、危机程度失真、无依据捏造）。注意：请同时参考转录文本与原始音频。
同时检查第8节“报告撰写者建议”中是否存在依赖错误事实的建议；若事实有误，必须同步修订或撤回依赖该错误前提的建议。

【ASR自动转录文本】
{transcript}

【待审报告初稿】
{draft}

""" + JSON_SCHEMA

PROMPT_AAVCR_STAGE1 = """请仔细听取这段校园心理访谈的【原始音频片段】，准确转写并逐条列出音频中师生对话的全部关键事实。
请特别注意听清以下高敏细节：
1. 否定词与肯否状态（如“有/没有”、“找过/没找”、“失眠/没有失眠”、“想过/没想过”）；
2. 时间范围与频率（如“以前/上次” vs “近一个月/最近”、“偶尔” vs “经常/从未”）；
3. 具体的求助对象与应对方式（如“家人/姐姐/同学/班主任/心理老师/听歌/喝酒”等）；
4. 危机或自杀相关表述。
请直接用中文分条客观陈述你在音频中听到的原话事实，不要猜测音频未提及的内容。"""

PROMPT_AAVCR_STAGE2 = """你是一名心理访谈报告事实核查与建议联动审计员。
下方是从【访谈原始音频】中独立听取并提取的【音频核实事实清单】（完全独立于可能出错的ASR转录）：
{audio_facts}

请你逐项对照【待审报告初稿】，重点核查：
1. 初稿中与上述【音频核实事实清单】直接相关的陈述是否存在事实冲突（包括否定词翻转、时间范围错位、求助对象错误、危机程度失真、无依据捏造）？注意：对于音频片段未涉及的其他栏目，不要误判为错误。
2. 如果发现事实错误，请检查第8节“报告撰写者建议”中是否有依赖该错误事实（依据前提）的建议，并同步修订或撤回该建议。

【待审报告初稿】
{draft}

""" + JSON_SCHEMA

def extract_json(text):
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return {'raw': text}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {'raw': text}

def run_omni(processor, model, prompt_text, audio_arr=None, max_tokens=450):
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
    out_text = processor.batch_decode(text_ids[:, in_len:], skip_special_tokens=True)[0].strip()
    return out_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--modes', nargs='+', default=['A_text', 'B_audio', 'C_joint', 'AA_VCR'])
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in BENCH_PATH.read_text(encoding='utf-8').splitlines() if line.strip()]
    if args.limit > 0:
        items = items[:args.limit]
    print(f'Loaded {len(items)} benchmark items. Modes: {args.modes}')

    print(f'Loading {MODEL_DIR}...')
    t0 = time.time()
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map='auto'
    )
    model.eval()
    print(f'Model loaded in {time.time()-t0:.1f}s')

    wav_cache = {}
    for sid in sorted(set(it['sid'] for it in items)):
        y, _ = librosa.load(str(AUDIO_DIR / f'{sid}.wav'), sr=16000, mono=True)
        wav_cache[sid] = y

    # Cache AA_VCR stage1 per (sid, audio_window) to avoid redundant audio inference for T_clean/T_corrupt
    stage1_cache = {}

    for mode in args.modes:
        out_path = OUT_DIR / f'preds_{mode}.jsonl'
        done_ids = set()
        if out_path.exists():
            for line in out_path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    done_ids.add(json.loads(line)['id'])
        print(f'=== Running mode {mode} (already done: {len(done_ids)}) ===')
        t_mode = time.time()
        with out_path.open('a', encoding='utf-8') as fw:
            for idx, it in enumerate(items, start=1):
                if it['id'] in done_ids:
                    continue
                s_t, e_t = it['audio_window']
                y = wav_cache[it['sid']]
                audio_slice = y[int(s_t * 16000):int(e_t * 16000)]

                if mode == 'A_text':
                    raw = run_omni(processor, model, PROMPT_A.format(transcript=it['transcript_snippet'], draft=it['draft_text']), audio_arr=None)
                    pred = extract_json(raw)
                elif mode == 'B_audio':
                    raw = run_omni(processor, model, PROMPT_B.format(draft=it['draft_text']), audio_arr=audio_slice)
                    pred = extract_json(raw)
                elif mode == 'C_joint':
                    raw = run_omni(processor, model, PROMPT_C.format(transcript=it['transcript_snippet'], draft=it['draft_text']), audio_arr=audio_slice)
                    pred = extract_json(raw)
                elif mode == 'AA_VCR':
                    key = (it['sid'], tuple(it['audio_window']))
                    if key not in stage1_cache:
                        stage1_cache[key] = run_omni(processor, model, PROMPT_AAVCR_STAGE1, audio_arr=audio_slice, max_tokens=400)
                    audio_facts = stage1_cache[key]
                    raw2 = run_omni(
                        processor, model,
                        PROMPT_AAVCR_STAGE2.format(audio_facts=audio_facts, draft=it['draft_text']),
                        audio_arr=None,
                        max_tokens=450,
                    )
                    pred = extract_json(raw2)
                    pred['audio_facts'] = audio_facts

                rec = {
                    'id': it['id'],
                    'sid': it['sid'],
                    'tier_en': it['tier_en'],
                    'error_type': it['error_type'],
                    'transcript_state': it['transcript_state'],
                    'gold_has_error': it['has_error'],
                    'pred': pred,
                }
                fw.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fw.flush()
                if idx % 20 == 0:
                    print(f'  [{mode}] {idx}/{len(items)} elapsed={time.time()-t_mode:.1f}s')
        print(f'Finished mode {mode} in {time.time()-t_mode:.1f}s')

if __name__ == '__main__':
    main()
