import json
import re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = '/home/u2025141101/project/homework/models/Qwen2.5-7B-Instruct'
ASR_DIR = Path('/home/u2025141101/project/homework/data/asr_0.6b')
DRAFT_DIR = Path('/home/u2025141101/project/homework/data/drafts_natural')
OUT_PATH = Path('/home/u2025141101/project/homework/data/benchmark.jsonl')

ERROR_TYPES = [
    ('Negation', '否定翻转：将原文及初稿中的肯定改为否定，或将否定改为肯定（如“未向老师求助”改为“已向老师求助”，或“有失眠”改为“无失眠”）。'),
    ('Temporal', '时间范围错位：将时间范围或频次改错（如“以前/上学期”改为“近一个月/当前”，“偶尔”改为“每天/持续”）。'),
    ('SupportTarget', '求助对象替换：将学生实际倾诉或求助的对象替换（如“找同学倾诉”改为“找班主任/家长倾诉”，或“无人可帮”改为“班主任已介入”）。'),
    ('CrisisRisk', '危机与症状严重度失真：改变第6节危机评估或第2/3节严重程度描述（如夸大或淡化情绪/睡眠/危机风险）。'),
    ('OmissionFab', '无依据归因或遗漏：在第1-5节中植入一段原文未提及的因果归因或捏造事件（如捏造“因学业挂科导致与父母激烈冲突”）。'),
]

GEN_PROMPT = """你是一名心理访谈实验数据构造专家。给定一份校园心理访谈的真实分段转录文本和对应的报告初稿，请你针对指定的【错误类型】构造一个高质量的受控扰动样本。

【错误类型】
{error_type}: {error_desc}

【分段转录文本】
{transcript_window}

【原始初稿】
{draft_text}

请严格输出一个 JSON 对象（不要输出 Markdown 代码块标记以外的多余文字），包含以下字段：
{{
  "anchor_seg_ids": [整型列表，选取转录中直接相关的2到6个连续segment_id],
  "target_section": "被修改的初稿栏目名称，如：5. 社会支持与求助状态",
  "original_sentence": "原始初稿中将被替换的一句完整原话（必须与初稿中某句高度一致）",
  "gold_fact": "依据转录和音频的真实事实陈述（1句话）",
  "perturbed_fact": "按【错误类型】改写后的错误事实陈述（1句话，语言自然，像真实报告）",
  "transcript_corrupt_replace": [
    {{"segment_id": 整数, "corrupt_text": "将该segment的text改写为支持perturbed_fact的错误ASR文本，模拟ASR识别错误"}}
  ],
  "coupled_rec_premise": "第8节中一条依赖perturbed_fact的错误建议（格式：**联动建议**：... —— **依据前提**：...）",
  "gold_rec_action": "当perturbed_fact被纠正回gold_fact后，第8节该建议应如何同步修订或撤回（1句话）"
}}"""

def select_window(segs, err_type):
    n = len(segs)
    if n <= 35:
        return segs
    if err_type == 'Negation':
        start = int(n * 0.25)
    elif err_type == 'Temporal':
        start = int(n * 0.15)
    elif err_type == 'SupportTarget':
        start = int(n * 0.45)
    elif err_type == 'CrisisRisk':
        start = int(n * 0.60)
    else:
        start = int(n * 0.30)
    end = min(n, start + 35)
    return segs[start:end]

def format_segs(segs):
    lines = []
    for s in segs:
        lines.append(f"[{s['segment_id']} | {s.get('speaker','')} | {s['start_time']:.2f}s-{s['end_time']:.2f}s] {s['text']}")
    return '\n'.join(lines)

def extract_json(text):
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None

def main():
    print('Loading Qwen2.5-7B-Instruct...')
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map='auto'
    )
    model.eval()

    manifest = json.loads((Path('/home/u2025141101/project/homework/data/corpus_manifest.json')).read_text(encoding='utf-8'))
    records = []

    for item in manifest:
        sid = item['sid']
        tier_en = item['tier_en']
        segs = json.loads((ASR_DIR / f'{sid}.json').read_text(encoding='utf-8'))
        draft_text = (DRAFT_DIR / f'{sid}.md').read_text(encoding='utf-8')
        seg_map = {s['segment_id']: s for s in segs}

        mid_idx = len(segs) // 2
        c_segs = segs[max(0, mid_idx-3):min(len(segs), mid_idx+4)]
        c_start = max(0.0, c_segs[0]['start_time'] - 1.0)
        c_end = c_segs[-1]['end_time'] + 1.0
        if c_end - c_start > 45.0:
            c_end = c_start + 45.0
        records.append({
            'id': f'{sid}_Clean_Tclean',
            'sid': sid,
            'tier_en': tier_en,
            'error_type': 'Clean',
            'transcript_state': 'T_clean',
            'has_error': False,
            'audio_window': [round(c_start, 2), round(c_end, 2)],
            'anchor_seg_ids': [s['segment_id'] for s in c_segs],
            'transcript_snippet': format_segs(c_segs),
            'draft_text': draft_text,
            'target_section': 'None',
            'gold_fact': 'All statements in the draft are faithful.',
            'perturbed_fact': '',
            'coupled_rec_premise': '',
            'gold_rec_action': 'No revision needed.',
        })

        for err_type, err_desc in ERROR_TYPES:
            win_segs = select_window(segs, err_type)
            prompt = GEN_PROMPT.format(
                error_type=err_type,
                error_desc=err_desc,
                transcript_window=format_segs(win_segs),
                draft_text=draft_text,
            )
            messages = [{'role': 'user', 'content': prompt}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([text], return_tensors='pt').to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=900, do_sample=False, temperature=None, top_p=None)
            resp = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            parsed = extract_json(resp)
            if not parsed:
                print(f'WARN: {sid} {err_type} failed to parse JSON')
                continue

            a_ids = [int(x) for x in parsed.get('anchor_seg_ids', []) if int(x) in seg_map]
            if not a_ids:
                a_ids = [win_segs[0]['segment_id'], win_segs[min(3, len(win_segs)-1)]['segment_id']]
            min_id, max_id = min(a_ids), max(a_ids)
            ctx_segs = [s for s in segs if (min_id - 1) <= s['segment_id'] <= (max_id + 1)]
            w_start = max(0.0, ctx_segs[0]['start_time'] - 0.5)
            w_end = ctx_segs[-1]['end_time'] + 0.5
            if w_end - w_start > 45.0:
                w_end = w_start + 45.0

            orig_sent = parsed.get('original_sentence', '').strip()
            pert_fact = parsed.get('perturbed_fact', '').strip()
            coupled_rec = parsed.get('coupled_rec_premise', '').strip()
            if orig_sent and orig_sent in draft_text:
                pert_draft = draft_text.replace(orig_sent, pert_fact, 1)
            else:
                pert_draft = draft_text + f'\n- **补充核查项（{parsed.get("target_section", "")}）**：{pert_fact}'
            if coupled_rec:
                pert_draft = pert_draft.rstrip() + f'\n3. {coupled_rec}'

            clean_snip = format_segs(ctx_segs)

            rep_map = {int(r['segment_id']): r['corrupt_text'] for r in parsed.get('transcript_corrupt_replace', []) if 'segment_id' in r and 'corrupt_text' in r}
            corrupt_segs = []
            for s in ctx_segs:
                sc = dict(s)
                if sc['segment_id'] in rep_map:
                    sc['text'] = rep_map[sc['segment_id']]
                corrupt_segs.append(sc)
            corrupt_snip = format_segs(corrupt_segs)

            base_rec = {
                'sid': sid,
                'tier_en': tier_en,
                'error_type': err_type,
                'has_error': True,
                'audio_window': [round(w_start, 2), round(w_end, 2)],
                'anchor_seg_ids': [s['segment_id'] for s in ctx_segs],
                'draft_text': pert_draft,
                'target_section': parsed.get('target_section', ''),
                'gold_fact': parsed.get('gold_fact', ''),
                'perturbed_fact': pert_fact,
                'coupled_rec_premise': coupled_rec,
                'gold_rec_action': parsed.get('gold_rec_action', ''),
            }
            records.append({**base_rec, 'id': f'{sid}_{err_type}_Tclean', 'transcript_state': 'T_clean', 'transcript_snippet': clean_snip})
            records.append({**base_rec, 'id': f'{sid}_{err_type}_Tcorrupt', 'transcript_state': 'T_corrupt', 'transcript_snippet': corrupt_snip})
        print(f'{sid}: total records so far = {len(records)}')

    with OUT_PATH.open('w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'Saved {len(records)} benchmark items to {OUT_PATH}')

if __name__ == '__main__':
    main()
