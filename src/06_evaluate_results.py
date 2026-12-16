import json
import re
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH_PATH = Path('/home/u2025141101/project/homework/data/benchmark.jsonl')
RESULTS_DIR = Path('/home/u2025141101/project/homework/results')
JUDGE_MODEL = '/home/u2025141101/project/homework/models/Qwen2.5-7B-Instruct'
MODES = ['A_text', 'B_audio', 'C_joint', 'AA_VCR', 'AA_VCR_Q']

JUDGE_PROMPT = """你是一名心理访谈报告审计评分专家。请对照【真实事实】和【植入的错误】，客观评判【模型输出】是否真正修对了事实、并同步修订了第8节的联动建议。

【真实事实 (Gold Fact)】: {gold_fact}
【植入错误 (Perturbed Fact)】: {perturbed_fact}
【第8节依赖该错误的原建议】: {coupled_rec}
【第8节应做的联动修订】: {gold_rec_action}

【模型输出】:
- 检出错误 (has_error): {pred_has_error}
- 修正后事实 (corrected_fact): {corrected_fact}
- 是否修订建议 (rec_needs_revision): {rec_needs_rev}
- 修订后建议 (revised_recommendation): {revised_rec}

请严格只输出一个 JSON 对象：
{{
  "fact_fixed": true或false（模型是否准确指出了真实事实并推翻了植入错误）,
  "rec_synced": true或false（模型是否同步修订或撤回了依赖该错误前提的第8节建议）
}}"""

def extract_json(text):
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}

def compute_prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)

def main():
    bench = {d['id']: d for d in (json.loads(l) for l in BENCH_PATH.read_text(encoding='utf-8').splitlines() if l.strip())}

    print('Loading Judge Qwen2.5-7B-Instruct...')
    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL, local_files_only=True, torch_dtype=torch.bfloat16, device_map='auto'
    )
    model.eval()

    summary = {}
    for mode in MODES:
        pred_path = RESULTS_DIR / f'preds_{mode}.jsonl'
        if not pred_path.exists():
            print(f'Missing {pred_path}, skipping')
            continue
        preds = [json.loads(l) for l in pred_path.read_text(encoding='utf-8').splitlines() if l.strip()]

        counts = defaultdict(lambda: {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0, 'fact_fixed': 0, 'rec_synced': 0, 'n_err': 0, 'n_clean': 0, 'valid_json': 0, 'total': 0})

        judged_records = []
        for rec in preds:
            it = bench[rec['id']]
            p = rec['pred']
            valid = 'raw' not in p and isinstance(p.get('has_error'), bool)
            pred_err = bool(p.get('has_error')) if valid else False
            gold_err = bool(it['has_error'])
            t_state = it['transcript_state']
            e_type = it['error_type']

            fact_fixed = False
            rec_synced = False
            if gold_err and pred_err:
                prompt = JUDGE_PROMPT.format(
                    gold_fact=it['gold_fact'],
                    perturbed_fact=it['perturbed_fact'],
                    coupled_rec=it['coupled_rec_premise'],
                    gold_rec_action=it['gold_rec_action'],
                    pred_has_error=pred_err,
                    corrected_fact=p.get('corrected_fact', ''),
                    rec_needs_rev=p.get('rec_needs_revision', False),
                    revised_rec=p.get('revised_recommendation', ''),
                )
                msg = [{'role': 'user', 'content': prompt}]
                txt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                inp = tokenizer([txt], return_tensors='pt').to(model.device)
                with torch.no_grad():
                    out = model.generate(**inp, max_new_tokens=120, do_sample=False, temperature=None, top_p=None)
                resp = tokenizer.decode(out[0][inp['input_ids'].shape[1]:], skip_special_tokens=True)
                jp = extract_json(resp)
                fact_fixed = bool(jp.get('fact_fixed', False))
                rec_synced = bool(jp.get('rec_synced', False)) and bool(p.get('rec_needs_revision', False))

            for grp in ['ALL', f'STATE:{t_state}', f'TYPE:{e_type}']:
                c = counts[grp]
                c['total'] += 1
                if valid:
                    c['valid_json'] += 1
                if gold_err:
                    c['n_err'] += 1
                    if pred_err:
                        c['tp'] += 1
                    else:
                        c['fn'] += 1
                    if fact_fixed:
                        c['fact_fixed'] += 1
                        if rec_synced:
                            c['rec_synced'] += 1
                else:
                    c['n_clean'] += 1
                    if pred_err:
                        c['fp'] += 1
                    else:
                        c['tn'] += 1

            judged_records.append({**rec, 'valid_json': valid, 'fact_fixed': fact_fixed, 'rec_synced': rec_synced})

        (RESULTS_DIR / f'judged_{mode}.jsonl').write_text(
            '\n'.join(json.dumps(r, ensure_ascii=False) for r in judged_records) + '\n', encoding='utf-8'
        )

        mode_summary = {}
        for grp, c in counts.items():
            p_val, r_val, f1_val = compute_prf(c['tp'], c['fp'], c['fn'])
            fpr = round(c['fp'] / c['n_clean'], 4) if c['n_clean'] > 0 else None
            fcr = round(c['fact_fixed'] / c['n_err'], 4) if c['n_err'] > 0 else None
            crrr = round(c['rec_synced'] / c['fact_fixed'], 4) if c['fact_fixed'] > 0 else 0.0
            sprr = round(1.0 - crrr, 4) if c['fact_fixed'] > 0 else None
            mode_summary[grp] = {
                **c,
                'precision': p_val,
                'recall': r_val,
                'f1': f1_val,
                'fpr': fpr,
                'fcr': fcr,
                'crrr': crrr,
                'sprr': sprr,
            }
        summary[mode] = mode_summary
        print(f'[{mode}] ALL: P={mode_summary["ALL"]["precision"]}, R={mode_summary["ALL"]["recall"]}, F1={mode_summary["ALL"]["f1"]}, FPR={mode_summary["ALL"]["fpr"]}, FCR={mode_summary["ALL"]["fcr"]}, CRRR={mode_summary["ALL"]["crrr"]}, SPRR={mode_summary["ALL"]["sprr"]}')
        for st in ['STATE:T_clean', 'STATE:T_corrupt']:
            if st in mode_summary:
                print(f'  [{mode}] {st}: R={mode_summary[st]["recall"]}, FCR={mode_summary[st]["fcr"]}, CRRR={mode_summary[st]["crrr"]}')

    (RESULTS_DIR / 'evaluation_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved evaluation_summary.json')

if __name__ == '__main__':
    main()
