import json
import re
from difflib import SequenceMatcher
from pathlib import Path

MANIFEST_PATH = Path('/home/u2025141101/project/homework/data/corpus_manifest.json')
ASR_06B_DIR = Path('/home/u2025141101/project/dataset/test/text/Qwen3-ASR-0.6B/origin')
ASR_17B_DIR = Path('/home/u2025141101/project/dataset/test/text/Qwen3-ASR-1.7B/origin')
DRAFT_DIR = Path('/home/u2025141101/project/homework/data/drafts_natural')
OUT_PATH = Path('/home/u2025141101/project/homework/results/natural_asr_analysis.json')

KW_GROUPS = {
    'Negation': ['没', '不', '无', '未', '别', '从未'],
    'Temporal': ['上次', '这次', '近一个月', '最近', '以前', '曾经', '偶尔', '经常', '每天'],
    'SupportTarget': ['班主任', '心理老师', '老师', '家长', '父母', '妈妈', '爸爸', '同学', '朋友', '姐姐', '哥哥'],
    'CrisisRisk': ['自杀', '不想活', '轻生', '死', '伤害自己', '自残', '失眠'],
}

TIER_ZH_TO_EN = {
    '心理良好': 'Healthy',
    '一般预警': 'Mild_Alert',
    '重点预警': 'Key_Alert',
    '特别预警': 'Critical_Alert',
}

def norm_text(segs):
    txt = ''.join(s.get('text', '') for s in segs)
    return re.sub(r'[\s，。！？、；：“”‘’（）().,!?]', '', txt)

def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
    per_student = []
    kw_diffs = {k: 0 for k in KW_GROUPS}
    tier_confusion = []

    for m in manifest:
        sid = m['sid']
        stem = m['orig_stem']
        s06 = json.loads((ASR_06B_DIR / f'{stem}.json').read_text(encoding='utf-8'))
        s17 = json.loads((ASR_17B_DIR / f'{stem}.json').read_text(encoding='utf-8'))

        t06 = norm_text(s06)
        t17 = norm_text(s17)
        sim = SequenceMatcher(None, t06, t17).ratio()
        char_diff_rate = round(1.0 - sim, 4)

        # Count keyword frequency divergences between 0.6B and 1.7B
        st_kw_diff = {}
        for grp, kws in KW_GROUPS.items():
            d = sum(abs(t06.count(w) - t17.count(w)) for w in kws)
            kw_diffs[grp] += d
            st_kw_diff[grp] = d

        # Check draft risk tier vs ground-truth tier
        draft_txt = (DRAFT_DIR / f'{sid}.md').read_text(encoding='utf-8')
        m_tier = re.search(r'访谈定级结果\*\*[:：]\s*([^\n]+)', draft_txt)
        pred_tier_raw = m_tier.group(1).strip() if m_tier else 'Unknown'
        pred_tier_en = 'Unknown'
        for zh, en in TIER_ZH_TO_EN.items():
            if zh in pred_tier_raw:
                pred_tier_en = en
                break

        per_student.append({
            'sid': sid,
            'tier_en': m['tier_en'],
            'pred_tier_en': pred_tier_en,
            'segs_06b': len(s06),
            'segs_17b': len(s17),
            'chars_06b': len(t06),
            'chars_17b': len(t17),
            'char_diff_rate': char_diff_rate,
            'kw_diffs': st_kw_diff,
        })
        tier_confusion.append((m['tier_en'], pred_tier_en))

    avg_diff = round(sum(x['char_diff_rate'] for x in per_student) / len(per_student), 4)
    exact_tier_acc = round(sum(1 for g, p in tier_confusion if g == p) / len(tier_confusion), 4)
    res = {
        'num_interviews': len(per_student),
        'avg_char_diff_06b_vs_17b': avg_diff,
        'total_kw_divergences': kw_diffs,
        'draft_risk_tier_exact_acc': exact_tier_acc,
        'tier_confusion': tier_confusion,
        'per_student': per_student,
    }
    OUT_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print('avg_char_diff_06b_vs_17b:', avg_diff)
    print('total_kw_divergences:', kw_diffs)
    print('draft_risk_tier_exact_acc:', exact_tier_acc)
    for t in ['Healthy', 'Mild_Alert', 'Key_Alert', 'Critical_Alert']:
        sub = [x for x in per_student if x['tier_en'] == t]
        print(f'  {t}: n={len(sub)}, avg_diff={sum(x["char_diff_rate"] for x in sub)/len(sub):.4f}, preds={[x["pred_tier_en"] for x in sub]}')

if __name__ == '__main__':
    main()
