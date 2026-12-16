import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

FIG_DIR = Path('/home/u2025141101/project/homework/paper/figures')
SUMMARY_PATH = Path('/home/u2025141101/project/homework/results/evaluation_summary.json')

def draw_arch():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis('off')

    def box(x, y, w, h, text, fc='#F4F6F9', ec='#3B5998', lw=1.2, fs=8.5, bold=False):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.08',
                                   facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(r)
        weight = 'bold' if bold else 'normal'
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs, fontweight=weight, color='#1A1A1A')

    def arrow(x1, y1, x2, y2, color='#444444', ls='-'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.2, linestyle=ls))

    # Top row: Naive Contexts A, B, C
    ax.text(0.15, 3.85, '(a) Existing Single-Pass Audit Contexts (Susceptible to ASR Anchoring & Stale Recommendations)',
            fontsize=9.5, fontweight='bold', color='#222222')
    box(0.2, 2.75, 1.8, 0.8, 'Draft Report\n(Sec 0-8 + Links)', fc='#FFF8E7', ec='#D9822B')
    box(0.2, 1.85, 1.8, 0.7, 'Noisy ASR Text\n(or Raw Audio)', fc='#FDECEC', ec='#C0392B')
    box(2.7, 2.25, 2.4, 0.9, 'Single-Pass Auditor\nA: Draft+ASR\nB: Draft+Audio\nC: Draft+Audio+ASR', fc='#EFEFEF', ec='#555555')
    box(5.8, 2.25, 2.1, 0.9, 'ASR Anchoring Bias\n(Trusts Corrupted Text)\n& Stale Sec. 8 Recs', fc='#FADBD8', ec='#C0392B', bold=True)
    arrow(2.05, 3.15, 2.65, 2.8)
    arrow(2.05, 2.2, 2.65, 2.6)
    arrow(5.15, 2.7, 5.75, 2.7, color='#C0392B')

    # Divider
    ax.plot([0.1, 9.9], [1.62, 1.62], color='#CCCCCC', linestyle='--', linewidth=0.9)

    # Bottom row: AA-VCR
    ax.text(0.15, 1.35, '(b) Proposed AA-VCR: Blind Audio-First Verification & Premise-Linked Recommendation Propagation',
            fontsize=9.5, fontweight='bold', color='#1B4F72')
    box(0.2, 0.25, 1.55, 0.85, 'Raw Audio Slice\n[t_s, t_e]\n(ASR = Pointer Only)', fc='#E8F8F5', ec='#117864', bold=True)
    box(2.25, 0.25, 2.1, 0.85, 'Stage 1: Blind Audio\nFact Extraction\n(No ASR / No Draft)', fc='#D4EFDF', ec='#1E8449', bold=True)
    box(4.85, 0.25, 2.15, 0.85, 'Stage 2: Fact Audit &\nPremise-Link Traversal\n(Sec 0-6 -> Sec 8)', fc='#D6EAF8', ec='#2874A6', bold=True)
    box(7.5, 0.25, 2.25, 0.85, 'Verified Facts &\nSynchronized Sec. 8\nRecommendations', fc='#EBF5FB', ec='#1B4F72', bold=True)
    arrow(1.8, 0.67, 2.2, 0.67, color='#117864')
    arrow(4.4, 0.67, 4.8, 0.67, color='#1E8449')
    arrow(7.05, 0.67, 7.45, 0.67, color='#2874A6')

    plt.tight_layout(pad=0.3)
    out = FIG_DIR / 'fig1_pipeline.pdf'
    plt.savefig(out, bbox_inches='tight')
    plt.savefig(FIG_DIR / 'fig1_pipeline.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Saved', out)

def draw_results():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_PATH.read_text(encoding='utf-8'))
    modes = ['A_text', 'B_audio', 'C_joint', 'AA_VCR', 'AA_VCR_Q']
    labels = ['A (Draft+ASR)', 'B (Draft+Audio)', 'C (Joint)', 'AA-VCR (Sum)', 'AA-VCR-Q (Ours)']
    colors = ['#7F8C8D', '#2980B9', '#E67E22', '#8E44AD', '#1E8449']

    # Fig 2: T_clean vs T_corrupt Recall & FCR + Overall F1 & CRRR
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=300)

    # Panel A: ASR Anchoring (T_clean vs T_corrupt Recall)
    x = range(len(modes))
    w = 0.35
    r_clean = [summary[m]['STATE:T_clean']['recall'] * 100 for m in modes]
    r_corrupt = [summary[m]['STATE:T_corrupt']['recall'] * 100 for m in modes]
    b1 = axes[0].bar([i - w/2 for i in x], r_clean, width=w, label=r'$T_{\mathrm{clean}}$ (Draft-Only Error)', color='#3498DB', edgecolor='#222222', linewidth=0.6)
    b2 = axes[0].bar([i + w/2 for i in x], r_corrupt, width=w, label=r'$T_{\mathrm{corrupt}}$ (Cross-Modal Conflict)', color='#E74C3C', edgecolor='#222222', linewidth=0.6)
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels, fontsize=8.5, rotation=10)
    axes[0].set_ylabel('Error Detection Recall (%)', fontsize=9.5)
    axes[0].set_ylim(0, 112)
    axes[0].set_title('(a) Cross-Modal Conflict & ASR Anchoring', fontsize=10, fontweight='bold')
    axes[0].legend(fontsize=8, loc='upper left', frameon=True)
    axes[0].grid(axis='y', linestyle='--', alpha=0.35)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2, h + 1.5, f'{h:.1f}', ha='center', va='bottom', fontsize=7.5)

    # Panel B: Overall F1, FCR, CRRR
    f1s = [summary[m]['ALL']['f1'] * 100 for m in modes]
    fcrs = [summary[m]['ALL']['fcr'] * 100 for m in modes]
    crrrs = [summary[m]['ALL']['crrr'] * 100 for m in modes]
    w2 = 0.25
    b_f1 = axes[1].bar([i - w2 for i in x], f1s, width=w2, label='Detection F1', color='#5D6D7E', edgecolor='#222222', linewidth=0.6)
    b_fcr = axes[1].bar(list(x), fcrs, width=w2, label='Fact Correction (FCR)', color='#2E86C1', edgecolor='#222222', linewidth=0.6)
    b_crrr = axes[1].bar([i + w2 for i in x], crrrs, width=w2, label='Coupled Rec. Sync (CRRR)', color='#27AE60', edgecolor='#222222', linewidth=0.6)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels, fontsize=8.5, rotation=10)
    axes[1].set_ylabel('Score (%)', fontsize=9.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_title('(b) Fact Correction & Recommendation Sync', fontsize=10, fontweight='bold')
    axes[1].legend(fontsize=8, loc='upper left', frameon=True)
    axes[1].grid(axis='y', linestyle='--', alpha=0.35)
    for bar in list(b_f1) + list(b_fcr) + list(b_crrr):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 1.5, f'{h:.1f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig2_main_results.pdf', bbox_inches='tight')
    plt.savefig(FIG_DIR / 'fig2_main_results.png', dpi=200, bbox_inches='tight')
    plt.close()

    # Fig 3: Per Error Type FCR
    err_types = ['Negation', 'Temporal', 'SupportTarget', 'CrisisRisk', 'OmissionFab']
    fig, ax = plt.subplots(figsize=(8.8, 3.6), dpi=300)
    w3 = 0.19
    xe = range(len(err_types))
    for mi, (m, lbl, col) in enumerate(zip(modes, labels, colors)):
        vals = [summary[m].get(f'TYPE:{et}', {}).get('fcr', 0.0) * 100 for et in err_types]
        bars = ax.bar([i + (mi - 1.5) * w3 for i in xe], vals, width=w3, label=lbl, color=col, edgecolor='#222222', linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f'{h:.0f}', ha='center', va='bottom', fontsize=6.8)
    ax.set_xticks(list(xe))
    ax.set_xticklabels(err_types, fontsize=9)
    ax.set_ylabel('Fact Correction Rate (%)', fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_title('Fact Correction Rate by Clinical Error Category', fontsize=10.5, fontweight='bold')
    ax.legend(fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.02), frameon=True)
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig3_error_types.pdf', bbox_inches='tight')
    plt.savefig(FIG_DIR / 'fig3_error_types.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Saved fig2_main_results.pdf and fig3_error_types.pdf')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch-only', action='store_true')
    args = parser.parse_args()
    if args.arch_only:
        draw_arch()
    else:
        draw_arch()
        draw_results()
