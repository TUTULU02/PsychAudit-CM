import json
import subprocess
import wave
from pathlib import Path

DATASET_VIDEO_DIR = Path('/home/u2025141101/project/dataset/test/video')
DATASET_ASR_06B_DIR = Path('/home/u2025141101/project/dataset/test/text/Qwen3-ASR-0.6B/origin')
OUT_DIR = Path('/home/u2025141101/project/homework/data')
AUDIO_DIR = OUT_DIR / 'audio'
ASR_06B_DIR = OUT_DIR / 'asr_0.6b'

TIER_MAP = {
    '心理良好': 'Healthy',
    '一般预警': 'Mild_Alert',
    '重点预警': 'Key_Alert',
    '特别预警': 'Critical_Alert',
}

def extract_wav(video_path: Path, wav_path: Path) -> float:
    if not wav_path.exists():
        cmd = [
            'ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
            '-copyts', '-start_at_zero', '-i', str(video_path), '-map', '0:a:0',
            '-af', 'aresample=async=1:first_pts=0', '-ac', '1', '-ar', '16000',
            '-c:a', 'pcm_s16le', str(wav_path),
        ]
        subprocess.run(cmd, check=True)
    with wave.open(str(wav_path), 'rb') as w:
        return w.getnframes() / w.getframerate()

def main():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    ASR_06B_DIR.mkdir(parents=True, exist_ok=True)

    videos = sorted(DATASET_VIDEO_DIR.glob('*.mp4'))
    manifest = []
    for idx, v in enumerate(videos, start=1):
        sid = f'S{idx:02d}'
        stem = v.stem
        tier_zh = stem.split('_')[-1] if '_' in stem else '未知'
        tier_en = TIER_MAP.get(tier_zh, 'Unknown')

        wav_path = AUDIO_DIR / f'{sid}.wav'
        dur = extract_wav(v, wav_path)

        asr_src = DATASET_ASR_06B_DIR / f'{stem}.json'
        segs = json.loads(asr_src.read_text(encoding='utf-8'))
        (ASR_06B_DIR / f'{sid}.json').write_text(
            json.dumps(segs, ensure_ascii=False, indent=2), encoding='utf-8'
        )

        t_turns = sum(1 for s in segs if s.get('speaker') == '教师')
        s_turns = sum(1 for s in segs if s.get('speaker') == '学生')
        total_chars = sum(len(s.get('text', '')) for s in segs)

        manifest.append({
            'sid': sid,
            'orig_stem': stem,
            'tier_zh': tier_zh,
            'tier_en': tier_en,
            'duration_sec': round(dur, 2),
            'num_segments': len(segs),
            'teacher_turns': t_turns,
            'student_turns': s_turns,
            'total_chars': total_chars,
        })
        print(f'{sid}: {tier_en} | {dur:.1f}s | segs={len(segs)} (T={t_turns}, S={s_turns}) | chars={total_chars}')

    (OUT_DIR / 'corpus_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    total_dur = sum(m['duration_sec'] for m in manifest)
    total_segs = sum(m['num_segments'] for m in manifest)
    print(f'TOTAL: {len(manifest)} interviews, {total_dur/60:.1f} min, {total_segs} segments')

if __name__ == '__main__':
    main()
