import json
import sys
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, '/home/u2025141101/project/dataset')
from draft.generate import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE, format_transcript

MODEL_DIR = '/home/u2025141101/project/homework/models/Qwen2.5-7B-Instruct'
ASR_DIR = Path('/home/u2025141101/project/homework/data/asr_0.6b')
OUT_DIR = Path('/home/u2025141101/project/homework/data/drafts_natural')

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Loading {MODEL_DIR}...')
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map='auto',
    )
    model.eval()
    print(f'Loaded in {time.time()-t0:.1f}s')

    files = sorted(ASR_DIR.glob('S*.json'))
    for f in files:
        sid = f.stem
        out_md = OUT_DIR / f'{sid}.md'
        if out_md.exists():
            print(f'{sid}: already exists, skipping')
            continue

        transcript_text = format_transcript(f)
        user_prompt = USER_PROMPT_TEMPLATE.format(student_id=sid, transcript=transcript_text)
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': user_prompt},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors='pt').to(model.device)

        t1 = time.time()
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=2048,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        gen_ids = generated_ids[0][inputs['input_ids'].shape[1]:]
        output_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        out_md.write_text(output_text, encoding='utf-8')
        print(f'{sid}: generated {len(output_text)} chars in {time.time()-t1:.1f}s')

if __name__ == '__main__':
    main()
