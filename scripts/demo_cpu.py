"""Short, greedy MiniPLE text-continuation demo on CPU; no training or CUDA needed."""
from pathlib import Path
import argparse
import json
import sys
import time

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE, MiniPLEConfig
from validation_reference import sha256_file, verify_tokenizer_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--tokenizer', type=Path, default=Path('baselines/validation/tokenizer.json'))
    parser.add_argument('--prompt', default='The purpose of this experiment is to')
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    checkpoint_hash = sha256_file(args.checkpoint)
    if checkpoint_hash != args.checkpoint_sha256:
        raise ValueError('Checkpoint SHA256 mismatch; refusing to load it')
    tokenizer_hash = verify_tokenizer_reference(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    bos = tokenizer.token_to_id('<|bos|>')
    # Only use instructor/self-produced checkpoints: full optimizer states use pickle.
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state['model_config'])
    cfg.attn_backend, cfg.loss_backend = 'sdpa', 'chunked'
    cfg.gradient_checkpointing = False
    if cfg.vocab_size != tokenizer.get_vocab_size():
        raise ValueError('Checkpoint and frozen tokenizer vocabularies differ')
    inputs = [bos] + tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if len(inputs) + args.max_new_tokens > cfg.max_seq_len:
        parser.error('Prompt plus continuation exceeds checkpoint context length')
    model = MiniPLE(cfg).eval()
    model.load_state_dict(state['model'], strict=True)
    completed_steps = int(state['step']) + 1
    del state
    generated = []
    started = time.monotonic()
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            tokens = torch.tensor([inputs + generated], dtype=torch.long)
            next_token = int(model(tokens)['logits'][0, -1].argmax())
            if next_token == bos:
                break
            generated.append(next_token)
    report = {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': checkpoint_hash,
              'tokenizer_sha256': tokenizer_hash, 'completed_steps': completed_steps,
              'torch_version': torch.__version__, 'device': 'cpu', 'dtype': 'fp32',
              'decoding': 'greedy, no KV cache, no compilation', 'prompt': args.prompt,
              'continuation': tokenizer.decode(generated, skip_special_tokens=False),
              'generated_token_ids': generated, 'generation_seconds': time.monotonic() - started,
              'purpose': 'Functional oral-demo smoke check; not a benchmark or instruction-following score'}
    text = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
    print(text, end='')
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == '__main__':
    main()
