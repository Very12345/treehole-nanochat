# -*- coding: utf-8 -*-
"""Convert the custom NanoChat checkpoint to a standard HF LlamaForCausalLM directory."""
import os, sys, json, shutil, torch, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.dirname(HERE)
ROOT = os.path.dirname(WEB)
sys.path.insert(0, os.path.join(ROOT, "release_v2", "src"))
from model import load_checkpoint
from generate import load_tokenizer
from transformers import LlamaConfig, LlamaForCausalLM

DEFAULT_CKPT = os.path.join(ROOT, "arith_v1", "checkpoints", "arith_single_full.pt")
DEFAULT_OUT = os.path.join(WEB, "hf_model")
SYS = "你是洞洞。"

def permute_qk(w, n_heads, head_dim):
    # Map interleaved-RoPE dims (0,1,2,3,...) to HF Llama half-split RoPE dims (even dims, then odd dims)
    idx = torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])
    return w.view(n_heads, head_dim, -1)[:, idx, :].reshape(n_heads * head_dim, -1).contiguous()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    CKPT = os.path.abspath(args.ckpt); OUT = os.path.abspath(args.out)
    m, ck = load_checkpoint(CKPT, map_location="cpu"); m.eval(); cfg = m.cfg
    print("[convert] source ckpt:", CKPT, "step", ck.get("step"))
    conf = LlamaConfig(
        vocab_size=cfg.vocab_size, hidden_size=cfg.d_model, intermediate_size=cfg.d_ff,
        num_hidden_layers=cfg.n_layers, num_attention_heads=cfg.n_heads, num_key_value_heads=cfg.n_kv_heads,
        max_position_embeddings=cfg.max_seq_len, rms_norm_eps=cfg.norm_eps, rope_theta=cfg.rope_theta,
        tie_word_embeddings=cfg.tie_embeddings, hidden_act="silu", attention_bias=False, mlp_bias=False,
        bos_token_id=1, eos_token_id=1, pad_token_id=0, attention_dropout=0.0, use_cache=True,
        architectures=["LlamaForCausalLM"], model_type="llama",
    )
    conf._attn_implementation = "eager"
    hf = LlamaForCausalLM(conf).eval()
    hd = cfg.d_model // cfg.n_heads
    sd = {"model.embed_tokens.weight": m.tok_emb.weight.detach().clone()}
    for i, blk in enumerate(m.layers):
        p = f"model.layers.{i}"
        sd[p + ".input_layernorm.weight"] = blk.attn_norm.weight.detach().clone()
        sd[p + ".self_attn.q_proj.weight"] = permute_qk(blk.attn.q_proj.weight.detach().clone(), cfg.n_heads, hd)
        sd[p + ".self_attn.k_proj.weight"] = permute_qk(blk.attn.k_proj.weight.detach().clone(), cfg.n_kv_heads, hd)
        sd[p + ".self_attn.v_proj.weight"] = blk.attn.v_proj.weight.detach().clone()
        sd[p + ".self_attn.o_proj.weight"] = blk.attn.o_proj.weight.detach().clone()
        sd[p + ".post_attention_layernorm.weight"] = blk.mlp_norm.weight.detach().clone()
        sd[p + ".mlp.gate_proj.weight"] = blk.mlp.gate_proj.weight.detach().clone()
        sd[p + ".mlp.up_proj.weight"] = blk.mlp.up_proj.weight.detach().clone()
        sd[p + ".mlp.down_proj.weight"] = blk.mlp.down_proj.weight.detach().clone()
    sd["model.norm.weight"] = m.norm.weight.detach().clone()
    sd["lm_head.weight"] = m.lm_head.weight.detach().clone()
    res = hf.load_state_dict(sd, strict=False)
    assert not res.missing_keys and not res.unexpected_keys, (res.missing_keys[:5], res.unexpected_keys[:5])
    hf.tie_weights()
    # verify logits
    tok = load_tokenizer(os.path.join(ROOT, "release_v2", "tokenizer", "tokenizer.json"))
    ids = [4] + tok.encode(SYS, add_special_tokens=False).ids + [1, 2] + tok.encode("今天心情有点不好，能安慰我一下吗？", add_special_tokens=False).ids + [1, 3]
    x = torch.tensor([ids])
    with torch.no_grad():
        a = m(x); b = hf(x).logits
    diff = float((a - b).abs().max())
    print("[convert] persona prompt seq_len", len(ids), "max_abs_logit_diff", diff)
    assert diff < 1e-3, diff
    # also check an arithmetic prompt used by the new SFT model
    ids_arith = [4] + tok.encode(SYS, add_special_tokens=False).ids + [1, 2] + tok.encode("7 + 8 = ?", add_special_tokens=False).ids + [1, 3]
    xa = torch.tensor([ids_arith])
    with torch.no_grad():
        aa = m(xa); bb = hf(xa).logits
    diff_arith = float((aa - bb).abs().max())
    print("[convert] arith prompt seq_len", len(ids_arith), "max_abs_logit_diff", diff_arith)
    assert diff_arith < 1e-3, diff_arith
    os.makedirs(OUT, exist_ok=True)
    hf.save_pretrained(OUT, safe_serialization=True)
    # tokenizer files
    tokdir = os.path.join(ROOT, "release_v2", "tokenizer")
    shutil.copy2(os.path.join(tokdir, "tokenizer.json"), os.path.join(OUT, "tokenizer.json"))
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 512,
        "bos_token": "<|eos|>",
        "eos_token": "<|eos|>",
        "pad_token": "<|pad|>",
        "unk_token": "<|unk|>",
        "clean_up_tokenization_spaces": False,
        "add_bos_token": False,
        "add_eos_token": False,
        "added_tokens_decoder": {
            "0": {"content": "<|pad|>", "special": True, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False},
            "1": {"content": "<|eos|>", "special": True, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False},
            "2": {"content": "<|user|>", "special": True, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False},
            "3": {"content": "<|assistant|>", "special": True, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False},
            "4": {"content": "<|system|>", "special": True, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False},
            "5": {"content": "<|unk|>", "special": True, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False},
        },
    }
    json.dump(tokenizer_config, open(os.path.join(OUT, "tokenizer_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    special = {"bos_token": "<|eos|>", "eos_token": "<|eos|>", "pad_token": "<|pad|>", "unk_token": "<|unk|>",
               "additional_special_tokens": ["<|user|>", "<|assistant|>", "<|system|>"]}
    json.dump(special, open(os.path.join(OUT, "special_tokens_map.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    gen = {
        "bos_token_id": 1, "eos_token_id": 1, "pad_token_id": 0,
        "do_sample": False, "max_length": 512, "max_new_tokens": 80,
        "repetition_penalty": 1.1, "temperature": 0.85, "top_k": 50, "top_p": 0.9,
    }
    json.dump(gen, open(os.path.join(OUT, "generation_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[convert] saved HF model to", OUT)

if __name__ == "__main__":
    main()
