# Model conversion notes

The browser files in `public/models/treehole-nanochat-arith1/` were produced from the
custom 18.7M PyTorch arithmetic checkpoint (`arith_v1/checkpoints/arith_single_full.pt`,
persona v8 + 340-step arithmetic SFT v1) with this pipeline:

1. `python tools/prepare_hf_model.py --ckpt ../arith_v1/checkpoints/arith_single_full.pt --out hf_model_arith` maps the custom NanoChat weights into a standard
   `LlamaForCausalLM` with this config:
   `hidden_size=256, num_hidden_layers=20, num_attention_heads=4,
   num_key_value_heads=2, intermediate_size=688, vocab_size=16384,
   max_position_embeddings=512, rms_norm_eps=1e-5, rope_theta=10000,
   tie_word_embeddings=true`.
   The custom model applies RoPE to adjacent even/odd pairs; HF Llama applies
   it to the first/second halves of each head. Q and K output rows are
   therefore permuted to `(even dims, odd dims)` per head. Verified maximum
   absolute logits difference vs. the original model: `1.1e-5` on the persona
   prompt and `1.0e-5` on the arithmetic prompt (`7 + 8 = ?`).
2. Optimum exports ONNX with KV cache:

   ```bash
   optimum-cli export onnx --model hf_model --task text-generation-with-past \
     --opset 17 --device cpu --dtype fp16 onnx_export_fp16
   ```

   fp16 file: `onnx/model_fp16.onnx` (for WebGPU).
3. The fp32 ONNX is dynamically int8-quantized with ONNX Runtime:

   ```python
   from onnxruntime.quantization import quantize_dynamic, QuantType
   quantize_dynamic("onnx_arith_fp32/model.onnx",
                    "new_model_arith/onnx/model_quantized.onnx",
                    weight_type=QuantType.QInt8)
   # then put new_model_arith/{config.json,generation_config.json,tokenizer*.json,
   # special_tokens_map.json,onnx/model_fp16.onnx,onnx/model_quantized.onnx} into
   # public/models/treehole-nanochat-arith1/
   ```

   resulting in `onnx/model_quantized.onnx` (for the WASM fallback).

Tokenizer files (`tokenizer.json`, `tokenizer_config.json`,
`special_tokens_map.json`), `config.json`, and `generation_config.json` live
next to the `onnx/` folder. The browser uses `env.localModelPath = "models/"`
(a relative path) so that Transformers.js can probe local tokenizer metadata on
a static host; all runtime assets are self-hosted under `public/ort/`.

## Post-build note

Transformers.js bundles a Whisper error-message link whose 32-character gist ID is
falsely flagged by GitHub push protection as a Mistral API key. No secret is
present. `tools/postbuild.mjs` replaces that documentation link in the built JS
bundle only; the site deploy workflow runs it automatically after `vite build`.
