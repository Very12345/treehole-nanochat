# Model conversion notes

Two browser model directories live under `public/models/`:

| Directory | Source checkpoint | Notes |
|---|---|---|
| `treehole-nanochat-v8/` | `../release_v2/checkpoints/sft.pt` | Persona SFT v8 (step 177) |
| `treehole-nanochat-base/` | `../release_v1/checkpoints/pretrain.pt` | Raw pretrain base (step 9206), no dialogue SFT |

Both checkpoints share the custom 18.7M architecture:

`hidden_size=256, num_hidden_layers=20, num_attention_heads=4,
num_key_value_heads=2, intermediate_size=688, vocab_size=16384,
max_position_embeddings=512, rms_norm_eps=1e-5, rope_theta=10000,
tie_word_embeddings=true`.

## Pipeline

1. Convert custom NanoChat weights to a standard HF Llama and verify logits:

   ```bash
   python tools/prepare_hf_model.py \
     --ckpt ../release_v1/checkpoints/pretrain.pt --out hf_model_base
   python tools/prepare_hf_model.py \
     --ckpt ../release_v2/checkpoints/sft.pt --out hf_model_v8
   ```

   The custom model applies RoPE to adjacent even/odd pairs; HF Llama applies
   it to the first/second halves of each head. Q and K output rows are therefore
   permuted to `(even dims, odd dims)` per head. Verified maximum absolute logits
   difference vs. the original model: base `1.7e-5`, persona v8 `1.2e-5`.

2. Export ONNX with KV cache via Optimum (run once per HF directory):

   ```bash
   optimum-cli export onnx -m hf_model_base --task text-generation-with-past \
     --opset 17 --device cpu --dtype fp16 onnx_base_fp16
   optimum-cli export onnx -m hf_model_base --task text-generation-with-past \
     --opset 17 --device cpu --dtype fp32 onnx_base_fp32
   optimum-cli export onnx -m hf_model_v8 --task text-generation-with-past \
     --opset 17 --device cpu --dtype fp16 onnx_v8_fp16
   optimum-cli export onnx -m hf_model_v8 --task text-generation-with-past \
     --opset 17 --device cpu --dtype fp32 onnx_v8_fp32
   ```

3. Quantize the fp32 graph to int8 for the WASM fallback:

   ```python
   from onnxruntime.quantization import quantize_dynamic, QuantType
   quantize_dynamic("onnx_base_fp32/model.onnx",
                    "base_model/onnx/model_quantized.onnx",
                    weight_type=QuantType.QInt8)
   quantize_dynamic("onnx_v8_fp32/model.onnx",
                    "v8_model/onnx/model_quantized.onnx",
                    weight_type=QuantType.QInt8)
   ```

4. Assemble each browser directory with `config.json`, `generation_config.json`,
   `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`,
   `onnx/model_fp16.onnx` (from the fp16 export) and
   `onnx/model_quantized.onnx` (quantized), then copy to
   `public/models/treehole-nanochat-base/` or
   `public/models/treehole-nanochat-v8/`.

The versioned directory names matter: the browser Cache API keys weights by URL,
so changing weights under the same path would keep serving old cached binaries.

The browser uses `env.localModelPath = "models/"` (a relative path) so that
Transformers.js can probe local tokenizer metadata on a static host; all runtime
assets are self-hosted under `public/ort/`.

## Post-build note

Transformers.js bundles a Whisper error-message link whose 32-character gist ID is
falsely flagged by GitHub push protection as a Mistral API key. No secret is
present. `tools/postbuild.mjs` replaces that documentation link in the built JS
bundle only; the site deploy workflow runs it automatically after `vite build`.
