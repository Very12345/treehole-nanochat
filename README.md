# 树洞 NanoChat · 默认 v6 (50M) / 旧版 19M 可选

> **2026-12-17 更新**：在线页面默认模型已切换为 **树洞角色模型 v6（49.6M 参数）**：在修复 `A君 / E君` 等字母别名残留后，用重建的干净语料从头预训练的 50M 角色模型（训练配比沿用 v5）。旧的 19M 原始基座 / 人设 v8 以及 v5 仍可在下拉框中切换（`?model=base`、`?model=persona`）。下方 19M 说明保留为旧版文档。

## v6（当前默认）

- 参数量 **49,560,960**（d_model 384 / 20 层 / 6 查询头 / 2 KV 头 / d_ff 1536）；从零预训练，使用 `[USER] … [EOS] [ASSISTANT] … [EOS]` 角色格式，不使用 SYSTEM 或人设前缀。
- **本轮核心修复**：统一用 `[A-Za-z]+\s*君`（无边界）清理 `A君 / E君 / a君 / hhhhC君` 等字母别名，并清理 `另一位用户君`、`你君/我君` 等替换产物；不改动 `字母君 / 字幕君 / 王昭君 / 诸君` 等正常用语。
- 干净树洞语料：720,489 条对话（train 684,469 / val 36,020）、42,342,788 tokens；质量审计：字母别名/PII/重复/角色序列错误均为 0。
- 训练：主训练 12,000 步（best val 3.7767 @4500）；focus 续训 2,500 步（best 3.7419）；math 续训 3,000 步（best 3.7594，final 3.7607）。验证集为清洗后重建，不能与 v5 的 val_loss 直接横比。
- 评测（最终 math final）：固定 6 个对话 prompt，重复惩罚 1.15 时 **6/6 正常 EOS、0 角色泄漏**；40 条含“君/另一位用户”的留出提问，**0 条别名残留**。回答仍可能偏短、跑题或复读，不是可靠助手。
- 训练配比沿用 v5：主训练 92% 树洞 / 5% 算术 / 3% 世界知识；focus 12/8；math 20/6。世界知识只来自固定 Chinese-SimpleQA 小集合（CC-BY-NC-SA-4.0），不是通用百科能力。
- 网页同时提供 fp16 ONNX（约 113 MB，WebGPU 运行）和 q8 ONNX（约 57 MB，WASM 回退）；fp16 通过 Git LFS 存储，Actions checkout 开启 LFS 后打包进 Pages artifact。

模型文件在 `public/models/treehole-nanochat-v6/`，旧版本（v5 / 19M）仍可在页面下拉框切换。

## v5（保留作对比，已非默认）

- 参数量 **49,560,960**；从零预训练，使用 `[USER] … [EOS] [ASSISTANT] … [EOS]` 角色格式。
- 树洞语料：60 万候选帖中 255,527 个帖子进入最终对话，720,493 条对话、约 42.3M token。
- 注入固定数据集：EleutherAI/arithmetic 与 OpenStellarTeam/Chinese-SimpleQA，另有同一算术任务族的确定性规则生成补强。
- 已知问题：输出中残留 `A君 / E君` 等字母称谓（v6 已修复）。
- 网页同时提供 fp16 ONNX（约 113 MB，WebGPU）和 q8 ONNX（约 57 MB，WASM 回退）。

模型文件在 `public/models/treehole-nanochat-v5/`。

一个 **18.7M 参数**

一个 **18.7M 参数**的中文树洞风格小模型。网页里可以切换两个模型：**人设模型 v8**（经过对话 SFT）和**原始预训练基座 pretrain**（只做过预训练、未做对话对齐）。

**在线体验（GitHub Pages，纯静态）：**  
https://very12345.github.io/treehole-nanochat/

- 默认：原始基座 pretrain
- 人设可选：<https://very12345.github.io/treehole-nanochat/?model=persona>（或用对话框右上角下拉框切换）

> 研究原型，不是可靠助手。19M 的小模型会跑题、复读、记混、答得离谱；原始基座更会胡乱续写。请不要把它当作事实来源、医疗/心理/法律建议或真实的人。所有推理都在你的浏览器里完成，不上传对话。

![洞洞 · 树洞 NanoChat 19M 页面截图](./screenshot.png)

## 两个模型

| 项目 | 人设模型 v8（可选） | 原始基座 pretrain（默认） |
|---|---|---|
| 静态目录 | `public/models/treehole-nanochat-v8/` | `public/models/treehole-nanochat-base/` |
| 来源 checkpoint | `release_v2/checkpoints/sft.pt`（step 177，val loss 4.4977） | `release_v1/checkpoints/pretrain.pt`（step 9206，val loss 4.8610） |
| 训练 | 预训练 + 多版树洞人设 SFT（最终人设 v8） | 仅预训练：树洞帖子/评论，603,324,416 tokens，9,206 步，单张 4090 约 41.1 分钟 |
| 输入格式 | `[SYSTEM]你是洞洞。[EOS]` + `[USER]… [ASSISTANT]…` 对话模板；保留多轮历史（512 token 预算） | 用户文本直接作为原始文档前缀续写；不加 SYSTEM/USER/ASSISTANT，不用多轮历史 |
| 输出 | 简短、洞洞口吻的聊天回复；仍会跑题、记混 | 原始预训练续写，常常直接 EOS；页面强制 `min_new_tokens=12` 以显示一段续写，可能复读、乱码或突然转向 |
| 人设兜底 | 可选（**默认关闭**）；只对短身份问题生效 | 不提供（下拉选择原始基座时隐藏该开关） |
| 选择方式 | 下拉框选“人设模型 v8”，或 `?model=persona` | 下拉框选“原始基座 pretrain”，或 URL 不带 `model` / `?model=base` |

切换模型会重新加载页面与对应权重（保留 `device` 查询参数）；每个模型首次加载需下载约 25 MB（WASM q8）或 49 MB（WebGPU fp16），之后浏览器按目录 URL 缓存。

### 关于算术 SFT（已撤回）

此前把 `arith_v1` 的算术全表模型放到线上，发现它在 236 个一位数事实上是查表记忆，未见事实只有 14.3%，且人设明显变差；已撤回，线上恢复人设 v8。实验产物留在本地 `th_train/arith_v1/`，不在本仓库。页面不再含算术输入规范化或算术文案。

## 页面特性

- **纯静态站点**：没有后端、没有 API key、没有服务器推理。权重、分词器、ONNX Runtime WASM 全部随站点静态加载，可以放在 GitHub Pages。
- **Transformers.js v4 + ONNX Runtime Web**：浏览器里加载带 KV cache 的 ONNX 模型，支持流式输出、采样、停止生成和浏览器缓存。
- **WebGPU / WASM 自适应**：
  - 检测到 WebGPU 且支持 `shader-f16` 时加载 `onnx/model_fp16.onnx`（约 49 MB）；
  - 否则回退 `onnx/model_quantized.onnx`（int8 动态量化，约 25 MB，单线程 WASM）。
  - **自动选择规则**：只要浏览器提供 WebGPU 适配器且支持 `shader-f16`，就自动进入 **WebGPU · fp16**（不再按 GPU 厂商或是否集显区分）；没有 WebGPU，或 GPU 不支持 `shader-f16` 时自动回退 **WASM · q8**。
  - **性能提示（本机 Intel 集显实测）**：WebGPU fp16 约 4–5 tok/s，WASM q8 约 59–69 tok/s；自动模式现在仍会按你的要求优先 WebGPU。如果在本机觉得慢，可手动切换：
    - `?device=wasm` 强制 WASM q8（本机更快）；
    - `?device=webgpu` 强制 WebGPU fp16；当前自动模式已等价于“可用就 WebGPU”；
    - 页面侧栏“切换运行模式”按钮也会跳转对应模式（同时保留当前 `model` 选择）。
- **达到长度上限时可继续生成**：每轮最多生成 80 tokens；如果生成在 80 tokens 处停下、没有输出 EOS（常见于原始基座被截在半句），助手气泡下方会显示 **“继续生成 →”** 按钮。点击后从原文末尾继续生成，并追加到同一个气泡里；如果续写再次触顶，按钮会继续出现。人设模型会按对话模板续写最后一条助手回复，原始基座会把原文与续写拼在一起继续续写。发送新消息后旧按钮会隐藏；手动停止不会显示该按钮。
- **默认不插入欢迎气泡**：清空对话后消息区为空，上下文从 `0 / 512` 开始；不会把任何展示性欢迎语写进模型历史。
- **人设兜底默认关闭**：开启后只对“你是谁？”这类不超过 26 字符的短身份问题返回固定人设句；关闭时全部由人设模型生成。原始基座不提供该兜底。
- **上下文**：人设模型 512 tokens 总计（人设前缀 6 + 历史 + 当前输入 + 回复），默认最多生成 80 tokens；历史超限自动整轮丢弃最早的对话。原始基座只取当前输入并截断到预算内。
- 温度滑块 0–1.5（默认 0.85）；`温度=0` 为贪心。清空对话会重置上下文和快捷提问。

## 模型与转换

- 模型结构：Llama 风格 decoder，20 层、d_model=256、4 查询头 / 2 KV 头、d_ff=688、SwiGLU、RMSNorm、RoPE、tied embedding；vocab 16,384；`max_seq_len=512`；18,704,640 参数。
- 两个 checkpoint 都转换为标准 `LlamaForCausalLM` 并导出带 KV cache 的 ONNX：
  1. 自定义 NanoChat 权重映射为标准 HF Llama 配置；
  2. 自定义 RoPE 用相邻奇偶维度配对，而 HF Llama 用前半/后半配对，因此对 Q/K 输出行做 `(偶数维, 奇数维)` 重排；
  3. 原始 PyTorch vs HF Llama logits 最大绝对误差：人设 v8 `1.2e-5`；原始基座 `1.7e-5`（固定提示）；
  4. Optimum 导出 **带 KV cache** 的 ONNX（`text-generation-with-past`, opset 17）：fp16 和 fp32；
  5. fp32 动态量化为 int8（`model_quantized.onnx`）；
  6. 用 Transformers.js v4.3.2 在 Node 中验证：人设 v8 q8 正常生成；原始基座 q8 在 `min_new_tokens=12` 下生成非空续写。
- 转换脚本支持参数：`tools/prepare_hf_model.py --ckpt <checkpoint> --out <dir>`；完整命令见 [tools/README.md](./tools/README.md)。

模型文件：

```
public/models/
├── treehole-nanochat-v8/
│   ├── config.json
│   ├── generation_config.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   ├── special_tokens_map.json
│   └── onnx/
│       ├── model_fp16.onnx        # 49 MB，WebGPU fp16
│       └── model_quantized.onnx   # 24 MB，WASM q8
└── treehole-nanochat-base/
    ├── config.json
    ├── generation_config.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    └── onnx/
        ├── model_fp16.onnx        # 49 MB
        └── model_quantized.onnx   # 24 MB
```

目录名带 `-v8` / `-base` 后缀：浏览器 Cache API 以 URL 为键，版本化目录可避免继续命中旧权重（包括短暂上线过的算术权重）。`public/ort/` 自托管 ONNX Runtime Web asyncify WASM，避免依赖 CDN。

## 本地运行

```bash
npm install
npm run dev
# 打开 http://127.0.0.1:5173/
```

WebGPU 需要安全上下文；`localhost` / `127.0.0.1` 或 HTTPS 都可以。建议使用桌面版 Chrome / Edge；其他浏览器或不支持 WebGPU 时会自动走 WASM。

```bash
npm run build
npm run preview
```

`vite.config.js` 使用 `base: "./"`，资源路径是相对路径，可部署到 GitHub Pages 的 `/treehole-nanochat/` 等子路径。`tools/postbuild.mjs` 会替换 Transformers.js 自带的、被 GitHub push protection 误判为密钥的 gist 文档链接（不是真实密钥）。

## 部署到 GitHub Pages

当前站点由 **GitHub Actions** 构建并部署（`.github/workflows/deploy.yml`）：

1. 推送到 `main`（或手动触发 workflow）后，Actions 自动 `npm ci && npm run build`，再通过 `actions/deploy-pages` 发布 `dist`；
2. GitHub 仓库 Settings → Pages → Source 需设为 **GitHub Actions**；
3. 当前仓库 Pages 地址：<https://very12345.github.io/treehole-nanochat/>。

也可以 `npm run build` 后把 `dist/` 内容推到任意静态托管。

## 已知限制

- **人设模型 v8**：19M 参数 + 约 2 千条 SFT 对话；人格只能做到“短回复里有点样子”，对没见过的问法仍可能答非所问、复读或胡言乱语；多轮记忆很弱。
- **原始基座 pretrain**：没有对话对齐，也没有指令遵循；输入只是续写前缀，输出常常以 EOS 结束或跳转到无关树洞文本。页面强制至少生成 12 tokens 只为让回复不为空，不代表质量。它只是用于观察预训练基座的状态。
- 两个模型都只有 19M 参数；原始基座的输出不代表“洞洞”人设。
- 人设兜底**默认关闭**；开启后也只覆盖很短、很直接的身份/能力问题，长问法或追问仍由模型回答，可能露馅；该开关仅在切换到人设模型 v8 后显示。
- 单次生成最多 80 tokens；触顶会出现“继续生成 →”按钮按需续写（可重复点击，每次仍最多 80 tokens）。人设模型上下文满 512 时会丢弃最早整轮历史。
- 首次加载单个模型需下载 25–49 MB 权重 + 约 1.3 MB 分词器；之后依赖浏览器缓存。GitHub Pages 无 COOP/COEP，因此 WASM 使用单线程；没有离线 Service Worker。
- 仅作技术演示/研究用途；请勿将其输出用于医疗、法律、财务或其他高风险决策。

## 技术栈与致谢

- [Transformers.js](https://github.com/huggingface/transformers.js) v4.3.2（Apache-2.0）
- [ONNX Runtime Web](https://onnxruntime.ai/)（MIT）
- [Vite](https://vite.dev/)（MIT）
- 模型与训练：树洞 NanoChat 19M 第一版预训练基座 + 人设 SFT v8；原始树洞数据未包含在本仓库。
- 代码 MIT License；模型权重作为研究原型提供，不附带任何可靠性或适用性保证。
