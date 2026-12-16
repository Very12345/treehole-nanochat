# 洞洞 · 树洞 NanoChat 19M · 算术版

一个 **18.7M 参数**的中文树洞风格小模型。人设是“洞洞”——树洞里一个普通同学，说话简短、真诚、带一点冷幽默；现在还记住了一位数的加减乘表。

**在线体验（GitHub Pages，纯静态）：**  
https://very12345.github.io/treehole-nanochat/

> 研究原型，不是可靠助手。19M 的小模型会跑题、复读、记混、答得离谱；算术只覆盖训练过的 236 个一位数事实，不是通用计算器。请不要把它当作事实来源、医疗/心理/法律建议或真实的人。所有推理都在你的浏览器里完成，不上传对话。

![洞洞 · 树洞 NanoChat 19M 页面截图](./screenshot.png)

## 这一版新增了什么

- 模型从人设 SFT v8（`sft.pt`）继续做了 340 步算术 SFT（无 RL），使用 `arith_v1/checkpoints/arith_single_full.pt`。
- 覆盖全部 **236 个一位数事实**：加法 100 对（0–9 + 0–9）、减法 55 对（0–9，非负）、乘法 81 对（1–9 × 1–9）。
- 在带空格问法（`7 + 8 = ?`、`计算：7 + 8 = ?`、`7 + 8 等于多少？`）上，原始 PyTorch 模型与导出后的 Transformers.js ONNX q8 模型穷举精确匹配都是 **236/236 = 100%**。
- **不是泛化算法**：留出 35 个未见事实的对照实验只有 **5/35 = 14.3%**；未训练两位数；直接训练两位数时准确率只有 0–5%。
- **问法格式很敏感**：训练时数字和运算符之间有空格；`7+8=?`（无空格）只能到 31.4%。因此网页加了一层轻量输入规范化：用户输入 `7+8=?`、`7*8`、`计算：7+8` 等一位数算式时，会在发送给模型前转换成训练用的带空格形式；用户原始消息仍按原样显示。只处理加法、非负减法、1–9 乘法，超出范围不改写。
- 页面人设兜底**默认关闭**；首屏不再插入任何默认助手消息，清空后消息区为空、上下文从 `0 / 512` 开始。

## 这是什么

- **纯静态站点**：没有后端、没有 API key、没有服务器推理。权重、分词器、ONNX Runtime WASM 全部随站点静态加载，可以放在 GitHub Pages。
- **Transformers.js v4 + ONNX Runtime Web**：浏览器里加载 ONNX 模型，支持 KV cache、流式输出、采样、停止生成和浏览器缓存。
- **WebGPU / WASM 自适应**：
  - 检测到 WebGPU 且支持 `shader-f16` 时加载 `onnx/model_fp16.onnx`（约 49 MB）；
  - 否则回退 `onnx/model_quantized.onnx`（int8 动态量化，约 25 MB，单线程 WASM）。
  - **本机集成显卡（Intel gen-12lp）实测**：WebGPU fp16 约 4–5 tok/s，WASM q8 约 59–69 tok/s；因此自动模式在 Intel 集显上会优先 WASM。独立显卡/Apple Silicon 上通常 WebGPU 更快。可手动覆盖：
    - `?device=webgpu` 强制 WebGPU（加载 fp16）；
    - `?device=wasm` 强制 WASM q8；
    - 页面侧栏“切换运行模式”按钮也会跳转对应模式。
- **人设**：
  - 固定前缀 `你是洞洞。`（6 tokens）；设定继承自人设 SFT v8：树洞里一个普通同学；不装专家、不编造事实；不承诺联网/查实时/线下见面/永久记忆。
  - 偏好：靠窗、雨天、橘猫、老歌、带汤汁的番茄炒蛋、咸豆腐脑、奶茶三分糖少冰；不太吃香菜，早起要商量。
  - 算术训练混入 1,000 条 v8 人设回放；4 条随机人设提示抽查仍保持简短洞洞口吻（不是严格评测）。
  - **短身份问题人设兜底**（**默认关闭**，可手动开启）：开启后，像“你是谁？”“你叫什么名字？”这类不超过 26 字符的直接短问，会用应用层固定人设句回答，不调用模型；关闭时所有输入都由模型生成。
- **算术快捷入口**：快捷提问里的“考考算术”会发送 `7 + 8 = ?`；模型应回答 `15`。
- **上下文**：512 tokens 总计（人设前缀 6 + 历史 + 当前输入 + 回复），默认最多生成 80 tokens；历史超限自动整轮丢弃最早的对话，当前问题过长保留末尾 tokens。
- 温度滑块 0–1.5（默认 0.85）；`温度=0` 为贪心。每轮随机采样；清空对话会重置上下文和快捷提问。

## 算术能力边界

| 项目 | 结果 |
|---|---|
| 一位数加法（0–9 + 0–9） | 100/100 |
| 一位数减法（0–9，非负） | 55/55 |
| 一位数乘法（1–9 × 1–9） | 81/81 |
| 一位数三种带空格模板 | 236/236（三种均为 100%） |
| 无空格 `7+8=?`（导出前 PyTorch 模型） | 74/236 = 31.4% |
| 留出 35 个事实（只训练 201 个） | 见过 201/201 = 100%；没见过 5/35 = 14.3% |
| 两位数直接混合 SFT | 各题型 0–5% |

结论：这是一个“记住封闭事实表”的 19M 模型，不是学会了竖式/泛化心算。生产场景要可靠计算请在应用层接入计算器；网页的规范化只是让已训练范围内的一位数列式好用一些。

## 模型与转换

- 原始模型：Llama 风格 decoder，20 层、d_model=256、4 查询头 / 2 KV 头、d_ff=688、SwiGLU、RMSNorm、RoPE、tied embedding；vocab 16,384；`max_seq_len=512`；18,704,640 参数。
- 基座：`release_v2/checkpoints/sft.pt`（人设 SFT v8，step 177，val loss 4.4977）；再以 `arith_v1/checkpoints/arith_single_full.pt`（step 340）作为当前网页模型。
- 转换为 Transformers.js 可加载格式：
  1. 自定义 NanoChat 权重映射为标准 `LlamaForCausalLM` 配置；
  2. 我们的 RoPE 用相邻奇偶维度配对，而 HF Llama 用前半/后半配对，因此对 Q/K 输出行做 `(偶数维, 奇数维)` 重排；新算术模型原始 PyTorch vs HF Llama logits 最大绝对误差：人设提示 `1.1e-5`、算术提示 `1.0e-5`；
  3. Optimum 导出 **带 KV cache** 的 ONNX（`text-generation-with-past`, opset 17）：fp16 和 fp32；
  4. fp32 动态量化为 int8（`model_quantized.onnx`）；
  5. 用 Transformers.js v4.3.2 在 Node 中验证新 ONNX q8：236/236 一位数事实全对，人设样例正常。
- 转换脚本：`tools/prepare_hf_model.py --ckpt ../arith_v1/checkpoints/arith_single_full.pt --out hf_model_arith`；fp16/fp32 导出与 q8 量化步骤见 [tools/README.md](./tools/README.md)。

模型文件（目录带版本后缀 `-arith1`，避免浏览器继续命中旧权重的 Cache API 缓存）：

```
public/models/treehole-nanochat-arith1/
├── config.json
├── generation_config.json
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
└── onnx/
    ├── model_fp16.onnx        # 49 MB，WebGPU fp16（SHA256 93cf9c97…）
    └── model_quantized.onnx   # 24 MB，WASM q8（SHA256 1584188d…）
```

`public/ort/` 自托管 ONNX Runtime Web 的 asyncify WASM，避免依赖 CDN。

## 本地运行

```bash
npm install
npm run dev
# 打开 http://127.0.0.1:5173/
```

WebGPU 需要安全上下文；`localhost` / `127.0.0.1` 或 HTTPS 都可以。建议使用桌面版 Chrome / Edge；其他浏览器或不支持 WebGPU 时会自动走 WASM。

构建并预览静态产物：

```bash
npm run build
npm run preview
```

`vite.config.js` 使用 `base: "./"`，产物中的资源路径是相对路径，可以直接部署到任意子路径（如 GitHub Pages 的 `/treehole-nanochat/`）。`tools/postbuild.mjs` 会替换 Transformers.js 自带的、被 GitHub push protection 误判为密钥的 gist 文档链接（不是真实密钥），然后上传 Pages artifact。

## 部署到 GitHub Pages

当前站点由 **GitHub Actions** 构建并部署（`.github/workflows/deploy.yml`）：

1. 推送到 `main` 分支（或手动触发 workflow）后，Actions 自动 `npm ci && npm run build`，再通过 `actions/deploy-pages` 发布 `dist`；
2. GitHub 仓库 Settings → Pages → Source 需设为 **GitHub Actions**；
3. 当前仓库 Pages 地址：<https://very12345.github.io/treehole-nanochat/>。

如果你更喜欢自行发布，也可以 `npm run build` 后把 `dist/` 内容推到任意静态托管（包括 `gh-pages` 分支）；Vite 使用相对 base，适配子路径。

## 已知限制

- **模型能力有限**：19M 参数 + 约 2 千条 SFT 对话；人格只能做到“短回复里有点样子”，对没见过的问法仍可能答非所问、复读或胡言乱语。
- **算术是查表不是通则**：只覆盖上文列出的 236 个一位数事实；两位数、带括号、小数、负数、没教过的题不会；留出未见事实仅 14.3%。输入规范化也只识别简单的一位数列式，不处理多步应用题。
- 页面规范化会把 `7+8=?` 变成带空格形式发给模型，但历史里也保存规范化后的用户句；显示气泡仍是原句。
- 多轮记忆很弱：用户前面说了名字，后面不一定会记住；页面会保留历史，但模型未必会用。
- 短身份兜底**默认关闭**；开启后也只覆盖很短、很直接的身份/能力问题，长问法或追问仍由模型回答，可能露馅。
- 回复长度最多 80 tokens；上下文满 512 时会丢弃最早整轮历史。
- 首次加载需下载 25–49 MB 模型 + 约 1.3 MB 分词器；之后依赖浏览器缓存。GitHub Pages 无 COOP/COEP，因此 WASM 使用单线程；没有离线 Service Worker。
- 仅作技术演示/研究用途；请勿将其输出用于医疗、法律、财务或其他高风险决策。

## 技术栈与致谢

- [Transformers.js](https://github.com/huggingface/transformers.js) v4.3.2（Apache-2.0）
- [ONNX Runtime Web](https://onnxruntime.ai/)（MIT）
- [Vite](https://vite.dev/)（MIT）
- 模型与训练：树洞 NanoChat 19M 人设 SFT v8 + 算术 SFT v1（`arith_v1`）；原始树洞数据与训练 checkpoint 未全部包含在本仓库。
- 代码 MIT License；模型权重作为研究原型提供，不附带任何可靠性或适用性保证。
