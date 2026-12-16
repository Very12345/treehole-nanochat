# 洞洞 · 树洞 NanoChat 19M

一个 **18.7M 参数**的中文树洞风格小模型。人设是“洞洞”——树洞里一个普通同学，说话简短、真诚、带一点冷幽默。

**在线体验（GitHub Pages，纯静态）：**  
https://very12345.github.io/treehole-nanochat/

> 研究原型，不是可靠助手。19M 的小模型会跑题、复读、记混、答得离谱；请不要把它当作事实来源、医疗/心理/法律建议或真实的人。所有推理都在你的浏览器里完成，不上传对话。

![洞洞 · 树洞 NanoChat 19M 页面截图](./screenshot.png)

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
  - 固定前缀 `你是洞洞。`（6 tokens）；设定写进 SFT 权重：树洞里一个普通同学；不装专家、不编造事实；不承诺联网/查实时/线下见面/永久记忆。
  - 偏好：靠窗、雨天、橘猫、老歌、带汤汁的番茄炒蛋、咸豆腐脑、奶茶三分糖少冰；不太吃香菜，早起要商量。
  - **短身份问题人设兜底**（**默认关闭**，可手动开启）：开启后，像“你是谁？”“你叫什么名字？”这类不超过 26 字符的直接短问，会用应用层固定人设句回答，不调用模型；关闭时所有输入都由模型生成。页面上有明确提示。
- **上下文**：512 tokens 总计（人设前缀 6 + 历史 + 当前输入 + 回复），默认最多生成 80 tokens；历史超限自动整轮丢弃最早的对话，当前问题过长保留末尾 tokens。
- 温度滑块 0–1.5（默认 0.85）；`温度=0` 为贪心。每轮随机采样；清空对话会重置上下文和快捷提问。

## 模型与转换

- 原始模型：Llama 风格 decoder，20 层、d_model=256、4 查询头 / 2 KV 头、d_ff=688、SwiGLU、RMSNorm、RoPE、tied embedding；vocab 16,384；`max_seq_len=512`；18,704,640 参数。
- 从第一版预训练基座 `pretrain.pt` 做了多版人设 SFT 对比，最终训练数据为 **49 个子代理任务生成的 2,450 条树洞风格对话**，清洗后 2,449 条（训练 2,253 / 验证 196，共 6,638 轮），短 system 前缀 `你是洞洞。`，v8 最终 checkpoint（step 177，val loss 4.4977；val-best 4.2927@step60 的人设效果较弱，未采用）。完整实验记录见训练仓库中的 `release_v2/README.md`。
- 转换为 Transformers.js 可加载格式：
  1. 自定义 NanoChat 权重映射为标准 `LlamaForCausalLM` 配置；
  2. 我们的 RoPE 用相邻奇偶维度配对，而 HF Llama 用前半/后半配对，因此对 Q/K 输出行做 `(偶数维, 奇数维)` 重排；原始模型 vs HF Llama logits 最大绝对误差 `1.2e-5`；
  3. Optimum 导出 **带 KV cache** 的 ONNX（`text-generation-with-past`, opset 17）：fp16 和 fp32；
  4. fp32 动态量化为 int8（`model_quantized.onnx`）；
  5. Transformers.js v4.3.2 加载本地 `models/` 目录，`tokenizer.json` 沿用自训练分词器。

模型文件：

```
public/models/treehole-nanochat/
├── config.json
├── generation_config.json
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
└── onnx/
    ├── model_fp16.onnx        # 49 MB，WebGPU fp16
    └── model_quantized.onnx   # 24 MB，WASM q8
```

`public/ort/` 自托管 ONNX Runtime Web 的 asyncify WASM，避免依赖 CDN。转换步骤详见 [tools/README.md](./tools/README.md)。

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

`vite.config.js` 使用 `base: "./"`，产物中的资源路径是相对路径，可以直接部署到任意子路径（如 GitHub Pages 的 `/treehole-nanochat/`）。

## 部署到 GitHub Pages

当前站点由 **GitHub Actions** 构建并部署（`.github/workflows/deploy.yml`）：

1. 推送到 `main` 分支（或手动触发 workflow）后，Actions 自动 `npm ci && npm run build`，再通过 `actions/deploy-pages` 发布 `dist`；
2. GitHub 仓库 Settings → Pages → Source 需设为 **GitHub Actions**；
3. 当前仓库 Pages 地址：<https://very12345.github.io/treehole-nanochat/>。

如果你更喜欢自行发布，也可以 `npm run build` 后把 `dist/` 内容推到任意静态托管（包括 `gh-pages` 分支）；Vite 使用相对 base，适配子路径。

## 已知限制

- **模型能力有限**：19M 参数 + 约 2 千条 SFT 对话，人格只能做到“短回复里有点样子”；对没见过的问法仍可能答非所问、复读或胡言乱语。
- 多轮记忆很弱：用户前面说了名字，后面不一定会记住；页面会保留历史，但模型未必会用。
- 短身份兜底**默认关闭**；开启后也只覆盖很短、很直接的身份/能力问题，长问法或追问仍由模型回答，可能露馅。关闭或保持关闭即可查看模型原始输出。
- 回复长度最多 80 tokens；上下文满 512 时会丢弃最早整轮历史。
- 首次加载需下载 25–49 MB 模型 + 约 1.3 MB 分词器；之后依赖浏览器缓存。GitHub Pages 无 COOP/COEP，因此 WASM 使用单线程；没有离线 Service Worker。
- 仅作技术演示/研究用途；请勿将其输出用于医疗、法律、财务或其他高风险决策。

## 技术栈与致谢

- [Transformers.js](https://github.com/huggingface/transformers.js) v4.3.2（Apache-2.0）
- [ONNX Runtime Web](https://onnxruntime.ai/)（MIT）
- [Vite](https://vite.dev/)（MIT）
- 模型与训练：本项目的树洞 NanoChat 19M 人设 SFT v8；原始树洞数据未包含在本仓库。
- 代码 MIT License；模型权重作为研究原型提供，不附带任何可靠性或适用性保证。
