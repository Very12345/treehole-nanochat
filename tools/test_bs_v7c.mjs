// Smoke test for the role-aware 50M v6 browser assets (Node CPU, q8).
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { env, AutoTokenizer, AutoModelForCausalLM, Tensor } from '@huggingface/transformers';
const WEB = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
env.allowRemoteModels = false; env.allowLocalModels = true;
env.localModelPath = path.join(WEB, 'public', 'models') + path.sep; env.useBrowserCache = false;
const tok = await AutoTokenizer.from_pretrained('treehole-nanochat-v7c');
const t0 = Date.now();
const model = await AutoModelForCausalLM.from_pretrained('treehole-nanochat-v7c', { dtype: 'q8', device: 'cpu' });
console.log('loaded q8 in', ((Date.now()-t0)/1000).toFixed(1), 's');
for (const q of ['请计算：27 + 48 = ?', '请计算：(18 + 27) × 3 = ?', '怎样提高学习效率？']) {
  const qids = tok.encode(q, { add_special_tokens: false });
  const ids = [2, ...qids, 1, 3];
  const input = new Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
  const t = Date.now();
  const out = await model.generate({ inputs: input, max_new_tokens: 40, do_sample: false, repetition_penalty: 1.15, eos_token_id: 1, pad_token_id: 0 });
  console.log(q, '->', tok.decode(out.tolist()[0].slice(ids.length), { skip_special_tokens: true }).trim(), '|', ((Date.now()-t)/1000).toFixed(2), 's');
}
