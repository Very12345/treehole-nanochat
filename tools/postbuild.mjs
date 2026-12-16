// GitHub push protection flags a documentation gist ID inside the bundled
// Transformers.js Whisper error message as a "Mistral AI API Key" (false
// positive). It is not a secret; replace the link in the built bundle only.
import fs from "node:fs";
import path from "node:path";

const assets = path.resolve("dist", "assets");
const BAD = "https://gist.github.com/hollance/42e32852f24243b748ae6bc1f985b13a";
const GOOD = "https://github.com/huggingface/transformers.js";
let changed = 0;

function walk(dir) {
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) walk(p);
    else if (ent.name.endsWith(".js")) {
      const s = fs.readFileSync(p, "utf8");
      if (s.includes(BAD) || s.includes("42e32852f24243b748ae6bc1f985b13a")) {
        const next = s.split(BAD).join(GOOD).split("42e32852f24243b748ae6bc1f985b13a").join("removed-example-id");
        fs.writeFileSync(p, next);
        changed++;
        console.log(`[postbuild] redacted false-positive gist id in ${path.basename(p)}`);
      }
    }
  }
}

walk(assets);
if (!changed) console.log("[postbuild] no false-positive gist id found");
else console.log(`[postbuild] updated ${changed} file(s)`);
