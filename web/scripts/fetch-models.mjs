// Download the exported ONNX models (GitHub Release) into public/models and
// verify each file against the SHA-256 written in the manifest.
// Models are kept out of git; this runs before every build (Vercel, CI).
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const RELEASE =
  process.env.MODELS_URL ??
  "https://github.com/AOUIDAWajih/vision-ai-analyzer/releases/download/models-v1";
const dir = join("public", "models");
const sha = (buf) => createHash("sha256").update(buf).digest("hex");

async function download(name) {
  const res = await fetch(`${RELEASE}/${name.replaceAll("/", "__")}`);
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  return Buffer.from(await res.arrayBuffer());
}

async function main() {
  mkdirSync(join(dir, "labels"), { recursive: true });
  const manifestPath = join(dir, "manifest.json");
  if (!existsSync(manifestPath)) writeFileSync(manifestPath, await download("manifest.json"));
  const { models } = JSON.parse(readFileSync(manifestPath, "utf8"));

  for (const m of models) {
    const labels = join(dir, m.labels);
    if (!existsSync(labels)) {
      mkdirSync(dirname(labels), { recursive: true });
      writeFileSync(labels, await download(m.labels));
    }
    const path = join(dir, m.file);
    if (existsSync(path) && sha(readFileSync(path)) === m.sha256) continue;
    process.stdout.write(`downloading ${m.file} (${(m.sizeBytes / 1e6).toFixed(1)} MB)... `);
    const buf = await download(m.file);
    if (sha(buf) !== m.sha256) throw new Error(`${m.file}: checksum mismatch`);
    writeFileSync(path, buf);
    console.log("ok");
  }
  console.log(`models ready (${models.length})`);
}

main().catch((err) => {
  console.error(err.message);
  process.exit(1);
});
