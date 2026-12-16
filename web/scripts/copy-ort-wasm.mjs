// Copy the ONNX Runtime Web WASM binaries next to the site, so they are served
// from our own origin (static export + COEP: no third-party CDN).
import { copyFileSync, existsSync, mkdirSync, readdirSync } from "node:fs";
import { join } from "node:path";

const src = join("node_modules", "onnxruntime-web", "dist");
const dest = join("public", "ort");
if (!existsSync(src)) process.exit(0);
mkdirSync(dest, { recursive: true });
// The runtime itself (ort.webgpu.min.mjs, WebGPU + WASM) is loaded from /ort/ at run time,
// outside the bundler, together with the WASM binaries it needs.
const files = readdirSync(src).filter(
  (f) => /^ort-wasm-simd-threaded.*\.(wasm|mjs)$/.test(f) || f === "ort.webgpu.min.mjs",
);
for (const f of files) copyFileSync(join(src, f), join(dest, f));
console.log(`copied ${files.length} onnxruntime-web files to ${dest}`);
