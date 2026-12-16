import type { NextConfig } from "next";

// Fully static site: no server, the models run in the visitor's browser.
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
  // COOP/COEP (needed for multi-threaded WASM) are set by the host:
  // vercel.json in production, ../serve.json for the local production preview.
};

export default nextConfig;
