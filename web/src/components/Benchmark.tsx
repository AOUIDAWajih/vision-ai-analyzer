"use client";

import { useEffect, useState } from "react";
import { Download, Gauge, Loader2 } from "lucide-react";
import { benchmark } from "@/lib/vision/engine";
import type { Backend, BenchmarkResult } from "@/lib/vision/types";
import { useRuntime } from "./Analyzer";
import { useI18n } from "./I18n";
import { loadImage, useSamples } from "./ImagePicker";
import { Badge, mb, ms, Panel, Select } from "./ui";

const WARMUP = 3;

type MemoryApi = { measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }> };

export function Benchmark() {
  const { t } = useI18n();
  const { env, manifest, error } = useRuntime();
  const samples = useSamples();
  const [sample, setSample] = useState("street.jpg");
  const [runs, setRuns] = useState("20");
  const [backends, setBackends] = useState<Backend[]>(["wasm"]);
  const [selected, setSelected] = useState<string[]>([]);
  const [results, setResults] = useState<BenchmarkResult[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [memory, setMemory] = useState<number | null>(null);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- defaults once the manifest and runtime are known
    setSelected(manifest.map((m) => m.id));
  }, [manifest]);
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- defaults once the runtime is known
    if (env?.webgpu) setBackends(["webgpu", "wasm"]);
  }, [env]);

  const toggle = <T,>(list: T[], v: T) => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);

  const run = async () => {
    setResults([]);
    setFailure(null);
    setMemory(null);
    const img = await loadImage(`/samples/${sample}`, sample);
    const out: BenchmarkResult[] = [];
    try {
      for (const m of manifest.filter((x) => selected.includes(x.id))) {
        for (const b of backends) {
          setBusy(`${m.name} · ${b.toUpperCase()}`);
          const r = await benchmark(m, img.element, b, Number(runs), WARMUP, (done, total, phase) =>
            setBusy(`${m.name} · ${b.toUpperCase()} · ${phase === "run" ? `${done}/${total}` : t("download", "téléchargement")}`),
          );
          out.push(r);
          setResults([...out]);
        }
      }
      // Page memory, workers included (Chromium, cross-origin isolated pages only).
      const api = performance as unknown as MemoryApi;
      if (self.crossOriginIsolated && api.measureUserAgentSpecificMemory) {
        setBusy(t("Measuring memory…", "Mesure de la mémoire…"));
        try {
          setMemory((await api.measureUserAgentSpecificMemory()).bytes);
        } catch {
          setMemory(null); // not exposed by this browser: shown as "—"
        }
      }
    } catch (e) {
      setFailure(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const max = Math.max(1, ...results.map((r) => r.median));
  const exportJson = () => {
    const payload = {
      tool: "Vision AI Analyzer benchmark",
      createdAt: new Date().toISOString(),
      method: { image: sample, warmup: WARMUP, runs: Number(runs), measured: "session.run + output read-back, median" },
      environment: { ...env, userAgent: navigator.userAgent, pageMemoryBytes: memory },
      results: results.map((r) => ({ ...r, model: manifest.find((m) => m.id === r.modelId) })),
    };
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
    a.download = "benchmark.json";
    a.click();
    URL.revokeObjectURL(a.href);
  };

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-[380px_minmax(0,1fr)]">
        <Panel className="space-y-4">
          <Select
            label={t("Test image", "Image de test")}
            value={sample}
            onChange={setSample}
            options={(samples.length ? samples : [{ file: "street.jpg", title: "street" }]).map((s) => ({
              value: s.file,
              label: s.title,
            }))}
          />
          <Select
            label={t("Timed runs per model", "Exécutions mesurées par modèle")}
            value={runs}
            onChange={setRuns}
            testId="runs-select"
            options={["5", "10", "20", "50"].map((v) => ({ value: v, label: `${v} (+${WARMUP} warm-up)` }))}
          />
          <fieldset className="text-sm">
            <legend className="mb-1 text-muted">{t("Engines", "Moteurs")}</legend>
            {(["webgpu", "wasm"] as Backend[]).map((b) => (
              <label key={b} className="mr-4 inline-flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={backends.includes(b)}
                  disabled={b === "webgpu" && !env?.webgpu}
                  onChange={() => setBackends(toggle(backends, b))}
                />
                {b === "webgpu" ? "WebGPU" : "WASM"}
                {b === "webgpu" && env && !env.webgpu && <span className="text-xs text-muted">({t("not available", "indisponible")})</span>}
              </label>
            ))}
          </fieldset>
          <fieldset className="space-y-1 text-sm">
            <legend className="mb-1 text-muted">{t("Models", "Modèles")}</legend>
            {manifest.map((m) => (
              <label key={m.id} className="flex items-center gap-2">
                <input type="checkbox" checked={selected.includes(m.id)} onChange={() => setSelected(toggle(selected, m.id))} />
                {m.name}
                <span className="text-xs text-muted">({m.task})</span>
              </label>
            ))}
          </fieldset>
          <button
            onClick={run}
            disabled={!!busy || selected.length === 0 || backends.length === 0}
            data-testid="run-benchmark"
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-accent py-2.5 font-medium text-black disabled:opacity-50"
          >
            {busy ? <Loader2 className="size-4 animate-spin" aria-hidden /> : <Gauge className="size-4" aria-hidden />}
            {busy ?? t("Run benchmark", "Lancer le benchmark")}
          </button>
          {(error || failure) && (
            <p className="rounded-lg bg-warn/10 px-3 py-2 text-sm text-warn" role="alert">
              {error ?? failure}
            </p>
          )}
        </Panel>

        <Panel>
          <h3 className="mb-3 text-sm font-medium">{t("This device", "Cet appareil")}</h3>
          {env ? (
            <dl className="grid grid-cols-2 gap-x-6 gap-y-2 text-sm md:grid-cols-3" data-testid="env">
              <Env k="WebGPU" v={env.webgpu ? t("available", "disponible") : t("not available", "indisponible")} />
              <Env k={t("WASM threads", "Threads WASM")} v={`${env.threads} / ${env.cores} ${t("cores", "cœurs")}`} />
              <Env k="crossOriginIsolated" v={String(env.crossOriginIsolated)} />
              <Env k="ONNX Runtime Web" v={env.ortVersion} />
              <Env k={t("Page memory", "Mémoire de la page")} v={memory ? mb(memory) : "—"} />
              <Env k={t("Browser", "Navigateur")} v={typeof navigator !== "undefined" ? browserName(navigator.userAgent) : ""} />
            </dl>
          ) : (
            <p className="text-sm text-muted">…</p>
          )}
          <p className="mt-4 text-xs leading-relaxed text-muted">
            {t(
              `Method: same image and fixed input size per model, ${WARMUP} warm-up runs, then the median of N timed runs. Timed = session.run + reading the output back (GPU → CPU), without pre/post-processing. Numbers depend on this device and browser: compare them only with the same setup.`,
              `Méthode : même image et taille d'entrée fixe par modèle, ${WARMUP} exécutions de chauffe, puis la médiane de N exécutions mesurées. Mesuré = session.run + lecture de la sortie (GPU → CPU), sans pré/post-traitement. Les chiffres dépendent de cet appareil et de ce navigateur : ne les comparer qu'à configuration égale.`,
            )}
          </p>
        </Panel>
      </div>

      {results.length > 0 && (
        <Panel className="overflow-x-auto">
          <table className="w-full min-w-[760px] text-sm" data-testid="benchmark-table">
            <thead className="text-left text-muted">
              <tr className="border-b border-line">
                <th className="py-2 font-normal">{t("Model", "Modèle")}</th>
                <th className="font-normal">{t("Engine", "Moteur")}</th>
                <th className="font-normal">{t("Input", "Entrée")}</th>
                <th className="font-normal">{t("Size", "Taille")}</th>
                <th className="w-1/4 font-normal">{t("Median", "Médiane")}</th>
                <th className="font-normal">p90</th>
                <th className="font-normal">FPS</th>
                <th className="font-normal">{t("Session", "Session")}</th>
                <th className="font-normal">{t("Documented accuracy", "Précision documentée")}</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r) => {
                const m = manifest.find((x) => x.id === r.modelId)!;
                return (
                  <tr key={`${r.modelId}-${r.backend}`} className="border-b border-line/60">
                    <td className="py-2">{m.name}</td>
                    <td>
                      <Badge tone={r.backend === "webgpu" ? "accent" : "muted"}>{r.backend.toUpperCase()}</Badge>
                    </td>
                    <td className="num">
                      {m.input.width}×{m.input.height}
                    </td>
                    <td className="num">{mb(m.sizeBytes)}</td>
                    <td>
                      <div className="flex items-center gap-2">
                        <span className="num w-14">{ms(r.median)} ms</span>
                        <span className="h-1.5 flex-1 rounded bg-line">
                          <span className="block h-full rounded bg-accent" style={{ width: `${(r.median / max) * 100}%` }} />
                        </span>
                      </div>
                    </td>
                    <td className="num">{ms(r.p90)}</td>
                    <td className="num">{(1000 / r.median).toFixed(1)}</td>
                    <td className="num">{ms(r.sessionMs)} ms</td>
                    <td className="text-xs text-muted">
                      {m.metrics
                        .filter((x) => !x.name.includes("acc@5") && x.name !== "pixel_acc")
                        .map((x) => `${x.name} ${x.value}`)
                        .join(" · ")}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
            <span>
              {t(
                "Accuracy figures come from the torchvision / Ultralytics model cards (not measured here).",
                "Les précisions viennent des fiches officielles torchvision / Ultralytics (non mesurées ici).",
              )}
            </span>
            {!busy && (
              <button onClick={exportJson} className="flex items-center gap-1.5 rounded-lg border border-line px-3 py-1.5 hover:border-accent">
                <Download className="size-3.5" aria-hidden /> JSON
              </button>
            )}
          </div>
        </Panel>
      )}
    </div>
  );
}

function Env({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <dt className="text-xs text-muted">{k}</dt>
      <dd className="num">{v}</dd>
    </div>
  );
}

function browserName(ua: string) {
  const m = ua.match(/(Edg|Chrome|Firefox|Version)\/(\d+)/);
  if (!m) return "?";
  const name = m[1] === "Edg" ? "Edge" : m[1] === "Version" ? "Safari" : m[1];
  return `${name} ${m[2]}`;
}
