"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Download, Loader2 } from "lucide-react";
import { analyze, loadManifest, runtimeEnv } from "@/lib/vision/engine";
import type { RuntimeEnv } from "@/lib/vision/protocol";
import type { AnalysisResult, BackendChoice, ModelInfo, Task } from "@/lib/vision/types";
import { classColor, classRgb } from "@/lib/vision/colors";
import { useI18n } from "./I18n";
import { ImagePicker, loadImage, type PickedImage } from "./ImagePicker";
import { mb, ms, Panel, pct, Select, Stat } from "./ui";

type Status =
  | { kind: "idle" }
  | { kind: "busy"; label: string; progress?: number }
  | { kind: "error"; message: string };

/** Detections are decoded at this floor; the slider then filters (same result as NMS at the threshold). */
const CONF_FLOOR = 0.05;

/** Model list only (cheap: one small JSON file). */
export function useManifest() {
  const [manifest, setManifest] = useState<ModelInfo[]>([]);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadManifest()
      .then((m) => setManifest(m.models))
      .catch((e) => setError(String(e)));
  }, []);
  return { manifest, error };
}

/** Model list + inference runtime (starts the worker and loads ONNX Runtime). */
export function useRuntime() {
  const { manifest, error: manifestError } = useManifest();
  const [env, setEnv] = useState<RuntimeEnv | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    runtimeEnv()
      .then(setEnv)
      .catch((e) => setError(String(e)));
  }, []);
  return { env, manifest, error: manifestError ?? error };
}

export function BackendSelect({
  value,
  onChange,
  env,
}: {
  value: BackendChoice;
  onChange: (v: BackendChoice) => void;
  env: RuntimeEnv | null;
}) {
  const { t } = useI18n();
  return (
    <Select
      label={t("Inference engine", "Moteur d'inférence")}
      value={value}
      onChange={onChange}
      testId="backend-select"
      options={[
        { value: "auto", label: t("Auto (WebGPU, else WASM)", "Auto (WebGPU, sinon WASM)") },
        {
          value: "webgpu",
          label: `WebGPU${env && !env.webgpu ? t(" (not available here)", " (indisponible ici)") : ""}`,
        },
        { value: "wasm", label: `WASM (CPU${env ? `, ${env.threads} thread${env.threads > 1 ? "s" : ""}` : ""})` },
      ]}
    />
  );
}

export function Analyzer({ task }: { task: Task }) {
  const { t } = useI18n();
  const { env, manifest, error: initError } = useRuntime();
  const models = useMemo(() => manifest.filter((m) => m.task === task), [manifest, task]);
  const [backend, setBackend] = useState<BackendChoice>("auto");
  const [image, setImage] = useState<PickedImage | null>(null);
  const [results, setResults] = useState<AnalysisResult[]>([]);
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const [confidence, setConfidence] = useState(0.25);
  const [opacity, setOpacity] = useState(0.6);
  const [hover, setHover] = useState<number | null>(null);
  const runId = useRef(0);

  // Start with a sample so the page shows a real result straight away.
  useEffect(() => {
    loadImage(task === "classification" ? "/samples/cat.jpg" : "/samples/street.jpg", task === "classification" ? "cat.jpg" : "street.jpg")
      .then(setImage)
      .catch(() => undefined);
  }, [task]);

  useEffect(() => {
    if (!image || models.length === 0) return;
    const id = ++runId.current;
    (async () => {
      const out: AnalysisResult[] = [];
      try {
        for (const m of models) {
          setStatus({ kind: "busy", label: `${m.name}…` });
          const r = await analyze(m, image.element, backend, { confidence: CONF_FLOOR, iou: 0.7 }, (loaded, total) => {
            if (id !== runId.current) return;
            setStatus(
              loaded < total
                ? { kind: "busy", label: `${t("Downloading", "Téléchargement")} ${m.name} (${mb(total)})`, progress: loaded / total }
                : { kind: "busy", label: `${m.name}…` },
            );
          });
          if (id !== runId.current) return;
          out.push(r);
          setResults([...out]);
        }
        setStatus({ kind: "idle" });
      } catch (e) {
        if (id === runId.current) setStatus({ kind: "error", message: e instanceof Error ? e.message : String(e) });
      }
    })();
  }, [image, models, backend, t]);

  const pick = (img: PickedImage) => {
    if (image?.url.startsWith("blob:")) URL.revokeObjectURL(image.url);
    setResults([]);
    setHover(null);
    setImage(img);
  };

  const primary = results[0];
  const detections = primary?.task === "detection" ? primary.detections.filter((d) => d.score >= confidence) : [];

  const exportJson = () => {
    const payload = {
      tool: "Vision AI Analyzer",
      createdAt: new Date().toISOString(),
      image: { name: image?.name, ...primary?.image },
      environment: { ...env, userAgent: navigator.userAgent },
      settings: task === "detection" ? { confidence, iou: 0.7 } : undefined,
      results: results.map((r) => {
        const m = models.find((x) => x.id === r.modelId);
        const base = { model: r.modelId, sha256: m?.sha256, backend: r.backend, timingsMs: r.timings };
        if (r.task === "detection") return { ...base, detections: r.detections.filter((d) => d.score >= confidence) };
        if (r.task === "classification") return { ...base, top5: r.predictions };
        return { ...base, areas: r.areas, mask: { width: r.mask.width, height: r.mask.height } };
      }),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${task}-${(image?.name ?? "image").replace(/\.[^.]+$/, "")}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_380px]">
      <Panel className="space-y-3">
        <div className="relative overflow-hidden rounded-xl bg-black">
          {image ? (
            <ResultCanvas image={image.element} result={primary} confidence={confidence} hover={hover} opacity={opacity} />
          ) : (
            <div className="flex aspect-video items-center justify-center text-muted">{t("No image yet", "Pas encore d'image")}</div>
          )}
          {status.kind === "busy" && (
            <div className="absolute inset-x-0 bottom-0 flex items-center gap-2 bg-black/70 px-3 py-2 text-sm" data-testid="busy">
              <Loader2 className="size-4 animate-spin text-accent" aria-hidden />
              <span>{status.label}</span>
              {status.progress != null && (
                <span className="ml-auto h-1.5 w-32 overflow-hidden rounded bg-line">
                  <span className="block h-full bg-accent" style={{ width: pct(status.progress, 0) }} />
                </span>
              )}
            </div>
          )}
        </div>
        <p className="text-xs text-muted">
          {t(
            "Real inference on this device. Nothing is sent to a server: the model files are downloaded once, then cached by the browser.",
            "Inférence réelle sur cet appareil. Rien n'est envoyé à un serveur : les modèles sont téléchargés une fois, puis gardés en cache par le navigateur.",
          )}
        </p>
        <ImagePicker onPick={pick} current={image?.name} onError={(message) => setStatus({ kind: "error", message })} />
      </Panel>

      <div className="space-y-4">
        <Panel className="space-y-4">
          <BackendSelect value={backend} onChange={setBackend} env={env} />
          {task === "detection" && (
            <label className="block text-sm">
              <span className="mb-1 flex justify-between text-muted">
                {t("Confidence threshold", "Seuil de confiance")} <span className="num text-text">{confidence.toFixed(2)}</span>
              </span>
              <input
                type="range"
                min={CONF_FLOOR}
                max={0.95}
                step={0.05}
                value={confidence}
                onChange={(e) => setConfidence(Number(e.target.value))}
                className="w-full"
                data-testid="confidence"
              />
            </label>
          )}
          {task === "segmentation" && (
            <label className="block text-sm">
              <span className="mb-1 flex justify-between text-muted">
                {t("Mask opacity", "Opacité du masque")} <span className="num text-text">{pct(opacity, 0)}</span>
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-full"
              />
            </label>
          )}
          {(initError || status.kind === "error") && (
            <p className="rounded-lg bg-warn/10 px-3 py-2 text-sm text-warn" role="alert">
              {initError ?? (status.kind === "error" ? status.message : "")}
            </p>
          )}
        </Panel>

        {primary && (
          <div className="grid grid-cols-2 gap-3">
            {primary.task === "detection" && (
              <Stat label={t("Objects detected", "Objets détectés")} value={detections.length} testId="object-count" />
            )}
            {primary.task === "segmentation" && (
              <Stat
                label={t("Classes found", "Classes trouvées")}
                value={primary.areas.filter((a) => a.class !== 0).length}
                testId="class-count"
              />
            )}
            {primary.task === "classification" && (
              <Stat label={t("Top-1", "Top-1")} value={pct(primary.predictions[0].prob)} hint={primary.predictions[0].label} />
            )}
            <Stat
              label={t("Inference", "Inférence")}
              value={`${ms(primary.timings.inference)} ms`}
              hint={`${primary.backend.toUpperCase()}${primary.timings.load ? ` · ${t("first load", "1er chargement")} ${ms(primary.timings.load)} ms` : ""}`}
              testId="inference-ms"
            />
          </div>
        )}

        {primary?.task === "detection" && (
          <Panel>
            <h3 className="mb-2 text-sm font-medium">{t("Detections", "Détections")}</h3>
            <ul className="max-h-80 space-y-1 overflow-y-auto text-sm" data-testid="detections">
              {detections.map((d, i) => (
                <li
                  key={i}
                  onMouseEnter={() => setHover(i)}
                  onMouseLeave={() => setHover(null)}
                  className="flex items-center gap-2 rounded-md px-2 py-1 hover:bg-panel-2"
                >
                  <span className="size-2.5 rounded-sm" style={{ background: classColor(d.class) }} />
                  <span className="flex-1">{d.label}</span>
                  <span className="num text-muted">{pct(d.score)}</span>
                </li>
              ))}
              {detections.length === 0 && <li className="text-muted">{t("Nothing above the threshold.", "Rien au-dessus du seuil.")}</li>}
            </ul>
          </Panel>
        )}

        {primary?.task === "segmentation" && (
          <Panel>
            <h3 className="mb-2 text-sm font-medium">{t("Area per class", "Surface par classe")}</h3>
            <ul className="space-y-2 text-sm" data-testid="areas">
              {primary.areas.map((a) => (
                <li key={a.class}>
                  <div className="flex justify-between">
                    <span className="flex items-center gap-2">
                      <span
                        className="size-2.5 rounded-sm"
                        style={{ background: a.class === 0 ? "#555" : classColor(a.class) }}
                      />
                      {a.class === 0 ? t("background", "arrière-plan") : a.label}
                    </span>
                    <span className="num text-muted">{a.share < 0.0001 ? "< 0.01%" : pct(a.share, 2)}</span>
                  </div>
                  <div className="mt-1 h-1.5 rounded bg-line">
                    <div
                      className="h-full rounded"
                      style={{ width: pct(a.share), background: a.class === 0 ? "#555" : classColor(a.class) }}
                    />
                  </div>
                </li>
              ))}
            </ul>
          </Panel>
        )}

        {task === "classification" &&
          results.map((r) =>
            r.task === "classification" ? (
              <Panel key={r.modelId}>
                <div className="mb-2 flex items-center justify-between">
                  <h3 className="text-sm font-medium">{models.find((m) => m.id === r.modelId)?.name}</h3>
                  <span className="num text-xs text-muted">
                    {ms(r.timings.inference)} ms · {r.backend.toUpperCase()}
                  </span>
                </div>
                <ol className="space-y-2 text-sm" data-testid={`top5-${r.modelId}`}>
                  {r.predictions.map((p) => (
                    <li key={p.class}>
                      <div className="flex justify-between gap-2">
                        <span className="truncate">{p.label}</span>
                        <span className="num text-muted">{pct(p.prob)}</span>
                      </div>
                      <div className="mt-1 h-1.5 rounded bg-line">
                        <div className="h-full rounded bg-accent" style={{ width: pct(p.prob) }} />
                      </div>
                    </li>
                  ))}
                </ol>
              </Panel>
            ) : null,
          )}

        {results.length > 0 && status.kind === "idle" && (
          <button
            onClick={exportJson}
            className="flex w-full items-center justify-center gap-2 rounded-xl border border-line bg-panel py-2.5 text-sm hover:border-accent"
            data-testid="export-json"
          >
            <Download className="size-4" aria-hidden /> {t("Export results (JSON)", "Exporter les résultats (JSON)")}
          </button>
        )}
        {models.map((m) => (
          <ModelNote key={m.id} model={m} />
        ))}
      </div>
    </div>
  );
}

function ModelNote({ model: m }: { model: ModelInfo }) {
  const { t } = useI18n();
  return (
    <p className="text-xs leading-relaxed text-muted">
      <span className="text-text">{m.name}</span> · {(m.params / 1e6).toFixed(1)}M {t("params", "paramètres")} · {mb(m.sizeBytes)} ·{" "}
      {m.input.width}×{m.input.height} · {m.dataset} · {m.license}
      <br />
      {m.metrics.map((x) => (
        <span key={x.name}>
          {x.name} {x.value} ({x.dataset},{" "}
          <a href={x.source} className="underline" target="_blank" rel="noreferrer">
            {t("documented", "documenté")}
          </a>
          ){" "}
        </span>
      ))}
    </p>
  );
}

function ResultCanvas({
  image,
  result,
  confidence,
  hover,
  opacity,
}: {
  image: HTMLImageElement;
  result?: AnalysisResult;
  confidence: number;
  hover: number | null;
  opacity: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);

  // Segmentation mask as a small RGBA canvas, stretched over the image when drawn.
  const mask = useMemo(() => {
    if (result?.task !== "segmentation") return null;
    const { width, height, data } = result.mask;
    const c = document.createElement("canvas");
    c.width = width;
    c.height = height;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(width, height);
    for (let i = 0; i < data.length; i++) {
      if (data[i] === 0) continue; // background stays transparent
      const [r, g, b] = classRgb(data[i]);
      img.data.set([r, g, b, 255], i * 4);
    }
    ctx.putImageData(img, 0, 0);
    return c;
  }, [result]);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const W = image.naturalWidth;
    const H = image.naturalHeight;
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(image, 0, 0, W, H);
    if (!result || result.image.width !== W || result.image.height !== H) return;

    if (result.task === "segmentation" && mask) {
      ctx.globalAlpha = opacity;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(mask, 0, 0, W, H);
      ctx.globalAlpha = 1;
    }
    if (result.task === "detection") {
      const line = Math.max(2, W / 400);
      const font = Math.max(12, Math.round(W / 55));
      ctx.font = `600 ${font}px ui-sans-serif, system-ui`;
      result.detections
        .filter((d) => d.score >= confidence)
        .forEach((d, i) => {
          const [x1, y1, x2, y2] = d.box;
          const dim = hover != null && hover !== i;
          const color = classColor(d.class, dim ? 0.25 : 1);
          ctx.strokeStyle = color;
          ctx.lineWidth = hover === i ? line * 2 : line;
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
          const text = `${d.label} ${(d.score * 100).toFixed(0)}%`;
          const tw = ctx.measureText(text).width + font * 0.6;
          const ty = y1 - font * 1.3 < 0 ? y1 : y1 - font * 1.3;
          ctx.fillStyle = color;
          ctx.fillRect(x1, ty, tw, font * 1.3);
          ctx.fillStyle = dim ? "#ffffff80" : "#000";
          ctx.fillText(text, x1 + font * 0.3, ty + font * 1.0);
        });
    }
  }, [image, result, confidence, hover, opacity, mask]);

  return <canvas ref={ref} className="block h-auto w-full" data-testid="result-canvas" />;
}
