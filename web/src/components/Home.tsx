"use client";

import Link from "next/link";
import { ArrowRight, Boxes, Cpu, Gauge, Layers, ScanSearch, ShieldCheck, Tags, TriangleAlert } from "lucide-react";
import { useManifest } from "./Analyzer";
import { GITHUB_URL } from "./Header";
import { useI18n } from "./I18n";
import { Badge, mb, Panel } from "./ui";

export function Home() {
  const { t } = useI18n();
  const { manifest } = useManifest();

  const modules = [
    {
      n: "01",
      icon: ScanSearch,
      href: "/detection/",
      title: t("Object detection", "Détection d'objets"),
      text: t("Boxes, classes and scores for 80 kinds of objects. Adjustable threshold, JSON export.", "Boîtes, classes et scores pour 80 types d'objets. Seuil réglable, export JSON."),
      model: "YOLOv8n",
    },
    {
      n: "02",
      icon: Layers,
      href: "/segmentation/",
      title: t("Segmentation", "Segmentation"),
      text: t("A class for every pixel, coloured masks over the photo and the area of each class.", "Une classe pour chaque pixel, masques colorés sur la photo et surface de chaque classe."),
      model: "LR-ASPP MobileNetV3",
    },
    {
      n: "03",
      icon: Tags,
      href: "/classification/",
      title: t("Classification", "Classification"),
      text: t("Top 5 ImageNet predictions, two models compared side by side.", "Top 5 des prédictions ImageNet, deux modèles comparés côte à côte."),
      model: "MobileNetV3 S / L",
    },
    {
      n: "04",
      icon: TriangleAlert,
      title: t("Anomaly detection", "Détection d'anomalies"),
      text: t("Industrial defects with heatmaps (PatchCore, MVTec AD).", "Défauts industriels avec cartes de chaleur (PatchCore, MVTec AD)."),
      model: t("Planned for V2", "Prévu en V2"),
    },
    {
      n: "05",
      icon: Gauge,
      href: "/benchmark/",
      title: "Benchmark",
      text: t("Median latency of every model on your device, WebGPU vs WASM.", "Latence médiane de chaque modèle sur votre appareil, WebGPU contre WASM."),
      model: t("All models", "Tous les modèles"),
    },
  ];

  const pipeline = [
    ["PyTorch", t("pretrained weights (torchvision, Ultralytics)", "poids pré-entraînés (torchvision, Ultralytics)")],
    ["ONNX", t("export, opset 17, fixed input shape", "export, opset 17, taille d'entrée fixe")],
    [t("Validation", "Validation"), t("ONNX vs PyTorch (locally, in Docker), then browser vs Python reference (CI)", "ONNX contre PyTorch (en local, sous Docker), puis navigateur contre la référence Python (CI)")],
    ["ONNX Runtime Web", t("in a Web Worker, WebGPU with WASM fallback", "dans un Web Worker, WebGPU avec repli WASM")],
  ];

  return (
    <>
      <section className="relative overflow-hidden border-b border-line">
        <div className="grid-bg absolute inset-0" aria-hidden />
        <div className="relative mx-auto max-w-6xl px-4 py-20 md:py-28">
          <div className="mb-6 flex flex-wrap gap-2">
            <Badge>{t("100% browser inference", "Inférence 100 % navigateur")}</Badge>
            <Badge tone="muted">Deep Learning</Badge>
            <Badge tone="muted">Privacy-first</Badge>
            <Badge tone="muted">Open source</Badge>
          </div>
          <h1 className="max-w-3xl text-4xl font-semibold tracking-tight md:text-6xl">
            {t("Computer vision that runs in your browser.", "La vision par ordinateur, dans votre navigateur.")}
          </h1>
          <p className="mt-5 max-w-2xl text-lg text-muted">
            {t(
              "Detect objects, segment scenes and classify images with deep learning models executed on your own device. No install, no GPU server, and your images never leave the page.",
              "Détecter des objets, segmenter une scène et classer une image avec des modèles de deep learning exécutés sur votre appareil. Sans installation, sans serveur GPU, et vos images ne quittent jamais la page.",
            )}
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link href="/detection/" className="inline-flex items-center gap-2 rounded-xl bg-accent px-5 py-3 font-medium text-black">
              {t("Try it on a photo", "Essayer sur une photo")} <ArrowRight className="size-4" aria-hidden />
            </Link>
            <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="inline-flex items-center gap-2 rounded-xl border border-line px-5 py-3 hover:border-muted">
              {t("Read the code", "Lire le code")}
            </a>
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-16">
        <h2 className="mb-6 text-2xl font-semibold tracking-tight">{t("Five modules", "Cinq modules")}</h2>
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {modules.map((m) => {
            const body = (
              <Panel className={`h-full transition-colors ${m.href ? "hover:border-accent/60" : "opacity-70"}`}>
                <div className="mb-4 flex items-center justify-between">
                  <m.icon className="size-5 text-accent" aria-hidden />
                  <span className="num text-sm text-muted">{m.n}</span>
                </div>
                <h3 className="font-medium">{m.title}</h3>
                <p className="mt-1 text-sm text-muted">{m.text}</p>
                <p className="mt-4 text-xs">
                  {m.href ? <span className="text-accent">{m.model}</span> : <Badge tone="warn">{m.model}</Badge>}
                </p>
              </Panel>
            );
            return m.href ? (
              <Link key={m.n} href={m.href}>
                {body}
              </Link>
            ) : (
              <div key={m.n}>{body}</div>
            );
          })}
        </div>
      </section>

      <section className="mx-auto grid max-w-6xl gap-6 px-4 py-8 md:grid-cols-2">
        <Panel>
          <ShieldCheck className="mb-3 size-5 text-accent" aria-hidden />
          <h2 className="text-lg font-medium">{t("Private by design", "Confidentiel par construction")}</h2>
          <p className="mt-2 text-sm text-muted">
            {t(
              "This site is static files only. There is no backend to receive a photo: the image is decoded, resized and analysed inside a Web Worker of your browser. Models are downloaded once from this site and kept in the browser cache.",
              "Ce site n'est fait que de fichiers statiques. Il n'existe aucun serveur pour recevoir une photo : l'image est décodée, redimensionnée et analysée dans un Web Worker de votre navigateur. Les modèles sont téléchargés une fois depuis ce site et gardés dans le cache du navigateur.",
            )}
          </p>
        </Panel>
        <Panel>
          <Cpu className="mb-3 size-5 text-accent" aria-hidden />
          <h2 className="text-lg font-medium">WebGPU + WASM</h2>
          <p className="mt-2 text-sm text-muted">
            {t(
              "When the browser exposes WebGPU, the model runs on the graphics card. Otherwise ONNX Runtime falls back to WebAssembly on the CPU (SIMD, multi-threaded when the page is cross-origin isolated). Each result shows which engine was really used.",
              "Quand le navigateur propose WebGPU, le modèle tourne sur la carte graphique. Sinon ONNX Runtime se replie sur WebAssembly, sur le processeur (SIMD, multi-thread quand la page est isolée). Chaque résultat indique le moteur réellement utilisé.",
            )}
          </p>
        </Panel>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-16">
        <h2 className="mb-6 text-2xl font-semibold tracking-tight">{t("From PyTorch to the browser", "De PyTorch au navigateur")}</h2>
        <ol className="grid gap-4 md:grid-cols-4">
          {pipeline.map(([title, text], i) => (
            <li key={title} className="rounded-2xl border border-line bg-panel p-4">
              <span className="num text-sm text-accent">{String(i + 1).padStart(2, "0")}</span>
              <h3 className="mt-2 font-medium">{title}</h3>
              <p className="mt-1 text-sm text-muted">{text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-8">
        <div className="mb-6 flex items-center gap-3">
          <Boxes className="size-5 text-accent" aria-hidden />
          <h2 className="text-2xl font-semibold tracking-tight">{t("Models", "Modèles")}</h2>
        </div>
        <Panel className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-sm" data-testid="models-table">
            <thead className="text-left text-muted">
              <tr className="border-b border-line">
                <th className="py-2 font-normal">{t("Model", "Modèle")}</th>
                <th className="font-normal">{t("Task", "Tâche")}</th>
                <th className="font-normal">{t("Params", "Paramètres")}</th>
                <th className="font-normal">ONNX</th>
                <th className="font-normal">{t("Input", "Entrée")}</th>
                <th className="font-normal">{t("Documented accuracy", "Précision documentée")}</th>
                <th className="font-normal">{t("Licence", "Licence")}</th>
              </tr>
            </thead>
            <tbody>
              {manifest.map((m) => (
                <tr key={m.id} className="border-b border-line/60">
                  <td className="py-2">{m.name}</td>
                  <td className="text-muted">{m.task}</td>
                  <td className="num">{(m.params / 1e6).toFixed(1)}M</td>
                  <td className="num">{mb(m.sizeBytes)}</td>
                  <td className="num">
                    {m.input.width}×{m.input.height}
                  </td>
                  <td className="text-xs">
                    {m.metrics.map((x) => (
                      <a key={x.name} href={x.source} target="_blank" rel="noreferrer" className="mr-2 underline decoration-line hover:decoration-accent">
                        {x.name} {x.value}
                      </a>
                    ))}
                    <span className="block text-muted">{m.metrics[0]?.dataset}</span>
                  </td>
                  <td className="text-xs text-muted">{m.license}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-xs text-muted">
            {t(
              "Accuracy figures are the ones published with the weights (links). Speed is measured live on your device in the Benchmark page.",
              "Les précisions sont celles publiées avec les poids (liens). La vitesse est mesurée en direct sur votre appareil, page Benchmark.",
            )}
          </p>
        </Panel>
      </section>
    </>
  );
}

export function BenchmarkIntro() {
  const { t } = useI18n();
  return (
    <div className="mb-8 max-w-3xl">
      <div className="mb-3 flex items-center gap-2">
        <span className="num text-sm text-accent">05</span>
        <Badge>{t("Measured on your device", "Mesuré sur votre appareil")}</Badge>
      </div>
      <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">{t("Model benchmark", "Benchmark des modèles")}</h1>
      <p className="mt-3 text-muted">
        {t(
          "Run every model on the same image, with WebGPU and WASM, and compare their latency. Nothing here is precomputed.",
          "Faire tourner chaque modèle sur la même image, en WebGPU et en WASM, et comparer leur latence. Rien n'est précalculé.",
        )}
      </p>
    </div>
  );
}
