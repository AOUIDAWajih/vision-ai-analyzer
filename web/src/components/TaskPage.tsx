"use client";

import type { Task } from "@/lib/vision/types";
import { Analyzer } from "./Analyzer";
import { useI18n } from "./I18n";
import { Badge } from "./ui";

const COPY: Record<Task, { n: string; title: [string, string]; text: [string, string] }> = {
  detection: {
    n: "01",
    title: ["Object detection", "Détection d'objets"],
    text: [
      "YOLOv8n finds the 80 COCO object categories: bounding boxes, classes and confidence scores. Move the threshold to filter.",
      "YOLOv8n trouve les 80 catégories d'objets de COCO : boîtes, classes et scores de confiance. Le seuil filtre les résultats.",
    ],
  },
  segmentation: {
    n: "02",
    title: ["Image segmentation", "Segmentation d'image"],
    text: [
      "LR-ASPP MobileNetV3 labels every pixel with one of the 20 Pascal VOC classes (plus background), then measures the area of each class.",
      "LR-ASPP MobileNetV3 attribue chaque pixel à l'une des 20 classes Pascal VOC (plus l'arrière-plan), puis mesure la surface de chaque classe.",
    ],
  },
  classification: {
    n: "03",
    title: ["Image classification", "Classification d'image"],
    text: [
      "Two ImageNet classifiers look at the same image: MobileNetV3 Small and Large. Compare their top 5 predictions and their speed.",
      "Deux classifieurs ImageNet regardent la même image : MobileNetV3 Small et Large. Comparez leurs 5 meilleures prédictions et leur vitesse.",
    ],
  },
};

export function TaskPage({ task }: { task: Task }) {
  const { t } = useI18n();
  const c = COPY[task];
  return (
    <div className="mx-auto max-w-6xl px-4 py-10">
      <div className="mb-8 max-w-3xl">
        <div className="mb-3 flex items-center gap-2">
          <span className="num text-sm text-accent">{c.n}</span>
          <Badge>{t("Runs in your browser", "Tourne dans votre navigateur")}</Badge>
        </div>
        <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">{t(...c.title)}</h1>
        <p className="mt-3 text-muted">{t(...c.text)}</p>
      </div>
      <Analyzer task={task} />
    </div>
  );
}
