"use client";

import { useEffect, useRef, useState } from "react";
import { ImageUp } from "lucide-react";
import { useI18n } from "./I18n";

export interface Sample {
  file: string;
  title: string;
  license: string;
  source: string;
}

export interface PickedImage {
  element: HTMLImageElement;
  name: string;
  url: string;
}

export function loadImage(url: string, name: string): Promise<PickedImage> {
  return new Promise((resolve, reject) => {
    const element = new Image();
    element.onload = () => resolve({ element, name, url });
    element.onerror = () => reject(new Error(`cannot decode ${name}`));
    element.src = url;
  });
}

export function useSamples() {
  const [samples, setSamples] = useState<Sample[]>([]);
  useEffect(() => {
    fetch("/samples/samples.json")
      .then((r) => r.json())
      .then(setSamples)
      .catch(() => setSamples([]));
  }, []);
  return samples;
}

export function ImagePicker({
  onPick,
  current,
  onError,
}: {
  onPick: (img: PickedImage) => void;
  current?: string;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const samples = useSamples();
  const input = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);

  const fromFile = (file?: File | null) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) return onError(t("This file is not an image.", "Ce fichier n'est pas une image."));
    loadImage(URL.createObjectURL(file), file.name).then(onPick, () =>
      onError(t("Your browser cannot read this image format.", "Votre navigateur ne sait pas lire ce format d'image.")),
    );
  };

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const file = [...(e.clipboardData?.files ?? [])].find((f) => f.type.startsWith("image/"));
      if (file) fromFile(file);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  });

  return (
    <div className="space-y-3">
      <button
        type="button"
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          fromFile(e.dataTransfer.files[0]);
        }}
        className={`flex w-full items-center gap-3 rounded-xl border border-dashed px-4 py-3 text-left text-sm transition-colors ${
          drag ? "border-accent bg-accent-dim" : "border-line hover:border-muted"
        }`}
      >
        <ImageUp className="size-5 shrink-0 text-accent" aria-hidden />
        <span>
          <span className="font-medium">{t("Import an image", "Importer une image")}</span>
          <span className="block text-muted">
            {t("Drop, paste or click. It stays on your device.", "Glisser, coller ou cliquer. Elle reste sur votre appareil.")}
          </span>
        </span>
      </button>
      <input
        ref={input}
        type="file"
        accept="image/*"
        className="hidden"
        data-testid="file-input"
        onChange={(e) => fromFile(e.target.files?.[0])}
      />
      {samples.length > 0 && (
        <div>
          <p className="mb-2 text-xs text-muted">{t("Or try a sample (CC0)", "Ou essayer un exemple (CC0)")}</p>
          <div className="grid grid-cols-4 gap-2">
            {samples.map((s) => (
              <button
                key={s.file}
                type="button"
                title={s.title}
                data-testid={`sample-${s.file}`}
                onClick={() => loadImage(`/samples/${s.file}`, s.file).then(onPick, (e) => onError(String(e)))}
                className={`aspect-[4/3] overflow-hidden rounded-lg border ${
                  current === s.file ? "border-accent" : "border-line hover:border-muted"
                }`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={`/samples/${s.file}`} alt={s.title} className="size-full object-cover" />
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
