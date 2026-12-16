"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { ScanEye } from "lucide-react";
import { useI18n } from "./I18n";

export const GITHUB_URL = "https://github.com/AOUIDAWajih/vision-ai-analyzer";

export function Header() {
  const { lang, setLang, t } = useI18n();
  const path = usePathname();
  const links = [
    { href: "/detection/", label: t("Detection", "Détection") },
    { href: "/segmentation/", label: t("Segmentation", "Segmentation") },
    { href: "/classification/", label: t("Classification", "Classification") },
    { href: "/benchmark/", label: "Benchmark" },
  ];
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-bg/85 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-6xl items-center gap-6 px-4">
        <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
          <ScanEye className="size-5 text-accent" aria-hidden />
          Vision AI Analyzer
        </Link>
        <nav className="hidden flex-1 items-center gap-1 text-sm md:flex">
          {links.map((l) => (
            <Link
              key={l.href}
              href={l.href}
              className={`rounded-md px-3 py-1.5 transition-colors ${
                path === l.href ? "bg-panel-2 text-text" : "text-muted hover:text-text"
              }`}
            >
              {l.label}
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-3 text-sm">
          <button
            onClick={() => setLang(lang === "en" ? "fr" : "en")}
            className="rounded-md border border-line px-2 py-1 text-xs text-muted hover:text-text"
            aria-label={t("Switch to French", "Passer en anglais")}
          >
            {lang === "en" ? "FR" : "EN"}
          </button>
          <a href={GITHUB_URL} className="text-muted hover:text-text" target="_blank" rel="noreferrer">
            GitHub
          </a>
        </div>
      </div>
      <nav className="flex gap-1 overflow-x-auto border-t border-line px-4 py-1.5 text-sm md:hidden">
        {links.map((l) => (
          <Link
            key={l.href}
            href={l.href}
            className={`shrink-0 rounded-md px-3 py-1 ${path === l.href ? "bg-panel-2" : "text-muted"}`}
          >
            {l.label}
          </Link>
        ))}
      </nav>
    </header>
  );
}

export function Footer() {
  const { t } = useI18n();
  return (
    <footer className="mt-24 border-t border-line">
      <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-8 text-sm text-muted md:flex-row md:justify-between">
        <p>
          {t(
            "Images are processed in your browser and never uploaded.",
            "Les images sont traitées dans votre navigateur et ne sont jamais envoyées.",
          )}
        </p>
        <p>
          Wajih Aouida · AGPL-3.0 ·{" "}
          <a href={GITHUB_URL} className="underline hover:text-text" target="_blank" rel="noreferrer">
            {t("Source code", "Code source")}
          </a>
        </p>
      </div>
    </footer>
  );
}
