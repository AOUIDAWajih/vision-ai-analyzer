"use client";

import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";

export type Lang = "en" | "fr";
interface Ctx {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: (en: string, fr: string) => string;
}

const I18nContext = createContext<Ctx>({ lang: "en", setLang: () => {}, t: (en) => en });

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>("en");

  useEffect(() => {
    const saved = localStorage.getItem("lang");
    const initial: Lang = saved === "fr" || saved === "en" ? saved : navigator.language.startsWith("fr") ? "fr" : "en";
    // eslint-disable-next-line react-hooks/set-state-in-effect -- read once after hydration (static export)
    setLangState(initial);
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  const setLang = useCallback((l: Lang) => {
    localStorage.setItem("lang", l);
    setLangState(l);
  }, []);
  const t = useCallback((en: string, fr: string) => (lang === "fr" ? fr : en), [lang]);

  return <I18nContext.Provider value={{ lang, setLang, t }}>{children}</I18nContext.Provider>;
}

export const useI18n = () => useContext(I18nContext);

/** Inline bilingual text for server-rendered pages. */
export function T({ en, fr }: { en: string; fr: string }) {
  return <>{useI18n().t(en, fr)}</>;
}
