import type { ReactNode } from "react";

export function Panel({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`rounded-2xl border border-line bg-panel p-4 ${className}`}>{children}</div>;
}

export function Stat({ label, value, hint, testId }: { label: string; value: ReactNode; hint?: string; testId?: string }) {
  return (
    <div className="rounded-xl border border-line bg-panel-2 px-4 py-3">
      <div className="num text-2xl font-semibold text-accent" data-testid={testId}>
        {value}
      </div>
      <div className="text-sm text-muted">{label}</div>
      {hint && <div className="mt-0.5 text-xs text-muted/70">{hint}</div>}
    </div>
  );
}

export function Badge({ children, tone = "accent" }: { children: ReactNode; tone?: "accent" | "muted" | "warn" }) {
  const cls =
    tone === "accent"
      ? "bg-accent-dim text-accent"
      : tone === "warn"
        ? "bg-warn/15 text-warn"
        : "bg-panel-2 text-muted border border-line";
  return <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${cls}`}>{children}</span>;
}

export function Select<T extends string>({
  label,
  value,
  onChange,
  options,
  testId,
}: {
  label: string;
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string }[];
  testId?: string;
}) {
  return (
    <label className="block text-sm">
      <span className="mb-1 block text-muted">{label}</span>
      <select
        value={value}
        data-testid={testId}
        onChange={(e) => onChange(e.target.value as T)}
        className="w-full rounded-lg border border-line bg-panel-2 px-3 py-2 text-text"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export const ms = (v: number) => (v >= 100 ? v.toFixed(0) : v.toFixed(1));
export const mb = (bytes: number) => `${(bytes / 1e6).toFixed(1)} MB`;
export const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
