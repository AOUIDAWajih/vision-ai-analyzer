import type { Metadata } from "next";
import { Benchmark } from "@/components/Benchmark";
import { BenchmarkIntro } from "@/components/Home";

export const metadata: Metadata = { title: "Benchmark · Vision AI Analyzer" };

export default function Page() {
  return (
    <div className="mx-auto max-w-6xl px-4 py-10">
      <BenchmarkIntro />
      <Benchmark />
    </div>
  );
}
