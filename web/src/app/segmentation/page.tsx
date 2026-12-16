import type { Metadata } from "next";
import { TaskPage } from "@/components/TaskPage";

export const metadata: Metadata = { title: "Segmentation · Vision AI Analyzer" };

export default function Page() {
  return <TaskPage task="segmentation" />;
}
