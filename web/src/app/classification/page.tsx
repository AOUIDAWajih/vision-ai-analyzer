import type { Metadata } from "next";
import { TaskPage } from "@/components/TaskPage";

export const metadata: Metadata = { title: "Classification · Vision AI Analyzer" };

export default function Page() {
  return <TaskPage task="classification" />;
}
