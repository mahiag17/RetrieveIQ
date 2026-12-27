export type DocumentStatus = "pending" | "processing" | "completed" | "failed";

export type BadgeTone =
  | DocumentStatus
  | "neutral"
  | "info";

export interface PageMeta {
  title: string;
  description: string;
}
