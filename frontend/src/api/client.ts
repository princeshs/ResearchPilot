import type {
  FinalResearchReport,
  HealthResponse,
  IngestResponse,
  NodeTransitionEvent,
  ResearchStreamRequest,
} from "../types/api";

const RAW_API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";
export const API_BASE_URL = RAW_API_BASE.trim().replace(/\/+$/, "");

export function apiUrl(path: string): string {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE_URL}${normalizedPath}`;
}

async function extractErrorDetail(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { detail?: string };
    if (data && typeof data.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
  } catch {
    // Fallback to HTTP status text below.
  }
  return `HTTP ${response.status} ${response.statusText || "Request failed"}`;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(apiUrl("/api/health"), { signal });
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response));
  }
  return (await response.json()) as HealthResponse;
}

export async function ingestArxivIds(
  arxivIds: string[],
  forceReparse = false,
): Promise<IngestResponse> {
  const response = await fetch(apiUrl("/api/papers/ingest"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ arxiv_ids: arxivIds, force_reparse: forceReparse }),
  });
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response));
  }
  return (await response.json()) as IngestResponse;
}

export async function ingestPdfFiles(
  files: File[],
  forceReparse = false,
): Promise<IngestResponse> {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  if (forceReparse) {
    formData.append("force_reparse", "true");
  }
  const response = await fetch(apiUrl("/api/papers/ingest"), {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response));
  }
  return (await response.json()) as IngestResponse;
}

export interface StreamHandlers {
  onNodeTransition: (event: NodeTransitionEvent) => void;
  onFinalReport: (report: FinalResearchReport) => void;
  onDone: () => void;
  onError: (message: string) => void;
}

function parseSseFrame(rawFrame: string): { event: string; data: string } | null {
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of rawFrame.split(/\r?\n/)) {
    if (!line || line.startsWith(":")) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trimStart());
    }
  }

  if (dataLines.length === 0) {
    return null;
  }
  return { event: eventName, data: dataLines.join("\n") };
}

export async function streamResearch(
  payload: ResearchStreamRequest,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(apiUrl("/api/research/stream"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    handlers.onError(await extractErrorDetail(response));
    return;
  }

  if (!response.body) {
    handlers.onError("Streaming response body is unavailable in this browser.");
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let completed = false;
  let receivedReport = false;

  const dispatchFrame = (rawFrame: string): void => {
    const parsed = parseSseFrame(rawFrame);
    if (!parsed || completed || signal?.aborted) {
      return;
    }

    try {
      const jsonData = JSON.parse(parsed.data) as Record<string, unknown>;
      if (parsed.event === "node_transition") {
        handlers.onNodeTransition(jsonData as unknown as NodeTransitionEvent);
      } else if (parsed.event === "final_report") {
        handlers.onFinalReport(jsonData as unknown as FinalResearchReport);
        receivedReport = true;
      } else if (parsed.event === "done") {
        completed = true;
        if (receivedReport) {
          handlers.onDone();
        } else {
          handlers.onError("The research stream completed without a report.");
        }
      } else if (parsed.event === "error") {
        const msg =
          typeof jsonData.detail === "string"
            ? jsonData.detail
            : "Workflow failed during streaming.";
        completed = true;
        handlers.onError(msg);
      }
    } catch (err) {
      completed = true;
      handlers.onError(
        `Failed to parse SSE event '${parsed.event}': ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  };

  try {
    while (!completed && !signal?.aborted) {
      const { done, value } = await reader.read();
      if (done) {
        if (buffer.trim() && !completed && !signal?.aborted) {
          dispatchFrame(buffer);
          buffer = "";
        }
        if (!completed && !signal?.aborted) {
          handlers.onError("The connection closed before the research stream completed.");
        }
        return;
      }
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() ?? "";
      for (const frame of frames) {
        dispatchFrame(frame);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
