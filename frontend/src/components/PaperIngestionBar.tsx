import { useRef, useState, type FormEvent, type ChangeEvent } from "react";
import { Database, FileUp, Loader2, Plus, RefreshCw } from "lucide-react";
import { ingestArxivIds, ingestPdfFiles } from "../api/client";
import type { HealthResponse, IngestResponse } from "../types/api";

interface PaperIngestionBarProps {
  health: HealthResponse | null;
  healthError: string | null;
  onRefreshHealth: () => Promise<void>;
  onIngested: (response: IngestResponse) => void;
}

export function PaperIngestionBar({
  health,
  healthError,
  onRefreshHealth,
  onIngested,
}: PaperIngestionBarProps) {
  const [arxivInput, setArxivInput] = useState("");
  const [isIngesting, setIsIngesting] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleArxivSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const ids = arxivInput
      .split(/[\s,]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (ids.length === 0) {
      setErrorMessage("Enter one or more comma-separated arXiv IDs (e.g. 1706.03762, 1810.04805).");
      return;
    }

    setIsIngesting(true);
    setErrorMessage(null);
    setStatusMessage(`Fetching and indexing ${ids.length} arXiv paper(s)...`);

    try {
      const result = await ingestArxivIds(ids);
      setArxivInput("");
      setStatusMessage(
        `Indexed ${result.total_chunks_indexed} chunk(s) across ${result.papers.length} paper(s). Total collection chunks: ${result.collection_chunk_count}.`,
      );
      onIngested(result);
    } catch (err) {
      setStatusMessage(null);
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setIsIngesting(false);
    }
  };

  const handleFileSelect = async (e: ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) {
      return;
    }
    const files = Array.from(fileList);
    setIsIngesting(true);
    setErrorMessage(null);
    setStatusMessage(`Parsing and indexing ${files.length} uploaded PDF(s)...`);

    try {
      const result = await ingestPdfFiles(files);
      setStatusMessage(
        `Indexed ${result.total_chunks_indexed} chunk(s) from ${result.papers.length} uploaded PDF(s). Total collection chunks: ${result.collection_chunk_count}.`,
      );
      onIngested(result);
    } catch (err) {
      setStatusMessage(null);
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setIsIngesting(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Paper Ingestion Bar</h2>
          <p className="text-xs text-slate-500">
            Fetch arXiv papers or upload PDFs through Docling + 300–400 token chunking into Qdrant.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium ${
              health
                ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                : "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            {health ? `${health.indexed_chunks} indexed chunks` : "Backend unreachable"}
          </span>

          {health && (
            <span
              className={`rounded-full px-2.5 py-1 font-medium ${
                health.gemini_configured
                  ? "bg-slate-100 text-slate-700"
                  : "bg-amber-50 text-amber-800 ring-1 ring-amber-200"
              }`}
            >
              {health.gemini_configured ? "Gemini API Ready" : "GEMINI_API_KEY missing"}
            </span>
          )}

          <button
            type="button"
            onClick={() => void onRefreshHealth()}
            className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-slate-600 hover:bg-slate-50"
            title="Refresh backend health"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      <form onSubmit={handleArxivSubmit} className="mt-3 flex flex-col gap-2 sm:flex-row">
        <input
          type="text"
          value={arxivInput}
          onChange={(e) => setArxivInput(e.target.value)}
          disabled={isIngesting}
          placeholder="arXiv IDs (comma-separated), e.g. 1706.03762, 1810.04805, 1910.10683"
          className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-slate-500 focus:outline-none disabled:bg-slate-100"
        />

        <div className="flex items-center gap-2">
          <button
            type="submit"
            disabled={isIngesting}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isIngesting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Plus className="h-4 w-4" />}
            Ingest arXiv
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            multiple
            onChange={handleFileSelect}
            className="hidden"
          />
          <button
            type="button"
            disabled={isIngesting}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <FileUp className="h-4 w-4" />
            Upload PDF
          </button>
        </div>
      </form>

      {healthError && (
        <p className="mt-2 rounded-md bg-rose-50 px-3 py-1.5 text-xs text-rose-700">
          Backend health check failed: {healthError}
        </p>
      )}
      {statusMessage && (
        <p className="mt-2 rounded-md bg-emerald-50 px-3 py-1.5 text-xs text-emerald-800">
          {statusMessage}
        </p>
      )}
      {errorMessage && (
        <p className="mt-2 rounded-md bg-rose-50 px-3 py-1.5 text-xs text-rose-700">
          {errorMessage}
        </p>
      )}
    </section>
  );
}

