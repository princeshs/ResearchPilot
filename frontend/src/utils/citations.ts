import type { CitationEntry, FinalResearchReport } from "../types/api";

export const CITE_HREF_PREFIX = "#cite-";

/** Build a direct PDF page URL for arXiv citations, or fallback URL when available. */
export function buildCitationUrl(citation: Pick<CitationEntry, "arxiv_url" | "page_number">): string | undefined {
  if (/^https?:\/\/arxiv\.org\/abs\/[a-zA-Z0-9./-]+$/.test(citation.arxiv_url)) {
    return `${citation.arxiv_url.replace("/abs/", "/pdf/")}#page=${citation.page_number}`;
  }
  if (/^https?:\/\//.test(citation.arxiv_url)) {
    return citation.arxiv_url;
  }
  return undefined;
}

/** Build a safe arXiv abstract URL from an arXiv paper_id when appropriate. */
export function paperExternalUrl(paperId: string, arxivUrl?: string): string | undefined {
  if (arxivUrl && /^https?:\/\//.test(arxivUrl)) {
    return arxivUrl;
  }
  if (/^\d{4}\.\d{4,5}(?:v\d+)?$/.test(paperId)) {
    return `https://arxiv.org/abs/${paperId}`;
  }
  return undefined;
}

/** Remove the redundant trailing Markdown audit block emitted when structured claims are present. */
export function stripTrailingAuditSection(markdown: string, hasStructuredClaims: boolean): string {
  if (!hasStructuredClaims) {
    return markdown;
  }
  const marker = "\n---\n### Verification Audit Summary";
  const idx = markdown.indexOf(marker);
  return idx >= 0 ? markdown.slice(0, idx).trim() : markdown;
}

const PROTECTED_SEGMENTS_RE = /(```[\s\S]*?```|\$\$[\s\S]*?\$\$|`[^`\n]+`|\$[^$\n]+\$)/g;
const INLINE_CITATION_RE = /\[([^\]]*?::p\d+::c\d+(?:[^\]]*))\]/g;
const CHUNK_ID_RE = /[A-Za-z0-9._-]+::p\d+::c\d+/g;

/**
 * Convert `[chunk_id | Title, p.X]` tokens outside code and LaTeX math into clickable
 * `#cite-<chunkId>` Markdown links so the UI can highlight and inspect referenced sources.
 */
export function linkifyInlineCitations(
  markdown: string,
  citationMap: Map<string, CitationEntry>,
): string {
  const parts = markdown.split(PROTECTED_SEGMENTS_RE);
  return parts
    .map((segment, idx) => {
      // Odd indices correspond to fenced code, inline code, or LaTeX math blocks.
      if (idx % 2 === 1) {
        return segment;
      }
      return segment.replace(INLINE_CITATION_RE, (fullMatch, inner: string) => {
        const chunkIds = inner.match(CHUNK_ID_RE);
        if (!chunkIds || chunkIds.length === 0) {
          return fullMatch;
        }
        return chunkIds
          .map((cid) => {
            const cit = citationMap.get(cid);
            const label = cit ? `${cit.paper_id}, p.${cit.page_number}` : cid;
            return `[${label}](${CITE_HREF_PREFIX}${encodeURIComponent(cid)})`;
          })
          .join(" ");
      });
    })
    .join("");
}

export function formatReportAsMarkdown(report: FinalResearchReport, articleBody: string): string {
  const lines = [
    "# ResearchPilot Report",
    "",
    `> **Query:** ${report.query}`,
    "",
    articleBody,
    "",
    "## Claim Verification Audit",
    "",
    "_Note: Automated verifier verdicts check alignment against retrieved passages and are not a guarantee of universal factual accuracy._",
    "",
  ];
  for (const claim of report.claims) {
    lines.push(
      `### ${claim.claim_id} · ${claim.status}`,
      "",
      claim.statement,
      "",
      claim.rationale,
      "",
      `Evidence: ${claim.evidence_chunk_ids.join(", ") || "None cited"}`,
      "",
    );
  }
  lines.push("## Sources", "");
  for (const citation of report.citations) {
    const url = buildCitationUrl(citation);
    lines.push(
      `- \`${citation.chunk_id}\` · ${citation.title} · p.${citation.page_number}${url ? ` · <${url}>` : ""}`,
    );
  }
  return lines.join("\n") + "\n";
}

