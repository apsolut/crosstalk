import { ArrowUpRight, BookOpen, SlidersHorizontal } from "lucide-react";

export type StudioView = "workbench" | "lifecycle" | "brief";

interface StudioFooterProps {
  view: StudioView;
  onChangeView: (next: StudioView) => void;
}

export function StudioFooter({ view, onChangeView }: StudioFooterProps) {
  return (
    <footer className="studio-footer" aria-label="Project summary and links">
      <div className="footer-col">
        <span className="mono-label">Crosstalk · Voice Safety Workbench</span>
        <p>
          Deterministic full-duplex voice race simulator, <strong>Heard</strong> two-phase
          readback-consent tool gateway, and ElevenLabs ConvAI protocol inspector.
        </p>
      </div>

      <div className="footer-col">
        <span className="mono-label">What Was Proven</span>
        <p className="tabular">
          10 formal invariants (INV-01..10) · 11/11 fault mutants killed · Call-end escrow &amp;
          15-min callback grace window · SQLite &amp; PostgreSQL 16 conformance
        </p>
      </div>

      <div className="footer-col footer-actions">
        <button
          type="button"
          className="footer-view-btn"
          onClick={() => onChangeView(view === "workbench" ? "brief" : "workbench")}
        >
          {view === "workbench" ? (
            <>
              <BookOpen size={14} aria-hidden="true" />
              <span>What We Achieved &amp; Architecture</span>
            </>
          ) : (
            <>
              <SlidersHorizontal size={14} aria-hidden="true" />
              <span>Return to Live Workbench</span>
            </>
          )}
        </button>
        <a
          href="https://github.com/apsolut/crosstalk"
          target="_blank"
          rel="noreferrer"
          className="footer-author"
        >
          <span>GitHub · apsolut/crosstalk</span>
          <ArrowUpRight size={13} aria-hidden="true" />
        </a>
        <a
          href="https://aleksandarperisic.com/"
          target="_blank"
          rel="noreferrer"
          className="footer-author"
        >
          <span>Built by Aleksandar Perisic</span>
          <ArrowUpRight size={13} aria-hidden="true" />
        </a>
      </div>
    </footer>
  );
}
