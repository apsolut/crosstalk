import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";

describe("Voice practitioner clarity, stereo audio deck, and What We Achieved page", () => {
  beforeEach(() => {
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockReturnValue();
    vi.spyOn(HTMLMediaElement.prototype, "load").mockReturnValue();
    vi.stubGlobal("fetch", () => Promise.reject(new TypeError("Failed to fetch")));
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("renders the prominent Before (Naive) vs After (Guarded) selector directly above Play call and switches modes", async () => {
    render(<App />);
    const switcher = await screen.findByTestId("agent-before-after-switch");
    expect(switcher).toHaveTextContent(/Before/i);
    expect(switcher).toHaveTextContent(/Without Guard/i);
    expect(switcher).toHaveTextContent(/After/i);
    expect(switcher).toHaveTextContent(/With Heard Guard/i);

    const naiveBtn = screen.getByRole("button", { name: "Naive" });
    const guardedBtn = screen.getByRole("button", { name: "Guarded" });
    const playBtn = await screen.findByRole("button", { name: "Play call" });

    // Ensure the Before/After selector sits before Play call in DOM order
    expect(
      switcher.compareDocumentPosition(playBtn) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(naiveBtn).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(guardedBtn);
    await waitFor(() => expect(guardedBtn).toHaveAttribute("aria-pressed", "true"));
    expect(screen.getByTestId("call-story-strip")).toHaveTextContent(
      /Aborted staged issue_refund cleanly/i,
    );
  });

  it("explains the Silent Lie when Naive and Guarded speak the same words, interleaves DB rows, and jumps to audible-diff calls", async () => {
    render(<App />);
    const deck = await screen.findByTestId("call-audio-deck");
    expect(deck).toHaveTextContent(/Call Audio · Natural 1\.0× ElevenLabs Conversation/i);
    expect(deck).toHaveTextContent(/The Silent Lie/i);

    const script = within(deck).getByLabelText(/Word-for-word spoken call script/i);
    const speechRows = script.querySelectorAll('[data-turn-kind="speech"]');
    const dbRows = script.querySelectorAll('[data-turn-kind="db"]');
    expect(speechRows).toHaveLength(4);
    expect(dbRows).toHaveLength(1);
    expect(dbRows[0]).toHaveTextContent(/DB COMMITTED issue_refund.*BEFORE CONSENT/i);
    expect(speechRows[3]).toHaveTextContent(/contradicts DB/i);

    const speedBtn = within(deck).getByRole("button", { name: /Playback speed 1x/i });
    fireEvent.click(speedBtn);
    expect(within(deck).getByRole("button", { name: /Playback speed 0.5x/i })).toHaveTextContent(
      "0.5×",
    );

    // Click Late rollback preset -> switches to 2250 ms Guarded where spoken voice itself differs!
    fireEvent.click(within(deck).getByRole("button", { name: /^Late rollback$/i }));
    await waitFor(() =>
      expect(screen.getByTestId("voice-diff-explainer")).toHaveTextContent(
        /Audible voice difference on this call/i,
      ),
    );
    expect(screen.getByTestId("voice-diff-explainer")).toHaveTextContent(
      /The refund had already gone through, so I have reversed it\./i,
    );
  });

  it("opens the What We Achieved engineering page from header or footer and launches a scenario back into the workbench", async () => {
    render(<App />);
    await screen.findByTestId("call-audio-deck");

    fireEvent.click(screen.getByRole("button", { name: /^What We Achieved$/i }));
    const brief = await screen.findByTestId("what-we-achieved-page");
    expect(brief).toHaveTextContent(/Why Production Voice Agents Corrupt Databases/i);
    expect(brief).toHaveTextContent(/36 → 0/);
    expect(brief).toHaveTextContent(/How the “Heard” Two-Phase Playout Gateway Resolves Voice Races/i);

    fireEvent.click(
      within(brief).getAllByRole("button", { name: /Load & Listen/i })[0]!,
    );
    expect(await screen.findByTestId("call-audio-deck")).toBeInTheDocument();
  });
});
