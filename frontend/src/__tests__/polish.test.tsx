import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { bundledReplays, connectLive, Unreachable, type Bundle } from "../api";
import { ThreeTimeline } from "../components/ThreeTimeline";
import bundleJson from "../data/fallback.json";

const bundle = bundleJson as unknown as Bundle;

describe("Foreman review polish", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("treats plain-text HTTP 403 as an application Error rather than Unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("Forbidden plain text", { status: 403 })),
    );
    const source = connectLive();
    const err = await source.scenarios(new AbortController().signal).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(Error);
    expect(err).not.toBeInstanceOf(Unreachable);
  });

  it("renders post-commit reversal timestamp and exposure bar for compensated actions", () => {
    const replays = bundledReplays(bundle, {
      scenario_id: "haper-refund-bargein",
      channel_profile: "clean",
      barge_in_offset_ms: 2250,
      tool_latency_ms: 150,
      seed: 130,
    });
    expect(replays).not.toBeNull();
    render(<ThreeTimeline trace={replays!.guarded.trace} playheadMs={0} />);
    expect(screen.getByText(/reversed @ 2350 ms/i)).toBeInTheDocument();
    expect(document.querySelector(".action.exposure")).not.toBeNull();
  });
});
