import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";

describe("Lifecycle & Callback Lab (Call-End Escrow, 10-Min Callback & Human Revoke)", () => {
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

  it("switches to Lifecycle & Callback Lab, compares Before (Naive) vs After (Guarded) on +10m and +14m50s callbacks, and supports 1-click Human Supervisor Revoke", async () => {
    render(<App />);
    await screen.findByTestId("call-audio-deck");

    fireEvent.click(screen.getByRole("button", { name: /Lifecycle & Callback Lab/i }));
    const lab = await screen.findByTestId("lifecycle-callback-lab");

    // Default scenario: Callback 10 min later on Before (Naive) -> violates INV-09
    expect(lab).toHaveTextContent(/Violates INV-09/i);
    expect(lab).toHaveTextContent(/CROSS-CALL AMNESIA/i);

    // Switch to After (Guarded) -> freezes timer & voids dispatch at €0.00
    fireEvent.click(screen.getByRole("button", { name: /After Guarded lifecycle agent/i }));
    await waitFor(() =>
      expect(lab).toHaveTextContent(/Lifecycle safety invariants satisfied/i),
    );
    expect(lab).toHaveTextContent(/TIMER FROZEN & VOIDED/i);

    // Test +14m 50s boundary race preset
    fireEvent.click(within(lab).getByRole("button", { name: /\+14m 50s \(Race!\)/i }));
    expect(lab).toHaveTextContent(/Timer frozen @ 890s/i);

    // Test Scenario 3: Spoofed callback blocked + 1-click Human Supervisor Revoke
    fireEvent.click(
      within(lab).getByRole("button", { name: /Human supervisor revoke vs\. spoofed callback/i }),
    );
    expect(lab).toHaveTextContent(/SPOOF BLOCKED/i);

    fireEvent.click(screen.getByTestId("human-supervisor-revoke-btn"));
    await waitFor(() => expect(lab).toHaveTextContent(/revoked_by_human/i));
    expect(lab).toHaveTextContent(/ops@haper\.de/i);
  });
});
