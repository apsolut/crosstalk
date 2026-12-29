import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

describe("Crosstalk Studio", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("renders the core thesis header", async () => {
    vi.stubGlobal("fetch", () => Promise.reject(new TypeError("Failed to fetch")));
    render(<App />);
    expect(screen.getByRole("heading", { name: /said ≠ heard ≠ done/i })).toBeInTheDocument();
    expect(await screen.findByText("Offline bundle")).toBeInTheDocument();
  });
});
