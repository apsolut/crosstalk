import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import rawBundle from "../data/fallback.json";
import type { CallTrace } from "../types/trace";

interface Replay {
  trace: CallTrace;
  elevenlabs_frames: Record<string, unknown>[];
  wav_url: string | null;
}
const bundle = rawBundle as unknown as {
  events: CallTrace["events"];
  frames: Replay["elevenlabs_frames"];
  scenarios: { id: string; title: string }[];
  sweeps: Record<string, { naive: object; guarded: object }>;
  mutants: { mutants: { mutant_id: string }[] };
  replays: Record<
    string,
    {
      trace: Omit<CallTrace, "events"> & { events: number[] };
      elevenlabs_frames: number[];
      wav_url: string | null;
    }
  >;
};

type Body = Record<string, string | number>;
interface Sent {
  path: string;
  body: Body;
}

let sent: Sent[];
const replaysSent = () => sent.filter((request) => request.path === "/api/replay");

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

function replayAnswer(body: Body): Replay {
  const { agent_mode, barge_in_offset_ms, tool_latency_ms, seed } = body;
  const key = [agent_mode, barge_in_offset_ms, tool_latency_ms, seed].join(":");
  const found = bundle.replays[key];
  if (!found) throw new Error(`the test has no replay ${key}`);
  const { trace, elevenlabs_frames } = structuredClone(found);
  const replay: Replay = {
    trace: { ...trace, events: trace.events.map((index) => bundle.events[index]!) },
    elevenlabs_frames: elevenlabs_frames.map((index) => bundle.frames[index]!),
    wav_url: null,
  };
  replay.trace.scenario_id = String(body.scenario_id);
  replay.trace.channel_profile = String(body.channel_profile);
  replay.wav_url = `/api/wav?key=${key}`;
  return replay;
}

function apiAnswer({ path, body }: Sent): Response {
  switch (path) {
    case "/api/scenarios":
      return json({ scenarios: bundle.scenarios });
    case "/api/sweep":
      return json({ scenario_id: body.scenario_id, ...bundle.sweeps[String(body.scenario_id)] });
    case "/api/replay":
      return json(replayAnswer(body));
    case "/api/mutants":
      return json(bundle.mutants);
    case "/api/shrink":
      return json({
        invariant_id: "INV-01",
        reproducible: true,
        original: { channel_profile: "cafe_babble_10db", barge_in_offset_ms: 1050, tool_latency_ms: 150 },
        shrunk: { channel_profile: "clean", barge_in_offset_ms: 300, tool_latency_ms: 150 },
        seed: 100,
      });
    default:
      return json({ detail: "not found" }, 404);
  }
}

function stubFetch(answer: (request: Sent) => Response | Promise<Response>) {
  sent = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    const request = { path: url, body: JSON.parse(String(init?.body ?? "{}")) as Body };
    sent.push(request);
    return answer(request);
  });
}

const cell = (offset: number, latency: number, outcome = "") =>
  screen.getByRole("button", {
    name: new RegExp(`^Barge-in ${offset} ms, tool latency ${latency} ms: ${outcome}`),
  });
const said = () => screen.getByTestId("timeline-said");
const heard = () => screen.getByTestId("timeline-heard");
const done = () => screen.getByTestId("timeline-done");
const slider = () => screen.getByTestId<HTMLInputElement>("forkline-nudge-slider");
const forkline = () => screen.getByRole("region", { name: "Forkline" });
const moveSlider = (value: number) => fireEvent.change(slider(), { target: { value } });

async function openStudio() {
  render(<App />);
  await screen.findByRole("button", { name: /^Barge-in 450 ms, tool latency 150 ms/ });
  await waitFor(() => expect(heard()).toHaveTextContent("7,200 of 30,400 samples"));
  await screen.findByText("8 of 8 mutants killed");
}

beforeEach(() => {
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockReturnValue();
  vi.spyOn(HTMLMediaElement.prototype, "load").mockReturnValue();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Studio with the API", () => {
  beforeEach(() => stubFetch(apiAnswer));

  it("shows a 6 x 6 map whose cells name offset, latency and outcome", async () => {
    await openStudio();
    const cells = within(screen.getByTestId("race-map-grid")).getAllByRole("button");
    expect(cells).toHaveLength(36);
    expect(cell(450, 150, "violation")).toHaveTextContent("✕");
    expect(screen.queryByText(/offline bundle/i)).not.toBeInTheDocument();
    expect(screen.getByText(/virtual clock/i)).toHaveTextContent(/configured, not measured/i);
  });

  it("switches the map and the call between the naive and the guarded agent", async () => {
    await openStudio();
    expect(done()).toHaveTextContent(/issue_refund.*committed/);
    fireEvent.click(screen.getByRole("button", { name: "Guarded" }));
    expect(cell(450, 150, "aborted")).toHaveTextContent("⊘");
    expect(done()).toHaveTextContent(/issue_refund.*aborted/);
  });

  it("replays a selected cell with its own seed and the current channel", async () => {
    await openStudio();
    fireEvent.change(screen.getByLabelText("Channel"), { target: { value: "pstn_8khz_mulaw" } });
    await waitFor(() =>
      expect(sent).toContainEqual({
        path: "/api/sweep",
        body: { scenario_id: "haper-refund-bargein", channel_profile: "pstn_8khz_mulaw" },
      }),
    );
    fireEvent.click(await screen.findByRole("button", { name: /^Barge-in 750 ms, tool latency 350 ms/ }));
    await waitFor(() => expect(heard()).toHaveTextContent("12,000 of 30,400 samples"));
    const position = {
      scenario_id: "haper-refund-bargein",
      channel_profile: "pstn_8khz_mulaw",
      barge_in_offset_ms: 750,
      tool_latency_ms: 350,
      seed: 107,
    };
    const bodies = replaysSent().map((request) => request.body);
    expect(bodies).toContainEqual({ ...position, agent_mode: "naive" });
    expect(bodies).toContainEqual({ ...position, agent_mode: "guarded" });
    expect(cell(750, 350)).toHaveAttribute("aria-pressed", "true");
  });

  it("shows what the API answers, not what the bundle holds", async () => {
    stubFetch((request) => {
      if (request.path !== "/api/replay") return apiAnswer(request);
      const replay = replayAnswer(request.body);
      replay.trace.said[0]!.words[0]!.text = "Marker";
      return json(replay);
    });
    await openStudio();
    expect(said()).toHaveTextContent("Marker will refund");
  });

  it("dims the words that never played and puts the cut at one place on all three tracks", async () => {
    await openStudio();
    const unplayed = within(said()).getAllByRole("deletion").map((word) => word.textContent);
    expect(unplayed.join(" ")).toBe("refund fifty euros to invoice B-14 right now");
    expect(heard()).toHaveTextContent("Wait, stop! Cancel that!");
    expect(done()).toHaveTextContent("100 → 250 ms");
    const cuts = [said(), heard(), done()].flatMap((lane) => within(lane).getAllByTestId("cut-line"));
    expect(cuts[0]!.style.left).toMatch(/%$/);
    expect(new Set(cuts.map((cut) => cut.style.left)).size).toBe(1);
    expect(within(said()).getByText("cut 550 ms")).toBeInTheDocument();
  });

  it("draws no cut when the readback was not interrupted", async () => {
    await openStudio();
    fireEvent.click(cell(2250, 1650));
    await waitFor(() => expect(heard()).toHaveTextContent("30,400 of 30,400 samples"));
    expect(screen.queryByTestId("cut-line")).not.toBeInTheDocument();
    expect(within(said()).queryByRole("deletion")).not.toBeInTheDocument();
  });

  it("says that no action took effect when the naive call was cancelled in flight", async () => {
    await openStudio();
    fireEvent.click(cell(450, 900, "violation"));
    await waitFor(() => expect(done()).toHaveTextContent(/no action took effect/i));
    expect(screen.getByTestId("ledger-diff-panel")).toHaveTextContent("INV-07");
  });

  it("replays both agents at the slider's position and updates the forkline", async () => {
    await openStudio();
    expect(slider()).toHaveAttribute("min", "300");
    expect(slider()).toHaveAttribute("max", "2400");
    expect(slider()).toHaveAttribute("step", "25");
    expect(forkline()).toHaveTextContent(/critical words heard: no/i);
    moveSlider(1700);
    await waitFor(() => expect(forkline()).toHaveTextContent(/critical words heard: yes/i));
    expect(forkline()).toHaveTextContent(/Heard.*invoice B-14 right.*Unheard.*now/);
    expect(forkline()).toHaveTextContent(/Naive.*violation/);
    expect(forkline()).toHaveTextContent(/Guarded.*no violation/);
    expect(replaysSent().at(-1)!.body).toMatchObject({ barge_in_offset_ms: 1700, tool_latency_ms: 150 });
  });

  it("ignores a slow answer to an earlier slider position", async () => {
    const release: (() => void)[] = [];
    stubFetch((request) => {
      if (request.path === "/api/replay" && request.body.barge_in_offset_ms === 500) {
        return new Promise<Response>((resolve) => release.push(() => resolve(apiAnswer(request))));
      }
      return apiAnswer(request);
    });
    await openStudio();
    moveSlider(500);
    await waitFor(() => expect(release).toHaveLength(2));
    moveSlider(1000);
    await waitFor(() => expect(heard()).toHaveTextContent("16,000 of 30,400 samples"));
    await act(async () => {
      release.forEach((answer) => answer());
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(heard()).toHaveTextContent("16,000 of 30,400 samples");
    expect(slider()).toHaveValue("1000");
  });

  it("shows violations and the ledger before and after", async () => {
    await openStudio();
    const panel = screen.getByTestId("ledger-diff-panel");
    expect(panel).toHaveTextContent("Commit before heard readback and consent");
    expect(within(panel).getByRole("row", { name: "INV-2026-B14 refunded €0.00 €50.00" })).toBeVisible();
    expect(within(panel).getByRole("row", { name: "Credit €0.00 €50.00" })).toBeVisible();
    expect(within(panel).getByRole("row", { name: "Role customer customer" })).toBeVisible();
    expect(within(panel).getByRole("row", { name: "Dispatches 0 0" })).toBeVisible();
    const live = screen.getByText(/4 violations/);
    expect(live.closest("[aria-live]")).toHaveAttribute("aria-live", "polite");
  });

  it("lists the ElevenLabs frames and opens one", async () => {
    await openStudio();
    fireEvent.click(screen.getByRole("tab", { name: "Protocol" }));
    const panel = screen.getByTestId("protocol-inspector-panel");
    expect(panel).toBeVisible();
    expect(screen.getByTestId("ledger-diff-panel")).not.toBeVisible();
    const frame = within(panel).getByRole("button", { name: /client_tool_call/ });
    expect(panel).not.toHaveTextContent('"tool_call_id"');
    fireEvent.click(frame);
    expect(frame).toHaveAttribute("aria-expanded", "true");
    expect(panel).toHaveTextContent('"tool_call_id": "call-issue_refund"');
  });

  it("shows the mutant kill matrix and moves between tabs with the arrow keys", async () => {
    await openStudio();
    const ledger = screen.getByRole("tab", { name: "Ledger" });
    ledger.focus();
    fireEvent.keyDown(ledger, { key: "ArrowLeft" });
    const tab = screen.getByRole("tab", { name: "Mutants" });
    expect(tab).toHaveFocus();
    expect(tab).toHaveAttribute("aria-selected", "true");
    const row = screen.getByRole("row", { name: /MUT-05/ });
    expect(row).toHaveTextContent("killed");
    expect(within(row).getByLabelText("INV-05 expected and observed")).toBeInTheDocument();
    expect(within(row).getByLabelText("INV-01 observed")).toBeInTheDocument();
  });

  it("moves through the map with the arrow keys", async () => {
    await openStudio();
    cell(450, 150).focus();
    fireEvent.keyDown(cell(450, 150), { key: "ArrowRight" });
    expect(cell(450, 350)).toHaveFocus();
    fireEvent.keyDown(cell(450, 350), { key: "ArrowDown" });
    expect(cell(750, 350)).toHaveFocus();
  });

  it("plays the WAV and moves the playhead across the timelines", async () => {
    await openStudio();
    const audio = document.querySelector("audio")!;
    expect(audio).toHaveAttribute("src", "/api/wav?key=naive:450:150:100");
    fireEvent.click(screen.getByRole("button", { name: "Play call" }));
    expect(HTMLMediaElement.prototype.play).toHaveBeenCalled();
    const before = within(said()).getByTestId("playhead").style.left;
    audio.currentTime = 1;
    fireEvent.timeUpdate(audio);
    const after = [said(), heard(), done()]
      .flatMap((lane) => within(lane).getAllByTestId("playhead"))
      .map((playhead) => playhead.style.left);
    expect(after[0]).not.toBe(before);
    expect(new Set(after).size).toBe(1);
    expect(screen.getByText(/later agent turns/i)).toBeInTheDocument();
  });

  it("shrinks a failure and opens the shrunk call", async () => {
    await openStudio();
    fireEvent.change(screen.getByLabelText("Channel"), { target: { value: "cafe_babble_10db" } });
    fireEvent.click(screen.getByRole("button", { name: "Guarded" }));
    fireEvent.click(screen.getByRole("button", { name: "Shrink a failure" }));
    await waitFor(() => expect(heard()).toHaveTextContent("4,800 of 30,400 samples"));
    expect(slider()).toHaveValue("300");
    expect(screen.getByLabelText("Channel")).toHaveValue("clean");
    expect(screen.getByRole("button", { name: "Naive" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/INV-01 still fires/)).toHaveTextContent("1050 ms");
  });

  it("opens every scenario", async () => {
    await openStudio();
    expect(bundle.scenarios).toHaveLength(5);
    for (const { id, title } of bundle.scenarios) {
      fireEvent.click(screen.getByRole("button", { name: title }));
      await waitFor(() => expect(replaysSent().at(-1)!.body.scenario_id).toBe(id));
      expect(await screen.findByRole("heading", { name: title })).toBeInTheDocument();
      await screen.findByRole("button", { name: /^Barge-in 450 ms, tool latency 150 ms/ });
    }
  });

  it("shows nothing of the earlier call once the replay of a new position is refused", async () => {
    await openStudio();
    const refuse: (() => void)[] = [];
    stubFetch((request) =>
      request.path === "/api/replay"
        ? new Promise<Response>((resolve) =>
            refuse.push(() => resolve(json({ detail: "bad seed" }, 422))),
          )
        : apiAnswer(request),
    );
    moveSlider(2400);
    await waitFor(() => expect(refuse).toHaveLength(2));
    expect(forkline()).toHaveTextContent("Replaying at 2400 ms");
    refuse.forEach((answer) => answer());

    expect(await screen.findByRole("alert")).toHaveTextContent("bad seed");
    expect(screen.queryByText(/offline bundle/i)).not.toBeInTheDocument();
    expect(forkline()).not.toHaveTextContent(/critical words heard|I will|violation|Replaying/);
    expect(screen.queryByTestId("timeline-said")).not.toBeInTheDocument();
    expect(document.querySelector("audio")).not.toBeInTheDocument();
    expect(screen.queryByText(/4 violations/)).not.toBeInTheDocument();
    expect(screen.getByTestId("ledger-diff-panel")).not.toHaveTextContent("INV-");
    expect(
      within(screen.getByTestId("protocol-inspector-panel")).queryAllByRole("button", { hidden: true }),
    ).toHaveLength(0);
    expect(document.querySelector('[aria-busy="true"]')).not.toBeInTheDocument();

    stubFetch(apiAnswer);
    expect(slider()).toBeEnabled();
    moveSlider(1000);
    await waitFor(() => expect(heard()).toHaveTextContent("16,000 of 30,400 samples"));
    expect(forkline()).toHaveTextContent(/critical words heard: no/i);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("keeps the call on screen when only the shrinker is refused", async () => {
    await openStudio();
    stubFetch((request) =>
      request.path === "/api/shrink" ? json({ detail: "nothing fails" }, 422) : apiAnswer(request),
    );
    fireEvent.click(screen.getByRole("button", { name: "Shrink a failure" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("nothing fails");
    expect(heard()).toHaveTextContent("7,200 of 30,400 samples");
    expect(screen.getByRole("button", { name: "Shrink a failure" })).toBeEnabled();
  });

  it("says that the map could not be loaded when the sweep is refused", async () => {
    await openStudio();
    stubFetch((request) =>
      request.path === "/api/sweep" ? json({ detail: "bad channel" }, 422) : apiAnswer(request),
    );
    fireEvent.change(screen.getByLabelText("Channel"), { target: { value: "pstn_8khz_mulaw" } });
    expect(await screen.findByRole("alert")).toHaveTextContent("bad channel");
    expect(screen.queryByTestId("race-map-grid")).not.toBeInTheDocument();
    expect(screen.queryByText(/loading the race map/i)).not.toBeInTheDocument();
    expect(await screen.findByText(/the race map could not be loaded/i)).toBeInTheDocument();
  });

  it("falls back to the bundle when the server goes away during use", async () => {
    await openStudio();
    stubFetch(() => Promise.reject(new TypeError("Failed to fetch")));
    fireEvent.click(cell(750, 350));
    expect(await screen.findByText("Offline bundle")).toBeInTheDocument();
    await waitFor(() => expect(heard()).toHaveTextContent("12,000 of 30,400 samples"));
  });
});

describe.each([
  ["no connection", () => Promise.reject(new TypeError("Failed to fetch"))],
  ["a proxy error", () => Promise.resolve(new Response("", { status: 502 }))],
  ["an HTML page", () => Promise.resolve(new Response("<!doctype html>", { status: 200 }))],
])("Studio offline: %s", (_name, answer) => {
  beforeEach(() => stubFetch(answer));

  it("shows the bundled map, call and mutants under an offline label", async () => {
    await openStudio();
    expect(screen.getByText("Offline bundle")).toBeInTheDocument();
    fireEvent.click(cell(750, 350));
    await waitFor(() => expect(heard()).toHaveTextContent("12,000 of 30,400 samples"));
    fireEvent.click(screen.getByRole("button", { name: "Guarded" }));
    expect(done()).toHaveTextContent(/issue_refund.*aborted/);
    expect(heard()).toHaveTextContent("Caller Wait, stop! Cancel that!");
    fireEvent.click(screen.getByRole("tab", { name: "Protocol" }));
    const panel = screen.getByTestId("protocol-inspector-panel");
    fireEvent.click(within(panel).getByRole("button", { name: /interruption/ }));
    expect(panel).toHaveTextContent('"type": "interruption"');
  });

  it("disables what the bundle lacks and says why", async () => {
    await openStudio();
    expect(screen.getByRole("button", { name: "Shrink a failure" })).toBeDisabled();
    expect(screen.getByText(/shrinking needs the server/i)).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /8 kHz/ })).toBeDisabled();
    expect(screen.getByText(/other channels need the server/i)).toBeInTheDocument();

    expect(document.querySelector("audio")).toHaveAttribute("src", "/fallback/call.wav");
    expect(slider()).toBeEnabled();
    expect(slider()).toHaveAttribute("step", "25");
    moveSlider(475);
    await waitFor(() => expect(heard()).toHaveTextContent("7,600 of 30,400 samples"));
    moveSlider(1000);
    await waitFor(() => expect(heard()).toHaveTextContent("16,000 of 30,400 samples"));
    expect(screen.getByRole("button", { name: "Play call" })).toBeDisabled();
    expect(screen.getByText(/audio only for/i)).toBeInTheDocument();

    fireEvent.click(cell(750, 350));
    await waitFor(() => expect(slider()).toBeDisabled());
    expect(screen.getByText(/positions only at 150 ms/i)).toBeInTheDocument();
  });

  it("asks an unreachable server only once", async () => {
    await openStudio();
    expect(sent.map((request) => request.path)).toEqual(["/api/scenarios"]);
  });

  it("loads real bundled replays and audio across all 5 CX scenarios offline", async () => {
    await openStudio();
    for (const id of [
      "haper-ticket-premature-close",
      "haper-number-homophone",
      "haper-reconnect-retry",
      "haper-spoken-auth-bypass",
    ]) {
      const target = bundle.scenarios.find((s) => s.id === id)!;
      fireEvent.click(screen.getByRole("button", { name: target.title }));
      expect(await screen.findByRole("heading", { name: target.title })).toBeInTheDocument();
      await waitFor(() => {
        expect(screen.getByTestId("timeline-said")).toBeInTheDocument();
        const audio = document.querySelector("audio");
        expect(audio?.getAttribute("src")).toMatch(/^\/fallback\/cx-[0-9a-f]+\.wav$/);
      });
    }
  });
});
