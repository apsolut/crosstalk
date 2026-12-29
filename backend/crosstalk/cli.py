"""Command line: `python -m crosstalk sweep|mutants|shrink|replay`."""

import argparse
import json
from collections.abc import Sequence
from typing import Any

from crosstalk.agents import CHANNEL_PROFILES, simulate_call
from crosstalk.mutants import run_mutant_kill_matrix
from crosstalk.scenarios import get_scenarios
from crosstalk.shrink import shrink_failure, write_call_files
from crosstalk.sweep import run_race_sweep

# Summaries stay ASCII and leave out spoken text: redirected stdout may be cp1252 on Windows.


def _sweep(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    sweep = run_race_sweep(args.scenario, args.agent, channel_profile=args.channel)
    summary = (
        f"{args.scenario}, {args.agent} agent, {args.channel}: {sweep['total_cells']} cells\n"
        f"{sweep['violation_cells']} violation, {sweep['guarded_aborted_cells']} guarded_aborted, "
        f"{sweep['compensated_cells']} compensated, {sweep['clean_cells']} clean"
    )
    return sweep, summary


def _mutants(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    matrix = run_mutant_kill_matrix()
    lines = [
        f"{mutant['mutant_id']} {mutant['expected_invariant']} "
        f"{'killed' if mutant['killed'] else 'SURVIVED'}: {mutant['description']}"
        for mutant in matrix["mutants"]
    ]
    return matrix, "\n".join([*lines, f"{matrix['killed']}/{matrix['total']} mutants killed"])


def _shrink(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    result = shrink_failure(args.scenario, args.seed, args.out_dir)
    summary = "\n".join(
        [
            f"{args.scenario}, seed {args.seed}: {result['invariant_id']}",
            *(
                f"{name}: {call['channel_profile']}, barge-in {call['barge_in_offset_ms']} ms, "
                f"tool latency {call['tool_latency_ms']} ms"
                for name, call in (("original", result["original"]), ("shrunk", result["shrunk"]))
            ),
            f"reproducible: {'yes' if result['reproducible'] else 'no'}",
        ]
    )
    return result, summary


def _replay(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    trace = simulate_call(
        args.scenario,
        args.agent,
        seed=args.seed,
        barge_in_offset_ms=args.barge_in_ms,
        tool_latency_ms=args.tool_latency_ms,
        channel_profile=args.channel,
    )
    if args.out_dir is not None:
        write_call_files(trace, args.out_dir)
    actions = [f"{action.action_id} {action.tool_name} {action.status}" for action in trace.done]
    violations = [
        f"{violation.invariant_id} {violation.severity} at {violation.ts_ms} ms: {violation.title}"
        for violation in trace.violations
    ]
    header = (
        f"{args.scenario}, {args.agent} agent, {args.channel}, seed {args.seed}: "
        f"barge-in {args.barge_in_ms} ms, tool latency {args.tool_latency_ms} ms"
    )
    summary = [header, *(actions or ["no actions"]), *(violations or ["no violations"])]
    return trace.model_dump(mode="json"), "\n".join(summary)


def _not_negative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative: {value}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crosstalk")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    def add(name: str, run: Any, summary: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=summary, description=summary)
        command.set_defaults(run=run)
        command.add_argument("--json", action="store_true", help="print one JSON document")
        return command

    def add_call_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--agent", required=True, choices=("naive", "guarded"))
        command.add_argument("--channel", default="clean", choices=CHANNEL_PROFILES)

    sweep = add("sweep", _sweep, "run the race map of a scenario")
    add("mutants", _mutants, "run the mutants against the invariants")
    shrink = add("shrink", _shrink, "shrink a failing naive call")
    replay = add("replay", _replay, "run one call and print its trace")

    scenario_ids = [scenario.scenario_id for scenario in get_scenarios()]
    for command in (sweep, shrink, replay):
        command.add_argument("--scenario", required=True, choices=scenario_ids)
    add_call_options(sweep)
    add_call_options(replay)
    shrink.add_argument("--seed", required=True, type=_not_negative)
    replay.add_argument("--seed", default=1, type=_not_negative)
    replay.add_argument("--barge-in-ms", required=True, type=_not_negative)
    replay.add_argument("--tool-latency-ms", required=True, type=_not_negative)
    for command in (shrink, replay):
        command.add_argument("--out-dir", help="write trace.json and call.wav here")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    result, summary = args.run(args)
    print(json.dumps(result) if args.json else summary)
