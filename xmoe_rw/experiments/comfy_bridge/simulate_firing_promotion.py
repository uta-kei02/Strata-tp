#!/usr/bin/env python3
"""Firing-coupled promotion demo: Qwen trace -> JFL guests -> J3/J2 -> 5070 modes.

Nothing here touches a GPU.  The anchor firing trace is a scripted stand-in for a
Qwen decode (conversation -> visual/drawing focus -> code focus -> back to chat),
the guests are the JFL warehouse entries we actually intend to hook up, and the
arbitration is the real :class:`~xmoe_rw.scheduler.J2CoProcessorScheduler`.

What the demo shows end to end:

1. ``CoactivationIndex`` turns ``(layer, expert)`` firing into IDF-weighted guest
   scores -- a guest that owns *exclusive* anchor signatures outranks one that only
   shares popular ones.
2. ``FireLeagueController`` climbs those scores through the leagues:
   ``PROMOTE_JFL_TO_J3`` on the association bar, ``PROMOTE_JFL_TO_J2`` on a strong
   enough hit (one-shot jump), ``DEMOTE_TO_J3`` / ``EVICT_TO_JFL`` once the
   conversation moves away and the score decays under the afterglow floor.
3. ``J2CoProcessorScheduler`` follows the promotions: a promoted iterative-gen core
   takes ``DIRECT_MULTIMODAL_GEN`` (and hands the card straight back when done), a
   promoted MoE/Dense slice takes ``CROSS_MOE_EXEC``, and with nothing queued the
   card falls back to ``CO_EVOLVE_IDLE`` background self-evolution inside the idle
   slice -- the anchor stack stays pinned the whole time.

Run it:  python experiments/comfy_bridge/simulate_firing_promotion.py [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from xmoe_rw.coactivation import AnchorFireEvent, CoactivationIndex
from xmoe_rw.league import FireLeagueController, LeagueConfig, Tier
from xmoe_rw.scheduler import (
    GIB,
    CoprocessorMode,
    J2CoProcessorScheduler,
    JobKind,
    JobRequest,
)

# --------------------------------------------------------------------------- fires
#: (layer, expert_id, router_weight) rows for each conversation phase.
CHAT_FIRING: tuple[tuple[int, int, float], ...] = (
    (0, 5, 0.90),
    (1, 7, 0.80),
    (2, 3, 0.75),
    (3, 11, 0.60),
)
VISION_FIRING: tuple[tuple[int, int, float], ...] = (
    (7, 40, 1.00),
    (8, 41, 0.95),
    (9, 12, 0.90),
    (9, 77, 0.85),
)
CODE_FIRING: tuple[tuple[int, int, float], ...] = (
    (11, 200, 1.00),
    (12, 201, 0.90),
    (13, 88, 0.70),
)

KEYS_CHAT = tuple(AnchorFireEvent.key_for(layer, expert) for layer, expert, _ in CHAT_FIRING)
KEYS_VISION = tuple(AnchorFireEvent.key_for(layer, expert) for layer, expert, _ in VISION_FIRING)
KEYS_CODE = tuple(AnchorFireEvent.key_for(layer, expert) for layer, expert, _ in CODE_FIRING)


def _key(layer: int, expert: int) -> str:
    return AnchorFireEvent.key_for(layer, expert)


# ----------------------------------------------------------------------- guests
#: JFL warehouse candidates (sizes are header-measured / slice estimates).
GUEST_SPECS: tuple[dict[str, Any], ...] = (
    {
        "guest_id": "illustrious_core",
        "source_family": "sdxl_core",
        "slot_kind": "iterative_gen",
        "hint": "CLIP-free SDXL UNet+VAE rendering core",
        "bytes_estimate": int(2.10 * GIB),
        "links": {**{key: 1.00 for key in KEYS_VISION}, _key(3, 11): 0.12},
        "job_kind": "gen",
        "reward": 1.6,
    },
    {
        "guest_id": "gpt_oss_experts",
        "source_family": "gpt_oss",
        "slot_kind": "moe_expert",
        "hint": "gpt-oss MoE expert slice (random-access GGUF / safetensors)",
        "bytes_estimate": int(0.14 * GIB),
        "links": {**{key: 1.00 for key in KEYS_CODE}, _key(0, 5): 0.18},
        "job_kind": "cross_moe",
        "reward": 1.2,
    },
    {
        "guest_id": "dense_ffn_jp",
        "source_family": "dense",
        "slot_kind": "dense_ffn",
        "hint": "Japanese-heavy Dense FFN layer from a smaller model",
        "bytes_estimate": int(0.10 * GIB),
        "links": {**{key: 0.55 for key in KEYS_CHAT}, _key(13, 88): 0.10},
        "job_kind": "cross_moe",
        "reward": 0.9,
    },
)

#: conversation script: phase name -> firing trace + how hard the hit pays off
PHASES: tuple[dict[str, Any], ...] = (
    {
        "phase": "chat_jp",
        "label": "conversation warm-up (language experts)",
        "firing": CHAT_FIRING,
        "observations": 1,
        "exec_jobs": True,
    },
    {
        "phase": "visual_focus",
        "label": "user asks for an illustration (visual firing)",
        "firing": VISION_FIRING,
        "observations": 3,
        "exec_jobs": True,
    },
    {
        "phase": "code_focus",
        "label": "user switches to code (expert firing moves)",
        "firing": CODE_FIRING,
        "observations": 2,
        "exec_jobs": True,
    },
    {
        "phase": "chat_resume",
        "label": "back to plain chat (decay, afterglow demotion)",
        "firing": CHAT_FIRING,
        "observations": 1,
        "exec_jobs": False,
        "cooldown_ticks": 6,
    },
)


# ---------------------------------------------------------------------- world
def build_world(
    *,
    vram_bytes: int = 12 * GIB,
    anchor_pinned_bytes: int = int(9.5 * GIB),
    t_j3: float = 1.0,
    t_j2: float = 4.0,
):
    """Fresh index + league + scheduler with the pinned anchor stack."""
    index = CoactivationIndex()
    for spec in GUEST_SPECS:
        index.register_guest(
            spec["guest_id"],
            spec["source_family"],
            spec["slot_kind"],
            (),
            hint=spec["hint"],
            tags=("jfl",),
            bytes_estimate=spec["bytes_estimate"],
        )
        for anchor_key, weight in spec["links"].items():
            index.link(spec["guest_id"], anchor_key, weight=weight)

    league = FireLeagueController(
        LeagueConfig(t_j3=t_j3, t_j2=t_j2),
        anchor_family="qwen",
    )
    league.register_anchor("qwen_anchor", score=8.0)
    for spec in GUEST_SPECS:
        league.register(
            spec["guest_id"],
            spec["source_family"],
            spec["slot_kind"],
            bytes_estimate=spec["bytes_estimate"],
        )

    sched = J2CoProcessorScheduler(vram_bytes=vram_bytes, anchor_pinned_bytes=anchor_pinned_bytes)
    return index, league, sched


def _events(firing: Sequence[tuple[int, int, float]]) -> list[AnchorFireEvent]:
    return [AnchorFireEvent(layer, expert, weight) for layer, expert, weight in firing]


def _job_for(spec: dict[str, Any], seq: int) -> JobRequest:
    kind = JobKind.parse(spec["job_kind"])
    return JobRequest(
        job_id=f"{spec['guest_id']}#{seq}",
        kind=kind,
        payload_bytes=int(spec["bytes_estimate"]),
        write_bytes=int(spec["bytes_estimate"]) if kind is not JobKind.EVOLVE else 0,
        meta={"guest_id": spec["guest_id"], "source_family": spec["source_family"]},
    )


# ------------------------------------------------------------------ simulation
def run_simulation(
    *,
    vram_bytes: int = 12 * GIB,
    anchor_pinned_bytes: int = int(9.5 * GIB),
    j2_swap: bool = True,
    steps_per_phase: int = 4,
    min_hit_score: float = 0.05,
    t_j3: float = 1.0,
    t_j2: float = 4.0,
) -> dict[str, Any]:
    """Drive the four conversation phases; return a machine-readable transcript."""
    index, league, sched = build_world(
        vram_bytes=vram_bytes,
        anchor_pinned_bytes=anchor_pinned_bytes,
        t_j3=t_j3,
        t_j2=t_j2,
    )
    spec_by_id = {spec["guest_id"]: spec for spec in GUEST_SPECS}
    phases: list[dict[str, Any]] = []
    job_seq = 0

    for phase in PHASES:
        events = _events(phase["firing"])
        rows: list[dict[str, Any]] = []
        transitions: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = []

        for _ in range(int(phase["observations"])):
            hits = index.hit_scores(events, limit=len(GUEST_SPECS), min_score=min_hit_score)
            for hit in hits:
                spec = spec_by_id[hit.guest_id]
                before = league.tier_of(hit.guest_id)
                moves = league.observe(hit.guest_id, assoc_score=hit.score)
                for move in moves:
                    transitions.append(move.as_dict())
                if phase["exec_jobs"] and league.tier_of(hit.guest_id) in (Tier.J2, Tier.J3):
                    if not j2_swap and league.tier_of(hit.guest_id) is Tier.J3:
                        rows.append(
                            {
                                "guest_id": hit.guest_id,
                                "hit_score": round(hit.score, 4),
                                "tier_before": before.value,
                                "tier_after": league.tier_of(hit.guest_id).value,
                                "job": None,
                                "note": "j2_swap off: stays in the J3 RAM trial slot",
                            }
                        )
                        continue
                    job_seq += 1
                    sched.submit(_job_for(spec, job_seq))
                    index.reinforce(events, hit.guest_id, spec["reward"])
                    rows.append(
                        {
                            "guest_id": hit.guest_id,
                            "hit_score": round(hit.score, 4),
                            "tier_before": before.value,
                            "tier_after": league.tier_of(hit.guest_id).value,
                            "job": f"{hit.guest_id}#{job_seq}",
                            "note": "",
                        }
                    )

        for _ in range(int(steps_per_phase)):
            decision = sched.step()
            decisions.append(
                {
                    "step": decision.step,
                    "mode": decision.mode.value,
                    "job_id": decision.job_id,
                    "accepted": decision.accepted,
                    "notes": list(decision.notes),
                    "preempted": decision.preempted,
                }
            )
            if decision.job_id and decision.mode is not CoprocessorMode.CO_EVOLVE_IDLE:
                running = sched.current_job
                if running is not None and running.started_step is not None:
                    held = decision.step - int(running.started_step)
                    limit = sched.config.gen_slice_limit if running.request.kind is JobKind.GEN else 1
                    if held >= limit:
                        done = sched.complete(running.request.job_id)
                        decisions.append(
                            {
                                "step": done.step,
                                "mode": done.mode.value,
                                "job_id": None,
                                "accepted": done.accepted,
                                "notes": list(done.notes),
                                "preempted": done.preempted,
                            }
                        )

        if phase.get("cooldown_ticks"):
            for move in league.tick(int(phase["cooldown_ticks"])):
                transitions.append(move.as_dict())

        phases.append(
            {
                "phase": phase["phase"],
                "label": phase["label"],
                "firing": [list(row) for row in phase["firing"]],
                "hits": rows,
                "transitions": transitions,
                "decisions": decisions,
                "tiers_after": {
                    guest: league.tier_of(guest).value for guest in spec_by_id
                },
            }
        )

    final_tiers = {guest: league.tier_of(guest).value for guest in spec_by_id}
    summary = {
        "mode_histogram": sched.mode_histogram(),
        "league": league.stats(),
        "scheduler": sched.stats(),
        "coactivation": index.stats(),
        "guest_scores": {guest: round(league.score_of(guest), 4) for guest in spec_by_id},
        "j2_swap": bool(j2_swap),
        "anchor_pinned_bytes": sched.pinned_bytes,
        "free_bytes": sched.free_bytes(),
    }
    return {
        "phases": phases,
        "final_tiers": final_tiers,
        "promotion_log": [tr.as_dict() for tr in league.promotion_log()],
        "summary": summary,
    }


# ---------------------------------------------------------------------- printing
def _print_report(result: dict[str, Any]) -> None:
    print("xmoe_rw :: firing-coupled promotion simulation (CPU only)")
    print("=" * 78)
    for phase in result["phases"]:
        print(f"\n[{phase['phase']}] {phase['label']}")
        print(f"  firing: {phase['firing']}")
        for row in phase["hits"]:
            print(
                "  hit  {guest:<18} score={score:>7.3f}  {before}->{after}{job}{note}".format(
                    guest=row["guest_id"],
                    score=row["hit_score"],
                    before=row["tier_before"],
                    after=row["tier_after"],
                    job=("" if not row["job"] else f"  job={row['job']}"),
                    note=("" if not row["note"] else f"  ({row['note']})"),
                )
            )
            if row["guest_id"] == phase["hits"][-1]["guest_id"] and False:
                break
        for move in phase["transitions"]:
            print(f"  league {move['command']:<17} {move['from']}->{move['to']:<4} "
                  f"{move['guest_id']:<18} score={move['score']:.3f} ({move['reason']})")
        for decision in phase["decisions"]:
            if decision["mode"] == CoprocessorMode.CO_EVOLVE_IDLE.value and not decision["notes"]:
                continue
            print(f"  5070   step={decision['step']:<3} mode={decision['mode']:<22} "
                  f"job={decision['job_id']} notes={decision['notes']}")

    summary = result["summary"]
    print("\n" + "=" * 78)
    print("final tiers:", result["final_tiers"])
    print("league     :", summary["league"])
    print("scheduler  :", summary["scheduler"])
    print("coactivation:", summary["coactivation"])
    print("mode histogram:", summary["mode_histogram"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="firing-coupled JFL -> J3 -> J2 promotion + 5070 mode demo",
    )
    parser.add_argument("--json", action="store_true", help="emit the transcript as JSON")
    parser.add_argument("--quiet", action="store_true", help="no human-readable report")
    parser.add_argument("--no-j2-swap", action="store_true",
                        help="keep J3 guests out of the 5070 (RAM trial only)")
    parser.add_argument("--steps", type=int, default=4, help="scheduler steps per phase")
    parser.add_argument("--t-j3", type=float, default=1.0, help="JFL -> J3 association bar")
    parser.add_argument("--t-j2", type=float, default=4.0, help="J3 -> J2 / one-shot jump bar")
    args = parser.parse_args(argv)

    result = run_simulation(
        j2_swap=not args.no_j2_swap,
        steps_per_phase=max(1, int(args.steps)),
        t_j3=args.t_j3,
        t_j2=args.t_j2,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    elif not args.quiet:
        _print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
