"""xmoe_rw -- cross-model self-evolving MoE engine on random-access RW memory.

Phase 1 keeps the *scheduling* core (arena / league / coactivation / coprocessor
/ slot ABI) free of any tensor dependency, so the control plane is importable and
testable on a machine with no GPU and no torch.  The tensor plane
(:mod:`xmoe_rw.interface_lora`, :mod:`xmoe_rw.evolution`) is imported lazily and
is only needed once weights are actually moved or trained.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .coactivation import (
    AnchorFireEvent,
    CoactivationIndex,
    GuestCandidate,
    Hit,
    TensorRecord,
)
from .league import (
    FireLeagueController,
    LeagueCommand,
    LeagueConfig,
    LeagueEntry,
    LicenseError,
    Tier,
    Transition,
)
from .rw_arena import (
    ArenaBackend,
    ArenaError,
    ByteArrayBackend,
    BudgetExceededError,
    CapacityError,
    RwArena,
    SlotRecord,
    StaleGenerationError,
    TieredArena,
    TorchTensorBackend,
    TIER_J2,
    TIER_J3,
    TIER_JFL,
    WriteBudget,
)
from .scheduler import (
    CoprocessorMode,
    J2CoProcessorScheduler,
    JobKind,
    JobRecord,
    JobRequest,
    PromotionRequest,
    SchedulerConfig,
    StepDecision,
    ZeroStallViolationError,
)
from .seed_profile import (
    SEED_PROFILES,
    IngestedModelRecord,
    IfLoraRef,
    NaturalizedSlot,
    PersonalEvolutionState,
    SeedCoreProfile,
    SeedProfileError,
    get_seed_profile,
    list_seed_profiles,
    register_seed_profile,
)
from .slot_abi import (
    CrossModelSlot,
    LayerMap,
    LayerPair,
    MountState,
    SlotKind,
    SlotMetadata,
    SourceFamily,
)

__version__ = "0.1.0"

#: torch-backed names are resolved on first access (see ``__getattr__``).
_LAZY = {
    "BidirectionalInterfaceLoRA": "interface_lora",
    "AnchorLoRAAdapter": "interface_lora",
    "GuestLoRAAdapter": "interface_lora",
    "ZeroInitCrossBridge": "interface_lora",
    "SdxlCondBridge": "interface_lora",
    "IncompatibleInterfaceError": "interface_lora",
    "InterfaceError": "interface_lora",
    "verify_compat": "interface_lora",
    "procrustes_initialize": "interface_lora",
    "ConfidenceGate": "evolution",
    "ExperienceReplay": "evolution",
    "ReplaySample": "evolution",
    "SelfEvolutionTrainer": "evolution",
    "StepReport": "evolution",
    "BridgeAbsorption": "compressor",
    "CompressorError": "compressor",
    "FusionReport": "compressor",
    "FusedExpert": "compressor",
    "FusedExpertCompressor": "compressor",
    "GuestDeltaSet": "compressor",
    "ImportanceError": "compressor",
    "LowRankDelta": "compressor",
    "NeuronImportance": "compressor",
    "SwiGLUExpert": "compressor",
    "WorkspaceBudgetError": "compressor",
}

__all__ = [
    "__version__",
    "AnchorFireEvent",
    "ArenaBackend",
    "ArenaError",
    "ByteArrayBackend",
    "BudgetExceededError",
    "CapacityError",
    "CoactivationIndex",
    "CoprocessorMode",
    "CrossModelSlot",
    "FireLeagueController",
    "GuestCandidate",
    "Hit",
    "IfLoraRef",
    "IngestedModelRecord",
    "J2CoProcessorScheduler",
    "JobKind",
    "JobRecord",
    "JobRequest",
    "LayerMap",
    "LayerPair",
    "LeagueCommand",
    "LeagueConfig",
    "LeagueEntry",
    "LicenseError",
    "MountState",
    "NaturalizedSlot",
    "PersonalEvolutionState",
    "PromotionRequest",
    "RwArena",
    "SEED_PROFILES",
    "SeedCoreProfile",
    "SeedProfileError",
    "SchedulerConfig",
    "SlotKind",
    "SlotMetadata",
    "SlotRecord",
    "SourceFamily",
    "StaleGenerationError",
    "StepDecision",
    "TIER_J2",
    "TIER_J3",
    "TIER_JFL",
    "TensorRecord",
    "Tier",
    "TieredArena",
    "TorchTensorBackend",
    "Transition",
    "WriteBudget",
    "ZeroStallViolationError",
    "get_seed_profile",
    "list_seed_profiles",
    "register_seed_profile",
    # tensor plane (lazy)
    "AnchorLoRAAdapter",
    "BidirectionalInterfaceLoRA",
    "BridgeAbsorption",
    "CompressorError",
    "ConfidenceGate",
    "ExperienceReplay",
    "FusedExpert",
    "FusedExpertCompressor",
    "FusionReport",
    "GuestLoRAAdapter",
    "ImportanceError",
    "IncompatibleInterfaceError",
    "InterfaceError",
    "LowRankDelta",
    "NeuronImportance",
    "ReplaySample",
    "SdxlCondBridge",
    "SelfEvolutionTrainer",
    "StepReport",
    "SwiGLUExpert",
    "ZeroInitCrossBridge",
    "WorkspaceBudgetError",
    "procrustes_initialize",
    "verify_compat",
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'xmoe_rw' has no attribute {name!r}")
    return getattr(import_module(f".{module}", __name__), name)
