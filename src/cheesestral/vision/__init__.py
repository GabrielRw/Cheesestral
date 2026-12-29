"""Optional Pixtral 12B visual rind and aging log inspection."""

from cheesestral.vision.pixtral_addon import (
    CAMERA_MODES,
    CRIDB_ATTRIBUTION,
    RIND_DISCLAIMER,
    analyze_rind_offline_cv,
    get_real_cridb_rind_paths,
    get_sample_rind_paths,
    inspect_rind,
    resolve_provider,
)

__all__ = [
    "CAMERA_MODES",
    "CRIDB_ATTRIBUTION",
    "RIND_DISCLAIMER",
    "analyze_rind_offline_cv",
    "get_real_cridb_rind_paths",
    "get_sample_rind_paths",
    "inspect_rind",
    "resolve_provider",
]
