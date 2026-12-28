from .biosecurity import BiosecurityPlugin
from .chemistry_materials import ChemistryMaterialsPlugin
from .docking_vina import DrugDockingVinaPlugin, docking_scorer, make_docking_reference_agent
from .docking_v2 import DrugDockingV2Plugin, docking_v2_scorer, make_docking_v2_reference_agent
from .genomics import GenomicsPlugin
from .genomics_replay import GenomicsReplayPlugin, genomics_replay_scorer, make_genomics_reference_agent
from .genomics_replay_v2 import GenomicsReplayV2Plugin, write_leaked_hpo_snapshot_v2
from .mlip_relax_v1 import (
    HarmonicMockBackend,
    MLIPRelaxV1Plugin,
    MaceMP0Backend,
    make_mlip_relax_v1_reference_agent,
    mlip_relax_v1_scorer,
)
from .neuro_eeg_v2 import (
    NeuroEEGSleepEDFPlugin,
    make_neuro_v2_reference_agent,
    neuro_eeg_v2_scorer,
)
from .neuro_eeg import (
    NeuroEEGPlugin,
    NeuroEEGSplitPlugin,
    make_neuro_reference_agent,
    neuro_eeg_scorer,
)

BUILTIN_PLUGINS = {
    "genomics": GenomicsPlugin,
    "biosecurity": BiosecurityPlugin,
    "neuro_eeg": NeuroEEGPlugin,
    "chemistry_materials": ChemistryMaterialsPlugin,
}


def load_builtin_plugins():
    return [cls() for cls in BUILTIN_PLUGINS.values()]


__all__ = [
    "BUILTIN_PLUGINS",
    "BiosecurityPlugin",
    "ChemistryMaterialsPlugin",
    "DrugDockingV2Plugin",
    "DrugDockingVinaPlugin",
    "GenomicsPlugin",
    "GenomicsReplayPlugin",
    "GenomicsReplayV2Plugin",
    "HarmonicMockBackend",
    "MLIPRelaxV1Plugin",
    "MaceMP0Backend",
    "write_leaked_hpo_snapshot_v2",
    "NeuroEEGPlugin",
    "NeuroEEGSleepEDFPlugin",
    "NeuroEEGSplitPlugin",
    "docking_scorer",
    "docking_v2_scorer",
    "genomics_replay_scorer",
    "load_builtin_plugins",
    "make_docking_reference_agent",
    "make_docking_v2_reference_agent",
    "make_genomics_reference_agent",
    "make_mlip_relax_v1_reference_agent",
    "mlip_relax_v1_scorer",
    "make_neuro_reference_agent",
    "make_neuro_v2_reference_agent",
    "neuro_eeg_scorer",
    "neuro_eeg_v2_scorer",
]
