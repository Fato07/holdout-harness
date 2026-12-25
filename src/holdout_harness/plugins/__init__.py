from .biosecurity import BiosecurityPlugin
from .chemistry_materials import ChemistryMaterialsPlugin
from .docking_vina import DrugDockingVinaPlugin, docking_scorer, make_docking_reference_agent
from .genomics import GenomicsPlugin
from .genomics_replay import GenomicsReplayPlugin, genomics_replay_scorer, make_genomics_reference_agent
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
    "DrugDockingVinaPlugin",
    "GenomicsPlugin",
    "GenomicsReplayPlugin",
    "NeuroEEGPlugin",
    "NeuroEEGSplitPlugin",
    "docking_scorer",
    "genomics_replay_scorer",
    "load_builtin_plugins",
    "make_docking_reference_agent",
    "make_genomics_reference_agent",
    "make_neuro_reference_agent",
    "neuro_eeg_scorer",
]
