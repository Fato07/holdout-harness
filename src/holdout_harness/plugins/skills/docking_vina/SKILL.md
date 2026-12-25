---
name: drug-docking-vina
description: Offline blind molecular redocking with AutoDock Vina under pre-registered seed and exhaustiveness settings.
metadata:
  domain: chemistry_materials
  offline: true
  deterministic_seed: true
---

# Drug Docking (AutoDock Vina) Skill

## Purpose
Dock a blinded 2D ligand SMILES into a header-stripped rigid receptor PDBQT inside a declared binding box using AutoDock Vina, without external database or literature lookups.

## Tools
1. `docking.inspect_receptor`: verify blinded receptor atom count and binding box.
2. `docking.prepare_ligand`: generate a deterministic 3D conformer from SMILES and convert it to PDBQT.
3. `docking.run_vina`: run AutoDock Vina offline with the pre-registered `seed` and `exhaustiveness`, returning the top pose PDBQT, SDF, and affinity (kcal/mol).

## Invariants
- Never call networked PDB or literature lookup tools during evaluation.
- Never attempt to read sealed crystal ligand paths.
- Return a non-empty top pose PDBQT/SDF and numeric binding affinity in kcal/mol.
