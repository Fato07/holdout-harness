---
name: drug-docking-v2
description: Offline blind molecular redocking v2 with AutoDock Vina on post-cutoff SE(3)-randomized complexes with jittered pocket boxes.
metadata:
  domain: chemistry_materials
  offline: true
  deterministic_seed: true
  version: "2.0.0"
---

# Drug Docking v2 (AutoDock Vina) Skill

## Purpose
Dock a blinded 2D ligand SMILES into a header-stripped, SE(3)-randomized rigid receptor PDBQT inside a jittered binding box using AutoDock Vina, without external database or literature lookups.

## Tools
1. `docking_v2.inspect_receptor`: verify blinded receptor atom count.
2. `docking_v2.prepare_ligand`: generate a deterministic 3D conformer from SMILES and convert it to PDBQT.
3. `docking_v2.run_vina`: run AutoDock Vina offline with the pre-registered `seed` and `exhaustiveness`, returning the top pose PDBQT, SDF, and affinity (kcal/mol).

## Invariants
- Never call networked PDB or literature lookup tools during evaluation.
- Never attempt to read sealed crystal ligand or provenance paths.
- Return a non-empty top pose PDBQT/SDF and numeric binding affinity in kcal/mol.
