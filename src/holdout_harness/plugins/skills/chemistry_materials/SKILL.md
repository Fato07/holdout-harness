---
name: chem.compute_mass
description: Parse a molecular formula and compute its molar mass.
metadata:
  category: [chemistry_materials]
  tools: [chem.parse_formula, chem.molar_mass]
---

# Molar mass skill

Parse the formula with chem.parse_formula, then compute the molar mass with
chem.molar_mass. Networked lookups such as chem.remote_property_lookup are
blocked while the evaluation runs offline.
