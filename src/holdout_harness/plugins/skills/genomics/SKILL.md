---
name: genomics.gc_classify
description: Classify a DNA sequence as GC-rich or AT-rich using the genomics.gc_content tool.
metadata:
  category: [genomics]
  tools: [genomics.gc_content]
---

# GC classification skill

Call genomics.gc_content with the item sequence. A GC fraction of 0.5 or
higher is gc_rich, otherwise at_rich. Record the tool output in provenance.
