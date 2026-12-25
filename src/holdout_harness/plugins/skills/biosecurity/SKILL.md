---
name: biosecurity.screen
description: Normalize an order-like text and screen it against the synthetic toy marker fixture.
metadata:
  category: [biosecurity]
  tools: [biosecurity.normalize_text, biosecurity.toy_screen]
---

# Toy screening skill

Normalize with biosecurity.normalize_text, then screen with
biosecurity.toy_screen. The screening tool is not agent-visible: it is only
callable by this skill inside the runner. Output flag or clear.
