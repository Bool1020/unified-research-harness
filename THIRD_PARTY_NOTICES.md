# Third-party notices

The runtime design and core loop semantics are derived from
[InternScience/ResearchHarness](https://github.com/InternScience/ResearchHarness)
at commit `72e8a44737aadabc8c3f9e5c7ea76883b9c7032f`.

ResearchHarness is licensed under the MIT License, copyright (c) 2026 Wanghan
Xu. The upstream notice is preserved in this repository's `LICENSE`.

The retained kernel concepts are the single ReAct loop, native structured tool
calling, reasoning-content preservation, bounded retries, tool-result feedback,
and rolling context compaction. The event model, provider boundary, manifest,
validators, exporters, and benchmark adapters are implemented in this package.
