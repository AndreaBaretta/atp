from __future__ import annotations

from atp.core.specs import SearchConfig
from atp.search.archive import ArchiveEntry, TTTDiscoverArchive


class TTTDiscoverSearch:
    """Archive-based start-state reuse inspired by TTT-Discover.

    This helper owns the reusable state archive and the PUCT-style start-state
    prioritization, while leaving the chosen online loss to the adaptation
    layer. That keeps search selection modular and swappable with MCGS or Beam.
    """

    def __init__(self, search_config: SearchConfig, archive: TTTDiscoverArchive) -> None:
        self.search_config = search_config
        self.archive = archive
        self.archive.config.reuse_exploration_c = search_config.puct_c

    def select_start_state(self) -> ArchiveEntry:
        return self.archive.select_start_state()

    def observe_expansion(self, parent_hash: str, children: list[ArchiveEntry]) -> None:
        self.archive.observe_expansion(parent_hash, children)
