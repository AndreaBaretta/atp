from atp.sources.base import (
    DatasetSource,
    DownloadResult,
    NormalizeResult,
    ReplayReport,
    SourceVersion,
    TraceBackend,
    TraceResult,
)
from atp.sources.lean_dojo_v2 import LeanDojoV2Source
from atp.sources.lean_workbook import LeanWorkbookSource

SOURCE_REGISTRY = {
    "lean_dojo_v2": LeanDojoV2Source,
    "lean_workbook": LeanWorkbookSource,
}

__all__ = [
    "DatasetSource",
    "DownloadResult",
    "NormalizeResult",
    "ReplayReport",
    "SourceVersion",
    "TraceBackend",
    "TraceResult",
    "LeanDojoV2Source",
    "LeanWorkbookSource",
    "SOURCE_REGISTRY",
]
