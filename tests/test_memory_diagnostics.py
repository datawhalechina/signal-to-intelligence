"""Offline memory-accounting tests; never load the BLIP checkpoint."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from projects.image_text_retrieval.memory_diagnostics import (
    parse_smaps, parameter_inventory, summarize_mappings)


def mapping(start, end, path):
    return (f"{start:x}-{end:x} rw-p 00000000 00:00 0 {path}\n"
            "Size: 16 kB\nRss: 8 kB\nPss: 6 kB\nPrivate_Dirty: 2 kB\nAnonymous: 1 kB\n")


def test_smaps_groups_resolved_archive_and_preserves_spaces():
    path = Path("/cache/model weights/blob")
    parsed = parse_smaps(mapping(4096, 8192, str(path)) +
                         mapping(8192, 12288, "/lib/libtorch.so.2") +
                         mapping(12288, 16384, "[heap]") +
                         mapping(16384, 20480, "") +
                         mapping(20480, 24576, "/other/file"))
    groups = summarize_mappings(parsed, path)
    assert groups["model_archive"]["Rss"] == 8192
    assert groups["shared_libraries"]["Anonymous"] == 1024
    assert groups["anonymous_named_or_unnamed"]["Rss"] == 16384
    assert groups["other_files"]["Pss"] == 6144
    assert sum(g["Rss"] for g in groups.values()) == 5 * 8192


@pytest.mark.parametrize("text", ["", "Rss: 8 kB", mapping(4096, 8192, "").replace("kB", "MB"),
                                  mapping(4096, 8192, "").replace("Pss: 6 kB\n", "")])
def test_invalid_smaps_rejected(text):
    with pytest.raises(ValueError):
        parse_smaps(text)


def test_parameter_inventory_deduplicates_without_copying_or_unpacking():
    class Storage:
        def __init__(self, pointer, size):
            self.pointer, self.size = pointer, size

        def data_ptr(self):
            return self.pointer

        def nbytes(self):
            return self.size

    first, second = Storage(4096, 1024), Storage(9000, 512)
    params = [(name, SimpleNamespace(untyped_storage=lambda s=s: s))
              for name, s in [("embedding", first), ("tied", first), ("norm", second)]]
    model = SimpleNamespace(named_parameters=lambda: iter(params))
    result = parameter_inventory(model, parse_smaps(mapping(4096, 8192, "/weights")),
                                 Path("/weights"))
    assert result["unique_storage_bytes"] == 1536
    assert result["archive_mapped_storage_bytes"] == 1024
    assert result["archive_mapped_parameter_names"] == ["embedding", "tied"]


def test_diagnostic_document_keeps_scope_and_links():
    root = Path(__file__).resolve().parents[1]
    project = root / "projects/image_text_retrieval"
    doc = (project / "MEMORY_DIAGNOSTICS.md").read_text()
    assert "95.36 MiB 不是量化模型总大小" in doc
    assert "不替换上一轮性能报告" in doc
    assert "独立人工质量复核未完成" in doc
    assert "MEMORY_DIAGNOSTICS.md" in (project / "README.md").read_text()
    assert "MEMORY_DIAGNOSTICS.md" in (root / "docs/08_llm_engineering/01_quantization_distillation.md").read_text()
