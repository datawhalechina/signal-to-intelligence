"""Keep guided human observations distinct from blind evaluation and model runs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_guided_review_preserves_scope_and_provenance():
    text = (ROOT / "projects/image_text_retrieval/CAPTION_REVIEW_RESULTS.md").read_text()
    for phrase in ("reviewer_01", "引导式人工复核", "逐项判断前已看过对应原图",
                   "遗漏尚未系统评价", "不汇总“事实正确率”", "未加载或测量新的生成模型",
                   "839f6ffaf50538945ea830da7a94c90a6a907dd3a44173812f418dcde364816c"):
        assert phrase in text
    assert text.count("| 285 ") == 2
    assert text.count("| 785 ") == 2
    assert text.count("| 872 ") == 2


def test_review_result_is_linked_without_claiming_independent_completion():
    folder = ROOT / "projects/image_text_retrieval"
    for name in ("CAPTION_REVIEW.md", "WORKSTATION_INT8.md"):
        text = (folder / name).read_text()
        assert "CAPTION_REVIEW_RESULTS.md" in text
    assert "完全独立的人工复核仍待完成" in (folder / "CAPTION_REVIEW.md").read_text()
