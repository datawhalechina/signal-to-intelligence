"""Check review status, archived identities and the links to the observation record."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "projects/image_text_retrieval"


def test_guided_review_preserves_scope_and_provenance():
    text = (FOLDER / "CAPTION_REVIEW_RESULTS.md").read_text()
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in text.splitlines() if line.strip().startswith("|")]
    header, = (row for row in rows if row[0] == "审阅者")
    reviewer, = (row for row in rows if row[0] == "reviewer_01")
    status = dict(zip(header, reviewer, strict=True))
    assert status["复核方式"] == "引导式"
    assert status["判断前看过原图"] == "是"
    assert status["独立事实复核"] == status["系统遗漏检查"] == "未完成"
    views = [row[0].split() for row in rows if re.match(r"^\d+\s", row[0])]
    assert sorted(views) == sorted([image, view] for image in ("285", "785", "872")
                                   for view in ("原图", "低细节"))
    archive = {row[0].split()[-1]: row[1].strip("`") for row in rows
               if row[0].endswith(".json")}
    assert archive["responses.json"] == "839f6ffaf50538945ea830da7a94c90a6a907dd3a44173812f418dcde364816c"
    protocol = (FOLDER / "CAPTION_REVIEW.md").read_text()
    assert f'`{archive["private_key.json"]}`' in protocol
    assert "](WORKSTATION_INT8.md)" in text


def test_protocol_and_resource_report_link_to_the_review_result():
    for name in ("CAPTION_REVIEW.md", "WORKSTATION_INT8.md"):
        assert "](CAPTION_REVIEW_RESULTS.md)" in (FOLDER / name).read_text(), name
