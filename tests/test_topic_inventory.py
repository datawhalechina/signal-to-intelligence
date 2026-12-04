"""The maintenance inventory must cover every topic without overstating evidence."""

from collections import Counter
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / 'docs/appendix/topic_review_inventory.md'


def rows():
    return re.findall(r'^\| \[[^]]+\]\(([^)]+/extensions/[^)]+\.md)\) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$',
                      INVENTORY.read_text(encoding='utf-8'), re.MULTILINE)


def test_inventory_covers_each_topic_once():
    actual = {p.resolve() for p in (ROOT / 'docs').glob('*/extensions/*.md')}
    listed = [(INVENTORY.parent / row[0]).resolve() for row in rows()]
    assert set(listed) == actual
    assert all(count == 1 for count in Counter(listed).values())
    assert all(row[1].strip() in {'专项已复核', '局部已检查', '待逐段复核', '兼容导读'} for row in rows())


def test_inventory_evidence_and_followups_are_present():
    for _, status, evidence, followup in rows():
        assert evidence.strip() and followup.strip()
        tests = re.findall(r'`(test_[a-z0-9_]+\.py)`', evidence)
        if status.strip() == '专项已复核':
            assert tests, evidence
        for name in tests:
            assert (ROOT / 'tests' / name).is_file(), name
    text = INVENTORY.read_text(encoding='utf-8')
    assert '项目测试不替代本文审核' in text
    assert '不能代替事实复核' in text
    assert text.count('class="topic-review-table"') == 3
    assert text.count('tabindex="0"') == 3
    css = (ROOT / 'docs/.vitepress/theme/custom.css').read_text(encoding='utf-8')
    assert '.vp-doc .topic-review-table table' in css
    assert 'min-width: 800px' in css


def test_maintenance_links_inventory_and_matches_completed_lora():
    text = (INVENTORY.parent / 'E_construction_history.md').read_text(encoding='utf-8')
    assert '[专题审核清单](topic_review_inventory.md)' in text
    row = next(line for line in text.splitlines() if line.startswith('| C2-6（已完成）'))
    assert '已完成真实 LoRA 更新与独立重载' in row
    assert '任务收益未通过' in row
    assert '真实模型训练与重载尚未实测' not in text
