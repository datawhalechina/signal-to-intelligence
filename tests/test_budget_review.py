"""Offline view-layout and anonymous worksheet tests, no weights or downloads."""
import numpy as np
import pytest

from projects.image_text_retrieval.prepare_budget_review import unpack_pixels, render


def pack(frames, patch, merge):
    temporal, c, height, width = frames.shape
    h, w = height//patch, width//patch
    return frames.reshape(1, temporal, c, h//merge, merge, patch, w//merge, merge, patch
        ).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(h*w, c*temporal*patch*patch)


def test_patch_inversion_preserves_channels_positions_and_values():
    image = np.arange(3*8*12).reshape(3, 8, 12)
    frames = np.stack([image, image])
    values = pack(frames, 2, 2)
    np.testing.assert_array_equal(unpack_pixels(values, [1, 4, 6], patch=2), image)


def test_non_static_frames_or_wrong_shape_are_rejected():
    frames = np.zeros((2, 3, 8, 12))
    frames[1] = 1
    with pytest.raises(ValueError):
        unpack_pixels(pack(frames, 2, 2), [1, 4, 6], patch=2)
    with pytest.raises(ValueError):
        unpack_pixels(np.zeros((10, 10)), [1, 4, 6], patch=2)


def test_html_escapes_raw_text_and_does_not_reveal_budget_mapping():
    cases = [dict(case_id="case-001", image="images/case-001.png", text="a <bear> & grass",
                  limit_without_eos=True, budget=1024)]
    page = render(cases)
    assert "&lt;bear&gt; &amp; grass" in page
    assert "1024" not in page and "private_key.json" not in page
    assert "达到新增token上限且无结束标记" in page
    assert "完全盲评" in page
