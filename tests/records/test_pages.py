"""Pages with their data written in."""

import json
import math

import pytest

from air65.records.pages import filled


@pytest.fixture
def template(tmp_path):
    path = tmp_path / "page.html"
    path.write_text("<script>const A = /*A*/ null, B = /*B*/ null;</script>", encoding="utf-8")
    return path


def test_data_goes_where_its_name_is(template):
    assert filled(template, A=[1, None], B={"é": 2}) == (
        '<script>const A = [1,null], B = {"\\u00e9":2};</script>'
    )


def test_text_cannot_end_the_script(template):
    page = filled(template, A="</script><b>", B=0)
    assert page.count("</script>") == 1
    data = page.removeprefix("<script>const A = ").split(", B =")[0]
    assert json.loads(data) == "</script><b>"


def test_what_a_page_could_not_read_is_refused(template):
    with pytest.raises(ValueError, match="JSON"):
        filled(template, A=math.nan)
    with pytest.raises(ValueError, match="one place for C"):
        filled(template, C=1)
