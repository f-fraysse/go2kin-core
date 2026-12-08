import re

from go2kin_core.pipeline.runner import new_run_id


def test_new_run_id_format():
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}", new_run_id())
