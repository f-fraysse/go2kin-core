from go2kin_core.pipeline.config import SECTION_VALIDATORS
from go2kin_core.pipeline.method_parameters import DEFAULTS


def test_every_defaults_section_has_a_validator_and_the_reverse():
    assert set(DEFAULTS) == set(SECTION_VALIDATORS)
