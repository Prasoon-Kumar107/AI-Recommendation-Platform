
import pytest

from src.text_utils import preprocess_text


@pytest.mark.parametrize(
    "input_text, expected",
    [
        ("Toy Story (1995)", "toy story"),
        ("Spider-Man: No Way Home!", "spiderman no way home"),
        ("  The   Dark Knight  ", "the dark knight"),
        ("PULP FICTION (1994)!!!", "pulp fiction"),
        ("The Lord of the Rings: The Fellowship of the Ring",
         "the lord of the rings the fellowship of the ring"),
        (None, ""),
        (float("nan"), ""),
    ]
)
def test_preprocess_text(input_text, expected):
    assert preprocess_text(input_text) == expected
