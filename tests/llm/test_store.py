import re
import stat
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, model_validator

from optichat.llm.store import (
    generate_valid_label,
    load_models,
    save_items,
)

KEY = "credentials"
ITEMS = [
    {"label": "Mine", "provider": "OpenAI", "api_key": "sk-1"},
    {"label": "Local", "provider": "Ollama", "api_key": None},
]


class _Credential(BaseModel):
    label: str
    provider: str
    api_key: str | None


class _Inner(BaseModel):
    size: int


class _Item(BaseModel):
    label: str
    inner: _Inner


class _Tagged(BaseModel):
    tags: list[str]


class _Rejected(BaseModel):
    label: str

    @model_validator(mode="after")
    def _reject(self):
        raise ValueError("label is not allowed")


CREDENTIALS = [_Credential(**item) for item in ITEMS]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _raises_exactly(message: str):
    return pytest.raises(ValueError, match=f"^{re.escape(message)}$")


def _raises_starting_with(message: str):
    return pytest.raises(ValueError, match=f"^{re.escape(message)}")


@pytest.fixture
def path(tmp_path: Path) -> Path:
    """The YAML file under test, inside an otherwise empty directory."""
    return tmp_path / "items.yaml"


def test_a_free_label_is_returned_unchanged():
    assert generate_valid_label("Mine", {"Other"}) == "Mine"


def test_a_label_is_stripped_of_surrounding_whitespace():
    assert generate_valid_label("  Mine \n", set()) == "Mine"


def test_a_taken_label_gets_the_first_free_counter_starting_at_two():
    assert generate_valid_label("Mine", {"Mine"}) == "Mine (2)"


def test_the_counter_skips_every_taken_variant():
    taken = {"Mine", "Mine (2)", "Mine (3)"}

    assert generate_valid_label("Mine", taken) == "Mine (4)"


def test_the_counter_fills_the_first_gap():
    assert generate_valid_label("Mine", {"Mine", "Mine (3)"}) == "Mine (2)"


def test_the_label_is_stripped_before_checking_whether_it_is_taken():
    assert generate_valid_label("  Mine  ", {"Mine"}) == "Mine (2)"


def test_a_taken_variant_does_not_affect_a_free_base_label():
    assert generate_valid_label("Mine", {"Mine (2)"}) == "Mine"


def test_the_own_label_does_not_count_as_taken():
    assert generate_valid_label("Mine", {"Mine"}, own_label="Mine") == "Mine"
    taken = {"Mine", "Mine (2)"}
    assert generate_valid_label("Mine", taken, own_label="Mine (2)") == "Mine (2)"


def test_loading_a_missing_file_returns_nothing(tmp_path: Path):
    assert load_models(tmp_path / "missing.yaml", KEY, _Credential) == []


def test_loading_a_directory_raises(tmp_path: Path):
    message = f"{tmp_path} is not a file"

    with _raises_exactly(message):
        load_models(tmp_path, KEY, _Credential)


def test_loading_malformed_yaml_raises(path: Path):
    _write(path, f"{KEY}: [unclosed\n")

    message = f"{path} is not valid YAML: "

    with _raises_starting_with(message):
        load_models(path, KEY, _Credential)


def test_loading_yaml_with_a_python_tag_raises_instead_of_running_it(path: Path):
    _write(path, f"{KEY}: !!python/object/apply:os.getcwd []\n")
    message = f"{path} is not valid YAML: "

    with _raises_starting_with(message):
        load_models(path, KEY, _Credential)


@pytest.mark.parametrize(
    "text",
    ["", "- a\n- b\n", "just a string\n", "42\n", "null\n"],
    ids=["empty", "list", "string", "number", "null"],
)
def test_loading_a_file_whose_top_level_is_not_a_mapping_raises(path: Path, text: str):
    _write(path, text)
    message = f"{path} must contain a mapping"

    with _raises_exactly(message):
        load_models(path, KEY, _Credential)


def test_loading_a_file_without_the_key_raises(path: Path):
    _write(path, "profiles:\n- label: P\n")
    message = f"{path} has no '{KEY}' key"

    with _raises_exactly(message):
        load_models(path, KEY, _Credential)


@pytest.mark.parametrize(
    "value",
    ["a string", "{label: Mine}", "42", "null"],
    ids=["string", "mapping", "number", "null"],
)
def test_loading_a_key_whose_value_is_not_a_list_raises(path: Path, value: str):
    _write(path, f"{KEY}: {value}\n")
    message = f"{path}: '{KEY}' must be a list"

    with _raises_exactly(message):
        load_models(path, KEY, _Credential)


@pytest.mark.parametrize(
    "item",
    ["a string", "42", "[a, b]", "null"],
    ids=["string", "number", "list", "null"],
)
def test_loading_a_list_with_an_item_that_is_not_a_mapping_raises(
    path: Path, item: str
):
    _write(path, f"{KEY}:\n- label: Mine\n- {item}\n")
    message = f"{path}: every item under '{KEY}' must be a mapping"

    with _raises_exactly(message):
        load_models(path, KEY, _Credential)


def test_loading_returns_the_list_stored_under_the_key(path: Path):
    _write(path, yaml.safe_dump({KEY: ITEMS}))

    assert load_models(path, KEY, _Credential) == CREDENTIALS


def test_loading_reads_only_the_requested_key(path: Path):
    other = [{"label": "P", "inner": {"size": 1}}]
    _write(path, yaml.safe_dump({KEY: ITEMS, "profiles": other}))

    assert load_models(path, "profiles", _Item) == [_Item(**other[0])]


def test_loading_an_empty_list_returns_nothing(path: Path):
    _write(path, f"{KEY}: []\n")

    assert load_models(path, KEY, _Credential) == []


def test_saving_writes_only_the_items_under_the_key(path: Path):
    save_items(path, KEY, ITEMS)

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {KEY: ITEMS}


def test_saving_an_empty_list_stores_an_empty_list(path: Path):
    save_items(path, KEY, [])

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {KEY: []}


def test_saving_replaces_the_previous_content(path: Path):
    _write(path, yaml.safe_dump({"old": [{"a": 1}]}))

    save_items(path, KEY, ITEMS)

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {KEY: ITEMS}


def test_a_new_file_is_readable_and_writable_only_by_its_owner(path: Path):
    save_items(path, KEY, ITEMS)

    assert _mode(path) == 0o600


def test_an_existing_file_with_a_wider_mode_ends_up_owner_only(path: Path):
    _write(path, "old: []\n")
    path.chmod(0o644)

    save_items(path, KEY, ITEMS)

    assert _mode(path) == 0o600


def test_saving_leaves_no_temporary_file_behind(path: Path):
    save_items(path, KEY, ITEMS)

    assert list(path.parent.iterdir()) == [path]


def test_a_failed_save_raises_and_keeps_the_previous_file(path: Path):
    previous = yaml.safe_dump({KEY: ITEMS})
    _write(path, previous)

    with pytest.raises(yaml.representer.RepresenterError):
        save_items(path, KEY, [{"label": object()}])

    assert path.read_text(encoding="utf-8") == previous
    assert list(path.parent.iterdir()) == [path]


def test_a_failed_save_does_not_create_the_file(path: Path):
    with pytest.raises(yaml.representer.RepresenterError):
        save_items(path, KEY, [{"label": object()}])

    assert list(path.parent.iterdir()) == []


def test_a_failed_replace_raises_and_leaves_no_temporary_file(path: Path):
    path.mkdir()

    with pytest.raises(IsADirectoryError):
        save_items(path, KEY, ITEMS)

    assert path.is_dir()
    assert list(path.parent.iterdir()) == [path]


def test_saving_into_a_missing_directory_raises(tmp_path: Path):
    path = tmp_path / "missing" / "items.yaml"

    with pytest.raises(FileNotFoundError):
        save_items(path, KEY, ITEMS)

    assert not path.parent.exists()


def test_loading_models_with_an_invalid_item_names_the_file_item_and_fields(
    path: Path,
):
    items = [{"label": "A", "inner": {"size": 1}}, {"inner": {"size": "big"}}]
    _write(path, yaml.safe_dump({KEY: items}))
    message = (
        f"{path}: item 2 under '{KEY}' is invalid: label: Field required; "
        "inner.size: Input should be a valid integer, unable to parse string as an "
        "integer"
    )

    with _raises_exactly(message):
        load_models(path, KEY, _Item)


def test_loading_models_with_an_item_rejected_as_a_whole_names_only_the_reason(
    path: Path,
):
    _write(path, f"{KEY}:\n- label: Mine\n")
    message = (
        f"{path}: item 1 under '{KEY}' is invalid: Value error, label is not allowed"
    )

    with _raises_exactly(message):
        load_models(path, KEY, _Rejected)


def test_loading_models_with_an_invalid_list_element_names_its_position(
    path: Path,
):
    _write(path, f"{KEY}:\n- tags: [a, {{x: 1}}]\n")
    message = (
        f"{path}: item 1 under '{KEY}' is invalid: "
        "tags.1: Input should be a valid string"
    )

    with _raises_exactly(message):
        load_models(path, KEY, _Tagged)
