import pathlib
from datetime import date

_DEFAULT_PROMPT_PATH = pathlib.Path(__file__).parent / "system_prompt.md"


def get_prompt_template() -> str:
    return _DEFAULT_PROMPT_PATH.read_text(encoding="utf-8")


def build_system_prompt(engine_name: str) -> str:
    return get_prompt_template().format(
        engine_name=engine_name, today=date.today().strftime("%B %d, %Y")
    )
