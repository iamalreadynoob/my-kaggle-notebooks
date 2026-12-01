"""Create a new notebook folder from a Kaggle dataset URL.

Run it from anywhere inside the repository:

    uv run scripts/init_notebook.py

Steps:
    1. Ask for the Kaggle dataset URL and read the dataset's metadata.
    2. Create notebooks/<dataset-slug>/ (ask what to do if it already exists).
    3. Download the dataset into notebooks/<dataset-slug>/data/.
    4. Fill notebook_card.yaml from templates/notebook_card.yaml.
    5. Ask for the task, tags and modules to import.
    6. Create main.ipynb with an introduction and an initialization section.

The Kaggle API needs a token: put KAGGLE_API_TOKEN=... in the repository's .env
file, export it in your shell, or save it to ~/.kaggle/access_token.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import io
import json
import platform
import re
import shutil
import sys
import tempfile
import uuid
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import questionary
from questionary import Choice
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.scalarstring import DoubleQuotedScalarString

if TYPE_CHECKING:
    from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT / "notebooks"
TEMPLATE_PATH = ROOT / "templates" / "notebook_card.yaml"
CARD_NAME = "notebook_card.yaml"
NOTEBOOK_NAME = "main.ipynb"
DATA_DIR_NAME = "data"

# https://www.kaggle.com/datasets/<owner>/<slug>[/anything] or just <owner>/<slug>
DATASET_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?kaggle\.com/datasets/"
    r"(?P<owner>[\w.-]+)/(?P<slug>[\w.-]+)(?:[/?#].*)?$",
)
DATASET_REF_RE = re.compile(r"^(?P<owner>[\w.-]+)/(?P<slug>[\w.-]+)$")

# Task values from the template, with the sentence used in the introduction.
TASKS: dict[str, str] = {
    "classification": (
        "This is a **classification** project: the goal is to predict which "
        "class each sample belongs to."
    ),
    "regression": (
        "This is a **regression** project: the goal is to predict a continuous "
        "numeric value."
    ),
    "clustering": (
        "This is a **clustering** project: the goal is to find groups of "
        "similar samples without using labels."
    ),
    "nlp": (
        "This is a **natural language processing** project: the goal is to "
        "model and understand text data."
    ),
    "computer-vision": (
        "This is a **computer vision** project: the goal is to model and "
        "understand image data."
    ),
    "time-series": (
        "This is a **time series** project: the goal is to model and forecast "
        "values over time."
    ),
    "eda": (
        "This is an **exploratory data analysis**: the goal is to explore and "
        "visualize the data to find patterns and insights."
    ),
    "other": "",
}

# Standard library modules offered in the import picker.
COMMON_STDLIB = [
    "collections",
    "datetime",
    "functools",
    "gc",
    "itertools",
    "json",
    "math",
    "os",
    "pathlib",
    "pickle",
    "random",
    "re",
    "sys",
    "time",
    "warnings",
]

# Modules that are imported with a conventional alias. Others use `import name`.
IMPORT_STATEMENTS: dict[str, str] = {
    "lightgbm": "import lightgbm as lgb",
    "matplotlib": "import matplotlib.pyplot as plt",
    "numpy": "import numpy as np",
    "pandas": "import pandas as pd",
    "plotly": "import plotly.express as px",
    "polars": "import polars as pl",
    "seaborn": "import seaborn as sns",
    "tensorflow": "import tensorflow as tf",
    "xgboost": "import xgboost as xgb",
}

# Installed top-level names that are not useful to import in a notebook.
HIDDEN_MODULES = {
    "google",
    "ipykernel_launcher",
    "jupytext_config",
    "nvidia",
    "pylab",
    "ruff",
}

DATASET_PATH_LINE = 'DATASET_PARENT_PATH: str = "data/"  # Update this on Kaggle'


# --------------------------------------------------------------------------- #
# Kaggle
# --------------------------------------------------------------------------- #


def parse_dataset_url(text: str) -> tuple[str, str] | None:
    """Return (owner, slug) from a Kaggle dataset URL or `owner/slug` ref."""
    text = text.strip()
    match = DATASET_URL_RE.match(text) or DATASET_REF_RE.match(text)
    if match is None:
        return None
    return match["owner"], match["slug"]


def kaggle_api() -> KaggleApi:
    """Return an authenticated Kaggle API client."""
    with contextlib.suppress(ImportError):
        from dotenv import load_dotenv  # installed with kaggle

        load_dotenv(ROOT / ".env")

    # Importing `kaggle` tries to authenticate and prints help when it fails.
    # Silence that; authenticate() below prints the same help.
    with contextlib.redirect_stdout(io.StringIO()):
        from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except SystemExit:
        msg = "Kaggle authentication failed. Add KAGGLE_API_TOKEN to .env."
        raise SystemExit(msg) from None
    return api


def fetch_metadata(api: KaggleApi, ref: str) -> dict[str, Any]:
    """Return the dataset metadata (title, subtitle, keywords, ...)."""
    with tempfile.TemporaryDirectory() as tmp:
        meta_file = api.dataset_metadata(ref, tmp)
        data: dict[str, Any] = json.loads(Path(meta_file).read_text(encoding="utf-8"))
    return data


def flatten_data_dir(data_dir: Path) -> None:
    """Move files up to data_dir when the zip wrapped them in a single folder.

    data/<Dataset Name>/file.csv becomes data/file.csv. Repeats for nested
    wrappers. Datasets with several top-level entries (e.g. train/ and test/)
    are left as they are.
    """
    # macOS zips add a __MACOSX folder of resource forks; it is never data.
    shutil.rmtree(data_dir / "__MACOSX", ignore_errors=True)

    while True:
        entries = list(data_dir.iterdir())
        if len(entries) != 1 or not entries[0].is_dir():
            return
        # Rename first so a child with the same name as the wrapper can move up.
        wrapper = entries[0].rename(data_dir / f".unwrap-{uuid.uuid4().hex}")
        for child in wrapper.iterdir():
            child.rename(data_dir / child.name)
        wrapper.rmdir()


def first_paragraph(text: str) -> str:
    """Return the first non-heading paragraph of a Markdown text."""
    for block in re.split(r"\n\s*\n", text.strip()):
        block = block.strip()
        if block and not block.startswith("#"):
            return " ".join(block.split())
    return ""


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #


def ask_dataset() -> tuple[str, str]:
    """Ask for a Kaggle dataset URL until a valid one is given."""
    url = questionary.text(
        "Kaggle dataset URL:",
        validate=lambda text: (
            parse_dataset_url(text) is not None
            or "Expected https://www.kaggle.com/datasets/<owner>/<dataset>"
        ),
    ).unsafe_ask()
    parsed = parse_dataset_url(url)
    assert parsed is not None  # checked by validate
    return parsed


def choose_folder(slug: str) -> Path | None:
    """Return the folder to create, or None when the user cancels."""
    target = NOTEBOOKS_DIR / slug
    if not target.exists():
        return target

    number = 2
    while (NOTEBOOKS_DIR / f"{slug}-{number}").exists():
        number += 1
    alternative = NOTEBOOKS_DIR / f"{slug}-{number}"

    action = questionary.select(
        f'The name "{slug}" has already been taken. What do you want to do?',
        choices=[
            Choice(f"Create a new folder: {alternative.name}", value="new"),
            Choice(f"Override {slug} (deletes everything in it)", value="override"),
            Choice("Cancel", value="cancel"),
        ],
    ).unsafe_ask()

    if action == "new":
        return alternative
    if action == "override":
        sure = questionary.confirm(
            f"Delete notebooks/{slug} and all its files?",
            default=False,
        ).unsafe_ask()
        if sure:
            shutil.rmtree(target)
            return target
    return None


def ask_task() -> str:
    """Ask for the project's task type."""
    task: str = questionary.select("Task:", choices=list(TASKS)).unsafe_ask()
    return task


def ask_tags(default: list[str]) -> list[str]:
    """Ask for comma-separated tags, prefilled with the dataset's keywords."""
    text: str = questionary.text(
        "Tags (comma separated):",
        default=", ".join(default),
    ).unsafe_ask()
    return [tag.strip() for tag in text.split(",") if tag.strip()]


def installed_modules() -> dict[str, str]:
    """Return {import name: distribution name} for importable installed modules."""
    modules: dict[str, str] = {}
    for name, dists in importlib.metadata.packages_distributions().items():
        if name.startswith("_") or name in HIDDEN_MODULES or not name.isidentifier():
            continue
        if importlib.util.find_spec(name) is None:
            continue
        modules[name] = dists[0]
    return modules


def ask_modules(modules: dict[str, str]) -> list[str]:
    """Ask which modules to import. Returns an empty list when skipped."""
    wants = questionary.confirm(
        "Do you want to choose modules to import now?",
        default=True,
    ).unsafe_ask()
    if not wants:
        return []

    choices = [
        Choice(f"{name}  ({importlib.metadata.version(dist)})", value=name)
        for name, dist in sorted(modules.items(), key=lambda item: item[0].lower())
    ]
    choices += [
        Choice(f"{name}  (stdlib)", value=name)
        for name in COMMON_STDLIB
        if name not in modules
    ]
    selected: list[str] = questionary.checkbox(
        "Modules to import:",
        choices=choices,
        use_search_filter=True,
        use_jk_keys=False,
        instruction="(type to search, <space> to select, <enter> to confirm)",
    ).unsafe_ask()
    return selected


# --------------------------------------------------------------------------- #
# Notebook card
# --------------------------------------------------------------------------- #


def new_yaml() -> YAML:
    """Return a round-trip YAML handler that keeps comments and quotes."""
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.indent(mapping=2, sequence=4, offset=2)
    # Write None as `null` (ruamel writes an empty value by default).
    yaml.representer.add_representer(
        type(None),
        lambda representer, _: representer.represent_scalar(
            "tag:yaml.org,2002:null",
            "null",
        ),
    )
    return yaml


def build_card(
    *,
    title: str,
    description: str,
    owner: str,
    url: str,
) -> CommentedMap:
    """Load the template and fill the fields known before the prompts."""
    card: CommentedMap = new_yaml().load(TEMPLATE_PATH)
    card["title"] = title
    card["description"] = description
    card["status"] = "in-progress"
    card["dataset"]["name"] = title
    card["dataset"]["author"] = owner
    card["dataset"]["url"] = url
    card["versions"]["v1"]["created_at"] = date.today()
    card["versions"]["v1"]["notes"] = "init"
    card["environment"]["v1"]["python"] = DoubleQuotedScalarString(
        platform.python_version(),
    )
    return card


def package_versions(selected: list[str], modules: dict[str, str]) -> CommentedMap:
    """Return {distribution name: "version"} for the selected installed modules."""
    packages = CommentedMap()
    for dist in sorted({modules[name] for name in selected if name in modules}):
        packages[dist] = DoubleQuotedScalarString(importlib.metadata.version(dist))
    return packages


def write_card(card: CommentedMap, path: Path) -> None:
    """Write the card to disk."""
    with path.open("w", encoding="utf-8") as file:
        new_yaml().dump(card, file)


# --------------------------------------------------------------------------- #
# Notebook
# --------------------------------------------------------------------------- #


def import_lines(selected: list[str]) -> list[str]:
    """Return isort-ordered import statements: stdlib first, then third party."""

    def statement(name: str) -> str:
        return IMPORT_STATEMENTS.get(name, f"import {name}")

    def sort_key(name: str) -> tuple[str, str]:
        module = statement(name).split()[1]
        return module.lower(), module

    stdlib = sorted(
        (name for name in selected if name in sys.stdlib_module_names),
        key=sort_key,
    )
    third_party = sorted(
        (name for name in selected if name not in sys.stdlib_module_names),
        key=sort_key,
    )

    lines = [statement(name) for name in stdlib]
    if stdlib and third_party:
        lines.append("")
    lines += [statement(name) for name in third_party]
    return lines


def intro_text(card: CommentedMap) -> str:
    """Return the introduction paragraph built from the card."""
    dataset = card["dataset"]
    paragraphs = [
        f"This notebook works with the [{dataset['name']}]({dataset['url']}) "
        f"dataset by **{dataset['author']}** on Kaggle.",
    ]
    if card["description"]:
        paragraphs.append(str(card["description"]))
    if TASKS.get(card["task"]):
        paragraphs.append(TASKS[card["task"]])
    if card["tags"]:
        paragraphs.append(
            "Topics: " + ", ".join(str(tag) for tag in card["tags"]) + "."
        )
    return "\n\n".join(paragraphs)


def make_cell(cell_type: str, source: str) -> dict[str, Any]:
    """Return a notebook cell (nbformat 4.5)."""
    lines = source.split("\n")
    cell: dict[str, Any] = {
        "cell_type": cell_type,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook(card: CommentedMap, selected: list[str]) -> dict[str, Any]:
    """Return main.ipynb as a dict."""
    imports = import_lines(selected)
    init_source = (
        "\n".join(imports)
        if imports
        else "# Import the modules you need here, e.g.:\n# import pandas as pd"
    )
    cells = [
        make_cell("markdown", "# Introduction"),
        make_cell("markdown", intro_text(card)),
        make_cell("markdown", "# Initialization"),
        make_cell("code", init_source),
        make_cell("code", DATASET_PATH_LINE),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": platform.python_version(),
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(notebook: dict[str, Any], path: Path) -> None:
    """Write the notebook to disk."""
    text = json.dumps(notebook, indent=1, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def create_notebook(api: KaggleApi, folder: Path, meta: dict[str, Any]) -> None:
    """Create the folder contents: data, card and notebook."""
    owner, slug, url = meta["owner"], meta["slug"], meta["url"]

    data_dir = folder / DATA_DIR_NAME
    data_dir.mkdir(parents=True)
    print(f"Downloading {owner}/{slug} into {data_dir.relative_to(ROOT)} ...")
    api.dataset_download_files(
        f"{owner}/{slug}", path=str(data_dir), unzip=True, quiet=False
    )
    flatten_data_dir(data_dir)

    card = build_card(
        title=meta["title"],
        description=meta["description"],
        owner=owner,
        url=url,
    )
    card["task"] = ask_task()
    card["tags"] = ask_tags(meta["keywords"])

    modules = installed_modules()
    selected = ask_modules(modules)
    if selected and (packages := package_versions(selected, modules)):
        card["environment"]["v1"]["packages"] = packages

    write_card(card, folder / CARD_NAME)
    write_notebook(build_notebook(card, selected), folder / NOTEBOOK_NAME)


def main() -> int:
    """Run the interactive notebook setup."""
    try:
        owner, slug = ask_dataset()
        url = f"https://www.kaggle.com/datasets/{owner}/{slug}"

        api = kaggle_api()
        info = fetch_metadata(api, f"{owner}/{slug}")
        meta = {
            "owner": owner,
            "slug": slug,
            "url": url,
            "title": info.get("title") or slug,
            "description": info.get("subtitle")
            or first_paragraph(info.get("description") or ""),
            "keywords": list(info.get("keywords") or []),
        }
        print(f"Dataset: {meta['title']}")

        folder = choose_folder(slug)
        if folder is None:
            print("Cancelled.")
            return 1
    except KeyboardInterrupt:
        print("\nCancelled.")
        return 130

    try:
        create_notebook(api, folder, meta)
    except BaseException as error:
        # Do not leave a half-made folder behind.
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(error, KeyboardInterrupt):
            print(f"\nCancelled. Removed {folder.relative_to(ROOT)}.")
            return 130
        raise

    print(f"\nCreated {folder.relative_to(ROOT)}/")
    print(f"  {DATA_DIR_NAME}/")
    print(f"  {CARD_NAME}")
    print(f"  {NOTEBOOK_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
