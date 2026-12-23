"""Central CloudPulse configuration."""

import os
import json

from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = APP_ROOT / "config"


def load_config():

    with (CONFIG_ROOT / "cloudpulse_config.json").open(
        encoding="utf-8"
    ) as f:

        return json.load(f)


def load_sources():

    with (CONFIG_ROOT / "sources.json").open(
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    return data["sources"]


def data_root():

    configured_root = os.environ.get(
        "CLOUDPULSE_DATA_ROOT"
    )

    if configured_root is None:

        configured_root = load_config()["data_root"]

    root = Path(configured_root).expanduser()
    if not root.is_absolute():
        root = APP_ROOT / root
    return root.resolve()


def resolve_data_path(relative_path):

    relative = Path(relative_path)

    if relative.is_absolute():

        raise ValueError("Source path must be relative.")

    root = data_root()

    path = (root / relative).resolve()

    if not path.is_relative_to(root):

        raise ValueError("Source path escapes data root.")

    if not path.is_file():

        raise FileNotFoundError(path)

    return path


def source_path(source_key):

    sources = load_sources()

    if source_key not in sources:

        raise KeyError(source_key)

    return resolve_data_path(
        sources[source_key]["path"]
    )
