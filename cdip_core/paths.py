"""
Locations of the data, results and external software used by the CDIP projects.

Each root folder is read, in order of precedence, from:

1. the environment variable ``CDIP_<NAME>`` (e.g. ``CDIP_RESULTS``);
2. a ``cdip_paths.yaml`` file (keys ``<NAME>`` or ``CDIP_<NAME>``): the file named by ``CDIP_PATHS_FILE``,
   otherwise the first one found walking up from the running script's folder, the current folder or the
   cdip_core folder, otherwise ``~/.config/cdip/cdip_paths.yaml``.

Usage:

- Python: ``from cdip_core import paths`` then ``paths.RESULTS + "/Detectron2/results"``
- JSON configs: ``"${CDIP_DATA}/Lucchi++/train"``, expanded by ``paths.load_config`` / ``paths.expand``;
  ``${CDIP_CONFIG_DIR}`` is the folder of the config file itself (``load_config`` only)
- Shell: ``eval "$(python -m cdip_core.paths)"`` exports every configured root as ``CDIP_<NAME>``

See ``cdip_paths.example.yaml`` for a template.
"""
import json
import os
import re
import sys

ROOTS = {
    "DATA": "Datasets (images and annotations)",
    "JPEGAI_DATA": "Datasets encoded with JPEG AI (latent representations and decoded images)",
    "JPEGAI_VM": "JPEG AI reference software (VM)",
    "WORKSPACE": "Working folder with dataset configs, annotations and model configs",
    "RESULTS": "Experiment results, checkpoints and analysis outputs",
    "YOLO_SAM2": "YOLO-SAM2 code folder",
    "DETECTRON2_DIR": "No longer used: cdip-detectron2 must be installed (kept so old cdip_paths.yaml files stay valid)",
    "OPTUNA_DB": "SQLite file used as Optuna storage",
    "PRETRAINED": "Folder with pretrained model weights (e.g. yolov8l.pt)",
    "CACHE": "Cache of memory-mapped training data; put it on a local (non-NFS) disk of each machine",
}
FILE_NAME = "cdip_paths.yaml"

_file_values = None
_file_path = None


def _candidate_files():
    if os.environ.get("CDIP_PATHS_FILE"):
        yield os.environ["CDIP_PATHS_FILE"]
        return
    starts = []
    if sys.argv and sys.argv[0]:
        starts.append(os.path.dirname(os.path.abspath(sys.argv[0])))
    starts.append(os.getcwd())
    starts.append(os.path.dirname(os.path.abspath(__file__)))   # cdip_core inside a cdip checkout
    for start in starts:
        folder = start
        while True:
            yield os.path.join(folder, FILE_NAME)
            parent = os.path.dirname(folder)
            if parent == folder:
                break
            folder = parent
    yield os.path.join(os.path.expanduser("~"), ".config", "cdip", FILE_NAME)


def _load_file():
    global _file_values, _file_path
    if _file_values is None:
        _file_values = {}
        for candidate in _candidate_files():
            if os.path.isfile(candidate):
                import yaml
                with open(candidate) as f:
                    data = yaml.safe_load(f) or {}
                _file_values = {k[len("CDIP_"):] if k.startswith("CDIP_") else k: str(v)
                                for k, v in data.items() if v is not None}
                _file_path = candidate
                break
    return _file_values


def get(name):
    """Return the root folder ``name`` (e.g. ``"RESULTS"``)."""
    if name not in ROOTS:
        raise KeyError(f"Unknown CDIP path '{name}'. Known: {', '.join(ROOTS)}")
    value = os.environ.get(f"CDIP_{name}") or _load_file().get(name)
    if not value:
        where = _file_path or f"a {FILE_NAME} file"
        raise KeyError(f"CDIP path '{name}' ({ROOTS[name]}) is not set. "
                       f"Set the CDIP_{name} environment variable or add '{name}' to {where}.")
    return value


def __getattr__(name):
    if name in ROOTS:
        return get(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def here(file, rel):
    """Path ``rel`` relative to the folder of ``file`` (pass ``__file__``)."""
    path = os.path.join(os.path.dirname(os.path.abspath(file)), rel)
    return os.path.normpath(path) + ("/" if rel.endswith("/") else "")


_PLACEHOLDER = re.compile(r"\$\{CDIP_([A-Z0-9_]+)\}")


def expand(obj, config_dir=None):
    """Replace ``${CDIP_<NAME>}`` placeholders in every string of ``obj`` (dicts and lists are traversed).

    ``${CDIP_CONFIG_DIR}`` is replaced by ``config_dir`` (the folder of the config the values come from).
    """
    if isinstance(obj, str):
        def repl(m):
            if m.group(1) == "CONFIG_DIR":
                if config_dir is None:
                    raise KeyError("${CDIP_CONFIG_DIR} can only be used in configs loaded with load_config")
                return config_dir
            return get(m.group(1))
        return _PLACEHOLDER.sub(repl, obj)
    if isinstance(obj, dict):
        return {k: expand(v, config_dir) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v, config_dir) for v in obj]
    return obj


def load_config(path):
    """Load a JSON config and expand its ``${CDIP_<NAME>}`` and ``${CDIP_CONFIG_DIR}`` placeholders."""
    with open(path) as f:
        return expand(json.load(f), os.path.dirname(os.path.abspath(path)))


def main():
    for name in ROOTS:
        try:
            value = get(name)
        except KeyError:
            continue
        print(f"export CDIP_{name}='{value}'")


if __name__ == "__main__":
    main()
