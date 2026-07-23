import os
import site
import sys
import sysconfig
from pathlib import Path


def _normalized(path):
    return os.path.normcase(os.path.abspath(str(path)))


def _is_pydeps(path):
    normalized = _normalized(path)
    return normalized.endswith(os.path.normcase(os.path.join("work", "pydeps"))) or (
        os.path.sep + "pydeps" + os.path.sep
    ) in normalized + os.path.sep


def ensure_safe_import_paths():
    """Keep compiled packages in the active environment ahead of fallback pydeps."""
    candidates = [
        sysconfig.get_paths().get("purelib"),
        sysconfig.get_paths().get("platlib"),
        *site.getsitepackages(),
    ]
    conda_prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    conda_site = Path(conda_prefix) / "Lib" / "site-packages"
    candidates.insert(0, str(conda_site))

    active_sites = []
    seen = set()
    for candidate in candidates:
        if not candidate:
            continue
        normalized = _normalized(candidate)
        if normalized not in seen and Path(candidate).is_dir():
            active_sites.append(str(Path(candidate)))
            seen.add(normalized)

    pydeps = [entry for entry in sys.path if entry and _is_pydeps(entry)]
    configured_pydeps = os.environ.get("SURVIVAL_SPOT_PYDEPS")
    if configured_pydeps and Path(configured_pydeps).is_dir():
        pydeps.append(configured_pydeps)

    protected = {_normalized(entry) for entry in active_sites + pydeps}
    # Preserve script/repository precedence so local packages such as utils.ricf
    # cannot be shadowed by an unrelated site-packages package named "utils".
    remaining = [entry for entry in sys.path if not entry or _normalized(entry) not in protected]
    ordered_pydeps = []
    for entry in pydeps:
        if _normalized(entry) not in {_normalized(item) for item in ordered_pydeps}:
            ordered_pydeps.append(entry)
    sys.path[:] = remaining + active_sites + ordered_pydeps
    return {"site_packages": active_sites, "pydeps": ordered_pydeps}
