"""Shared bootstrap for the MonoGeoDG wrapper scripts.

The wrappers run the *original* repository scripts unchanged (``runpy``), after
importing ``visualDet3D.monogeodg`` so that its detector / datasets / evaluation
function are present in the shared registries.  Run them from the repository root,
like the original scripts (configs use paths relative to it).
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
ORIG_SCRIPTS = os.path.join(REPO_ROOT, 'scripts')


def setup_paths():
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)


def register():
    """Import the package (idempotent): registers MonoGeoDG components."""
    setup_paths()
    import visualDet3D.monogeodg  # noqa: F401
    return visualDet3D.monogeodg


def run_original_script(name, argv=None):
    """Run ``<repo>/scripts/<name>`` as ``__main__`` with MonoGeoDG registered.

    ``sys.path[0]`` is set to the original scripts folder, as when the script is
    started directly, so its ``from _path_init import *`` resolves the repo root.
    """
    register()
    path = os.path.join(ORIG_SCRIPTS, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    sys.argv = [path] + list(sys.argv[1:] if argv is None else argv)
    sys.path.insert(0, ORIG_SCRIPTS)
    return runpy.run_path(path, run_name='__main__')
