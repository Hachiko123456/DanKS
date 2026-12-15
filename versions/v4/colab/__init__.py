"""DanKS v4 Google Colab NVIDIA L4 self-contained bundle builder and notebook generator."""
from __future__ import annotations

from .build_colab_l4_bundle import (
    BLIND_47_REL_PATH,
    BUNDLE_SCHEMA,
    DEFAULT_OUTPUT_ZIP,
    DEFAULT_REPO_ROOT,
    FORBIDDEN_ENTRY_PATTERNS,
    LOCKED_BLIND_47_SHA256,
    MANIFEST_FILENAME,
    PHASE0_DATA_FILES,
    STORED_SUFFIXES,
    assert_entry_allowed,
    build_bundle,
    collect_bundle_entries,
    verify_bundle_zip,
    verify_extracted_bundle,
)
from .generate_notebooks import (
    COLAB_DIR,
    PHASE2_NOTEBOOK_NAME,
    RL_NOTEBOOK_NAME,
    build_phase25_3_rl_notebook,
    build_phase2_notebook,
    generate_all_notebooks,
)

__all__ = [
    "BLIND_47_REL_PATH",
    "BUNDLE_SCHEMA",
    "COLAB_DIR",
    "DEFAULT_OUTPUT_ZIP",
    "DEFAULT_REPO_ROOT",
    "FORBIDDEN_ENTRY_PATTERNS",
    "LOCKED_BLIND_47_SHA256",
    "MANIFEST_FILENAME",
    "PHASE0_DATA_FILES",
    "PHASE2_NOTEBOOK_NAME",
    "RL_NOTEBOOK_NAME",
    "STORED_SUFFIXES",
    "assert_entry_allowed",
    "build_bundle",
    "build_phase25_3_rl_notebook",
    "build_phase2_notebook",
    "collect_bundle_entries",
    "generate_all_notebooks",
    "verify_bundle_zip",
    "verify_extracted_bundle",
]
