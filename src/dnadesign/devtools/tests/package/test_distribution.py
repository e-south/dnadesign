"""
--------------------------------------------------------------------------------
dnadesign
src/dnadesign/devtools/tests/package/test_distribution.py

Distribution discovery and content-boundary contract tests.

Module Author(s): Eric J. South
--------------------------------------------------------------------------------
"""

from __future__ import annotations

import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from setuptools import Distribution, find_namespace_packages
from setuptools.config.pyprojecttoml import apply_configuration

from dnadesign.devtools.architecture.boundaries import (
    TOP_LEVEL_ROOT_MODULES,
    _discover_tools,
    _iter_checked_python_files,
)
from dnadesign.devtools.architecture.lifecycle import load_lifecycle, wheel_issues
from dnadesign.devtools.tests.support.dependencies import profile_requirements

_DISTRIBUTION_DATA_EXCLUDES = [
    "reader_spop_*.parquet",
    "remotes.yaml",
]
_EXCLUDED_PACKAGE_SENTINELS = {
    "dnadesign.densegen",
    "dnadesign.densegen.src",
    "dnadesign.devtools",
    "dnadesign.devtools.package",
    "dnadesign.cruncher.src.devtools",
    "dnadesign.archived.legacy",
    "dnadesign.prototypes.sketch",
    "dnadesign.seqledger.archived.legacy",
    "dnadesign.seqledger.datasets.usr_regulondb_native_promoters.local",
    "dnadesign.opal.campaigns.demo.notebooks",
    "dnadesign.densegen.workspaces.demo.outputs.notebooks",
    "dnadesign.latentdna.workspaces.demo.outputs.notebooks",
}
_RETAINED_PACKAGE_SENTINELS = {
    "dnadesign.opal.campaigns.demo.notebooks_api",
    "dnadesign.latentdna.workspaces.demo.outputs.notebooks_api",
}
_REQUIRED_WHEEL_MEMBERS = {
    "dnadesign/ops/catalog/builtin.json",
    "dnadesign/baserender/styles/style_v1/presentation_default.yaml",
    "dnadesign/junction/docs/assets/annealed-fragments.svg",
    "dnadesign/junction/docs/assets/assembly-process.svg",
    "dnadesign/junction/docs/assets/junction-detail.svg",
    "dnadesign/junction/examples/gene-scale/request.yaml",
    "dnadesign/junction/examples/gene-scale/jobs/annealed-fragments.yaml",
    "dnadesign/junction/examples/gene-scale/jobs/assembly-process.yaml",
    "dnadesign/junction/examples/gene-scale/jobs/junction-detail.yaml",
    "dnadesign/opal/campaigns/demo_gp_topn/configs/campaign.yaml",
    "dnadesign/opal/campaigns/_fixtures/scalar-regression/records.parquet",
    "dnadesign/opal/campaigns/_fixtures/scalar-regression/labels.csv",
    "dnadesign/cruncher/src/ingest/certs/globalsign_rsa_ov_ssl_ca_2018.pem",
    "dnadesign/cruncher/workspaces/demo_yiu_payload/motifs/example_pwm_context.yaml",
    "dnadesign/seqledger/datasets/registry.yaml",
}
_FORBIDDEN_WHEEL_PREFIXES = (
    "dnadesign/densegen/",
    "dnadesign/devtools/",
    "dnadesign/cruncher/src/devtools/",
    "dnadesign/libshuffle/",
    "dnadesign/billboard/",
    "dnadesign/nmf/",
    "dnadesign/tfkdanalysis/",
    "dnadesign/archived/",
    "dnadesign/prototypes/",
    "dnadesign/seqledger/archived/",
    "dnadesign/seqledger/src/legacy/",
    "dnadesign/seqledger/datasets/usr_regulondb_native_promoters/",
    "dnadesign/studies/",
    "dnadesign/cruncher/workspaces/project_",
    "dnadesign/cruncher/workspaces/pairwise_",
    "dnadesign/cruncher/workspaces/multitf_",
    "dnadesign/latentdna/workspaces/templates/promoter_reference_margin_benchmark/",
)
_FORBIDDEN_WHEEL_MEMBERS = {
    "dnadesign/seqledger/scripts/port_reader_sfxi_densegen_archive.py",
    "dnadesign/seqledger/scripts/port_mg1655_promoter_references.py",
    "dnadesign/seqledger/src/cli/commands/tooling/legacy.py",
    "dnadesign/seqledger/src/cli/commands/tooling/densegen.py",
    "dnadesign/junction/docs/assets/three-fragment-review.svg",
    "dnadesign/junction/examples/three-fragment-review/review.job.yaml",
    "dnadesign/ops/runbooks/init_presets.yaml",
    "dnadesign/latentdna/src/views/promoter_metadata.py",
    "dnadesign/latentdna/src/views/promoter_metadata_common.py",
    "dnadesign/latentdna/src/views/promoter_metadata_sequence.py",
    "dnadesign/latentdna/src/views/promoter_metadata_stress.py",
}


def _repo_root() -> Path:
    current = Path(__file__).resolve()
    return next(parent for parent in current.parents if (parent / "pyproject.toml").exists())


def test_opal_install_does_not_require_other_tool_runtimes() -> None:
    project = tomllib.loads((_repo_root() / "pyproject.toml").read_text())["project"]
    requirements = {Requirement(value).name for value in project["optional-dependencies"]["opal"]}
    assert {"pandas", "pyarrow", "polars", "scikit-learn", "typer", "pyyaml"} <= requirements
    assert requirements.isdisjoint({"torch", "pymc", "scanpy", "ortools", "dense-arrays", "marimo"})


@pytest.mark.parametrize("profile", ["seqledger", "permuter", "opal", "full"])
def test_declared_pydantic_versions_require_the_runtime_validator_api(profile: str) -> None:
    project = tomllib.loads((_repo_root() / "pyproject.toml").read_text())["project"]
    requirement = next(
        Requirement(value) for value in profile_requirements(project, profile) if Requirement(value).name == "pydantic"
    )
    assert not requirement.specifier.contains("1.10.24")
    assert requirement.specifier.contains(version("pydantic"))


@pytest.mark.parametrize(
    ("dependency", "incompatible"),
    [("typer", "0.26.0"), ("arviz", "1.0.0"), ("matplotlib", "3.11.0")],
)
def test_tool_profiles_preserve_runtime_apis(dependency: str, incompatible: str) -> None:
    project = tomllib.loads((_repo_root() / "pyproject.toml").read_text())["project"]
    declarations = [
        req
        for requirements in project["optional-dependencies"].values()
        for req in map(Requirement, requirements)
        if req.name == dependency
    ]
    assert declarations
    for req in declarations:
        assert version(dependency) in req.specifier
        assert incompatible not in req.specifier


def _copy_build_source(repo_root: Path, destination: Path) -> None:
    """Copy only Git-accepted files so ignored build residue cannot enter a wheel."""

    accepted = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    ).stdout.split(b"\0")
    for raw_path in accepted:
        if not raw_path:
            continue
        relative = Path(raw_path.decode())
        source = repo_root / relative
        if not source.exists() and not source.is_symlink():
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target, follow_symlinks=False)


def test_wheel_payload_is_independent_of_git_and_excludes_development_material(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _copy_build_source(_repo_root(), source)
    prototype = source / "src/dnadesign/permuter/prototypes"
    prototype.mkdir()
    (prototype / "__init__.py").write_text("")
    (prototype / "retired_probe.py").write_text("CANARY_ONLY = True\n")

    def build(label: str) -> dict[str, str]:
        output = tmp_path / label
        subprocess.run(
            ["uv", "build", "--out-dir", str(output)],
            cwd=source,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        with zipfile.ZipFile(next(output.glob("*.whl"))) as wheel:
            return {name: sha256(wheel.read(name)).hexdigest() for name in wheel.namelist()}

    exported = build("exported")
    for command in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture"],
    ):
        subprocess.run(command, cwd=source, check=True, capture_output=True)
    checkout = build("checkout")
    assert exported == checkout
    assert _REQUIRED_WHEEL_MEMBERS <= exported.keys()
    assert not any(
        {"tests", "prototypes", "archived", "devtools"}.intersection(Path(name).parts)
        or name.endswith(("/AGENTS.md", "/journal.md", "/archived_pytorch_manager.py"))
        for name in exported
    )


def test_build_excludes_unapproved_local_workspace_resources(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _copy_build_source(_repo_root(), source)
    private_paths = [
        "baserender/workspaces/unpublished/inputs/private.parquet",
        "latentdna/workspaces/unpublished/local_notes.py",
        "latentdna/workspaces/unpublished/__init__.py",
        "latentdna/workspaces/unpublished/private.pyi",
        "opal/campaigns/demo_gp_topn/private_trial.py",
        "usr/datasets/unpublished/analysis.py",
        "construct/docs/private_example.py",
        "baserender/workspaces/demo_densegen_render/inputs/private.parquet",
        "construct/workspaces/demo_anchor_template_local/inputs/private.json",
        "densegen/workspaces/demo_tfbs_baseline/inputs/private.csv",
        "infer/workspaces/evo2_feature_bundle_smoke/inputs/private.jsonl",
        "opal/campaigns/demo_gp_topn/configs/private.yaml",
        "permuter/workspaces/unpublished/config.yaml",
        "cluster/workspaces/unpublished/config.yaml",
    ]
    for relative in private_paths:
        path = source / "src/dnadesign" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("UNAPPROVED_LOCAL_RESOURCE\n")
    output = tmp_path / "dist"
    subprocess.run(
        ["uv", "build", "--out-dir", str(output)],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    with zipfile.ZipFile(next(output.glob("*.whl"))) as archive:
        assert not any(
            "UNAPPROVED_LOCAL_RESOURCE" in archive.read(name).decode(errors="ignore") for name in archive.namelist()
        )
        assert _REQUIRED_WHEEL_MEMBERS <= set(archive.namelist())
    with tarfile.open(next(output.glob("*.tar.gz"))) as archive:
        assert not any(
            b"UNAPPROVED_LOCAL_RESOURCE" in archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        )


def test_distribution_excludes_internal_source_shelves(tmp_path: Path) -> None:
    repo_root = _repo_root()
    project = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    discovery = project["tool"]["setuptools"]["packages"]["find"]
    excluded = discovery["exclude"]

    assert project["tool"]["setuptools"]["include-package-data"] is False
    assert project["tool"]["setuptools"]["exclude-package-data"]["*"] == _DISTRIBUTION_DATA_EXCLUDES

    source_root = tmp_path / "src"
    (source_root / "dnadesign" / "active").mkdir(parents=True)
    for package in _EXCLUDED_PACKAGE_SENTINELS | _RETAINED_PACKAGE_SENTINELS:
        (source_root / package.replace(".", "/")).mkdir(parents=True, exist_ok=True)

    discovered = set(
        find_namespace_packages(
            where=str(source_root),
            exclude=excluded,
        )
    )

    assert {"dnadesign", "dnadesign.active"} <= discovered
    assert discovered.isdisjoint(_EXCLUDED_PACKAGE_SENTINELS)
    assert _RETAINED_PACKAGE_SENTINELS <= discovered


def test_distribution_contains_no_ignored_python_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = _repo_root()
    with monkeypatch.context() as scoped:
        scoped.setattr("setuptools.setup", lambda **kwargs: None)
        backend = runpy.run_path(str(repo_root / "setup.py"))
    distribution = Distribution({"long_description": "", "long_description_content_type": "text/markdown"})
    distribution.script_name = str(repo_root / "setup.py")
    apply_configuration(distribution, str(repo_root / "pyproject.toml"))
    builder = backend["PortableBuild"](distribution)
    builder.ensure_finalized()
    packaged_sources = {Path(source).resolve() for source in builder.get_source_files()}

    accepted = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "src/dnadesign",
        ],
        cwd=repo_root,
        check=True,
        capture_output=True,
    ).stdout.split(b"\0")
    accepted_sources = {
        (repo_root / relative.decode()).resolve() for relative in accepted if relative and relative.endswith(b".py")
    }

    assert packaged_sources <= accepted_sources


def test_distribution_excludes_private_and_generated_package_data() -> None:
    repo_root = _repo_root()
    # setup.py supplies the README during a real build; this test exercises
    # package-data rules directly. Wheel metadata is checked separately.
    distribution = Distribution({"long_description": "", "long_description_content_type": "text/markdown"})
    distribution.script_name = "pyproject.toml"
    apply_configuration(distribution, repo_root / "pyproject.toml")
    command = distribution.get_command_obj("build_py")
    command.ensure_finalized()

    excluded_cases = (
        (
            "dnadesign.seqledger",
            repo_root / "src/dnadesign/seqledger",
            "remotes.yaml",
        ),
        (
            "dnadesign.latentdna.workspaces.demo.study_inputs",
            repo_root / "src/dnadesign/latentdna/workspaces/demo/study_inputs",
            "reader_spop_observations.parquet",
        ),
    )
    for package, source_dir, relative_path in excluded_cases:
        candidate = str(source_dir / relative_path)
        assert command.exclude_data_files(package, str(source_dir), [candidate]) == []

    retained_cases = (
        (
            "dnadesign.seqledger",
            repo_root / "src/dnadesign/seqledger",
            "ops/status.registry.yaml",
        ),
        (
            "dnadesign.opal.campaigns.demo",
            repo_root / "src/dnadesign/opal/campaigns/demo",
            "records.parquet",
        ),
    )
    for package, source_dir, relative_path in retained_cases:
        candidate = str(source_dir / relative_path)
        assert command.exclude_data_files(package, str(source_dir), [candidate]) == [candidate]


def test_built_wheel_retains_runtime_resources_without_internal_shelves(tmp_path: Path) -> None:
    repo_root = _repo_root()
    source_root = tmp_path / "source"
    wheel_dir = tmp_path / "dist"
    _copy_build_source(repo_root, source_root)
    subprocess.run(
        ["uv", "build", "--out-dir", str(wheel_dir)],
        cwd=source_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    wheels = list(wheel_dir.glob("*.whl"))
    assert len(wheels) == 1
    sdists = list(wheel_dir.glob("*.tar.gz"))
    assert len(sdists) == 1
    with tarfile.open(sdists[0]) as source_archive:
        source_members = [Path(member.name).parts[1:] for member in source_archive.getmembers()]
    assert not any(".." in parts for parts in source_members)
    assert not any(
        {"workspaces", "campaigns"}.intersection(parts) and {"outputs", "runs"}.intersection(parts)
        for parts in source_members
    )
    assert not any(
        "/".join(parts).removeprefix("src/").startswith(_FORBIDDEN_WHEEL_PREFIXES) for parts in source_members
    )
    assert not any("/reader_spop_" in "/".join(parts) for parts in source_members)
    retired_scripts = {name for name in _FORBIDDEN_WHEEL_MEMBERS if "/scripts/" in name}
    assert retired_scripts.isdisjoint("/".join(parts).removeprefix("src/") for parts in source_members)

    with zipfile.ZipFile(wheels[0]) as wheel:
        members = set(wheel.namelist())
        metadata = BytesParser().parsebytes(wheel.read(next(m for m in members if m.endswith(".dist-info/METADATA"))))
        motif_members = [
            name for name in members if name.startswith("dnadesign/cruncher/") and "/local_motifs/" in name
        ]
        assert len(motif_members) == 3
        assert all(b"/global/" not in wheel.read(name) for name in motif_members)

    assert metadata["Name"] == "dnadesign-tools"
    assert metadata["Description-Content-Type"] == "text/markdown"
    assert re.findall(r"!\[[^\]]*\]\(([^)]+)\)", metadata.get_payload())[0] == (
        f"https://raw.githubusercontent.com/e-south/dnadesign/v{metadata['Version']}/assets/dnadesign-banner.png"
    )
    assert all(target.startswith(("https://", "#")) for target in re.findall(r"\]\(([^)]+)\)", metadata.get_payload()))
    requirements = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
    assert {r.name for r in requirements if r.marker is None or r.marker.evaluate({"extra": ""})} == {"numpy"}
    assert {r.name for r in requirements}.isdisjoint({"dense-arrays", "ortools"})
    assert all(requirement.url is None for requirement in requirements)

    assert _REQUIRED_WHEEL_MEMBERS <= members
    checked_sources = {
        str(path.relative_to(repo_root / "src"))
        for path in _iter_checked_python_files(repo_root, _discover_tools(repo_root))
    }
    checked_sources.update(f"dnadesign/{name}" for name in TOP_LEVEL_ROOT_MODULES)
    assert {name for name in members if name.endswith(".py")} <= checked_sources
    assert wheel_issues(load_lifecycle(repo_root), members) == []
    assert not any(member.endswith("tool-lifecycle.toml") for member in members)
    assert members.isdisjoint(_FORBIDDEN_WHEEL_MEMBERS)
    assert not any(member.startswith(_FORBIDDEN_WHEEL_PREFIXES) for member in members)
    assert not any("config.probe." in member for member in members)
    assert "dnadesign/seqledger/remotes.yaml" not in members
    assert not any("/reader_spop_" in member for member in members)

    environment = tmp_path / "scoring-env"
    subprocess.run(["uv", "venv", "--python", sys.executable, str(environment)], check=True, capture_output=True)
    python = environment / "bin/python"
    lock = tomllib.loads((repo_root / "uv.lock").read_text())
    numpy_version = next(p["version"] for p in lock["package"] if p["name"] == "numpy")
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), str(wheels[0]), f"numpy=={numpy_version}"],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    smoke = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            """
from importlib.util import find_spec
import numpy as np
from importlib.metadata import version
from dnadesign import __version__
from dnadesign.opal import score_multistate_response_behavior
assert __version__ == version('dnadesign-tools')
assert find_spec('pandas') is None
assert find_spec('sklearn') is None
assert find_spec('marimo') is None
assert find_spec('dnadesign.devtools') is None
result = score_multistate_response_behavior(
    np.zeros((1, 8)), state_ids=('00', '10', '01', '11'),
    target_mask=(0, 0, 1, 1), softmin_scale=0.3,
)
assert result.behavior_score.tolist() == [0.0]
""",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert smoke.returncode == 0, smoke.stderr
    scripts = tomllib.loads((repo_root / "pyproject.toml").read_text())["project"]["scripts"]
    for command in scripts:
        cli = subprocess.run(
            [str(environment / f"bin/{command}"), "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=30
        )
        if command == "dnadesign-storage":
            assert cli.returncode == 0, cli.stderr
        else:
            assert cli.returncode != 0, command
            assert "dnadesign-tools[" in cli.stderr, (command, cli.stderr)
            assert "Traceback" not in cli.stderr, (command, cli.stderr)
    _check_focused_installs(repo_root, tmp_path, wheels[0])
    _check_opal_install(repo_root, tmp_path, environment, wheels[0])
    _check_full_install(repo_root, tmp_path, environment, wheels[0])


def _check_focused_installs(repo_root: Path, tmp_path: Path, wheel: Path) -> None:
    for profile, arguments in (
        ("seqledger", ["--help"]),
        ("permuter", ["workspace", "list"]),
        ("infer", ["adapters", "list"]),
        ("ops", ["catalog", "list", "--simple"]),
        ("notify", ["--help"]),
        ("folding", ["--help"]),
        ("construct", ["workspace", "list"]),
        ("baserender", ["catalog", "--json"]),
        ("junction", ["--help"]),
        ("cluster", ["workspaces", "list"]),
        ("latentdna", ["workspace", "init", "--workspace", str(tmp_path / "focused_latent"), "--template", "minimal"]),
        ("cruncher", ["optimizers", "list"]),
    ):
        environment = tmp_path / f"{profile}-env"
        requirements = tmp_path / f"pylock.{profile}.toml"
        subprocess.run(
            [
                "uv",
                "export",
                "--locked",
                "--no-default-groups",
                "--extra",
                profile,
                "--no-emit-project",
                "--format",
                "pylock.toml",
                "-o",
                str(requirements),
            ],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        subprocess.run(["uv", "venv", "--python", sys.executable, str(environment)], check=True, capture_output=True)
        python = environment / "bin/python"
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), "-r", str(requirements)],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), "--no-deps", str(wheel)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        result = subprocess.run(
            [str(environment / f"bin/{profile}"), *arguments], cwd=tmp_path, capture_output=True, text=True, timeout=60
        )
        assert result.returncode == 0, (profile, result.stdout, result.stderr)
        if profile == "folding":
            subprocess.run(
                [
                    str(python),
                    "-I",
                    "-c",
                    "import RNA; structure, energy = RNA.fold('GCGCAAAAGCGC'); assert len(structure) == 12",
                ],
                cwd=tmp_path,
                check=True,
                capture_output=True,
            )
        if profile == "ops":
            subprocess.run(
                [str(environment / "bin/ops"), "progress", "kinds"],
                cwd=tmp_path,
                check=True,
                capture_output=True,
            )
        if profile == "infer":
            dry_run = subprocess.run(
                [
                    str(environment / "bin/infer"),
                    "extract",
                    "--model-id",
                    "evo2_7b",
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--fn",
                    "evo2.log_likelihood",
                    "--format",
                    "float",
                    "--seq",
                    "ACGT",
                    "--dry-run",
                ],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert dry_run.returncode == 0, dry_run.stdout + dry_run.stderr
            assert "dry run" in dry_run.stdout
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                "from importlib.util import find_spec; "
                "assert all(find_spec(name) is None for name in ('torch', 'evo2', 'dense_arrays', 'marimo'))",
            ],
            check=True,
            capture_output=True,
        )
        shutil.rmtree(environment)


def _check_opal_install(repo_root: Path, tmp_path: Path, environment: Path, wheel: Path) -> None:
    requirements = tmp_path / "pylock.opal.toml"
    subprocess.run(
        [
            "uv",
            "export",
            "--locked",
            "--no-default-groups",
            "--extra",
            "opal",
            "--no-emit-project",
            "--format",
            "pylock.toml",
            "-o",
            str(requirements),
        ],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    python = environment / "bin/python"
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), "-r", str(requirements)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), f"{wheel}[opal]"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    smoke = subprocess.run(
        [str(python), "-I", str(Path(__file__).with_name("opal_smoke.py")), str(tmp_path / "opal-campaign")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr
    demo = subprocess.run(
        [str(environment / "bin/opal"), "demo-matrix", "--rounds", "0"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert demo.returncode == 0, demo.stdout + demo.stderr
    assert "overall_ok: True" in demo.stdout


def _check_full_install(repo_root: Path, tmp_path: Path, environment: Path, wheel: Path) -> None:
    requirements = tmp_path / "pylock.full.toml"
    subprocess.run(
        [
            "uv",
            "export",
            "--locked",
            "--no-dev",
            "--no-emit-project",
            "--format",
            "pylock.toml",
            "-o",
            str(requirements),
        ],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    python = environment / "bin/python"
    # Preserve package-specific URLs and hashes, including Linux CUDA wheels.
    # A requirements.txt export drops their explicit-index binding.
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), "-r", str(requirements)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), f"{wheel}[full]"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    subprocess.run(["uv", "pip", "check", "--python", str(python)], check=True, capture_output=True, text=True)
    smoke = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            """
import sys
import shutil
from pathlib import Path
from hashlib import sha256
from importlib.resources import files
import dnadesign
from dnadesign.construct import place_annotated_part
from dnadesign.contracts.sequence import AnnotatedSequencePartV1
assert Path(dnadesign.__file__).is_relative_to(sys.prefix)
sequence = 'AACCGG'
digest = 'sha256:' + sha256(sequence.encode()).hexdigest()
part = AnnotatedSequencePartV1.model_validate({
    'part_id': 'example', 'strandedness': 'double', 'topology': 'linear',
    'sequence': sequence, 'sequence_digest': digest,
    'source_refs': [{'kind': 'artifact', 'authority': 'example', 'identifier': 'example', 'digest': digest}],
    'features': [{
        'feature_id': 'example-feature', 'role': 'sequence_region', 'owner': 'example',
        'start': 0, 'end': 2, 'orientation': 'forward', 'sequence': 'AA', 'source_digest': digest,
    }],
})
result = place_annotated_part(
    template_id='example', template_sequence='TTTTTT', part=part,
    placement_kind='replace', start=2, end=4, orientation='reverse_complement',
)
assert result.sequence == 'TTCCGGTTTT'
assert (result.part_start, result.part_end) == (2, 8)
assert (result.features[0].realized_start, result.features[0].realized_end) == (6, 8)
for name in ('demo_monotypic_tetr', 'demo_yiu_payload'):
    shutil.copytree(str(files('dnadesign').joinpath('cruncher', 'workspaces', name)), Path.cwd() / name)
""",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert smoke.returncode == 0, smoke.stderr
    for command in tomllib.loads((repo_root / "pyproject.toml").read_text())["project"]["scripts"]:
        help_result = subprocess.run(
            [str(environment / "bin" / command), "--help"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert help_result.returncode == 0, help_result.stderr
    for command in (
        ["ops", "catalog", "list", "--simple"],
        ["ops", "progress", "explain", "seqledger.data-plane.promoter-feature-matrix"],
        ["latentdna", "workspace", "init", "--workspace", str(tmp_path / "latent_workspace"), "--template", "minimal"],
        [
            "cruncher",
            "fetch",
            "motifs",
            "--source",
            "westmann_tetr_mitomi",
            "--tf",
            "tetR",
            "--update",
            "-c",
            str(tmp_path / "demo_monotypic_tetr/configs/config.yaml"),
        ],
        ["cruncher", "lock", "-c", str(tmp_path / "demo_monotypic_tetr/configs/config.yaml")],
        ["cruncher", "parse", "-c", str(tmp_path / "demo_monotypic_tetr/configs/config.yaml")],
        [
            "cruncher",
            "yiu",
            "validate",
            "--spec",
            str(tmp_path / "demo_yiu_payload/configs/yiu/example_payload.yiu.yaml"),
        ],
    ):
        result = subprocess.run(
            [str(environment / "bin" / command[0]), *command[1:]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_scoring_install_is_small_and_full_tools_remain_explicit() -> None:
    project = tomllib.loads((_repo_root() / "pyproject.toml").read_text())
    assert project["project"]["name"] == "dnadesign-tools"
    base = {Requirement(value).name for value in project["project"]["dependencies"]}
    assert base == {"numpy"}
    full = {Requirement(value).name for value in profile_requirements(project["project"], "full")}
    assert {"pandas", "pyarrow", "pydantic", "typer", "scikit-learn", "torch", "marimo"} <= full
    assert project["dependency-groups"]["tools"] == ["dnadesign-tools[full]"]
    assert project["tool"]["uv"]["default-groups"] == ["tools"]


def test_document_checks_do_not_add_runtime_dependencies() -> None:
    project = tomllib.loads((_repo_root() / "pyproject.toml").read_text())
    full = {Requirement(value).name for value in profile_requirements(project["project"], "full")}
    assert full.isdisjoint({"html5lib", "upa-url"})


def test_tool_software_versions_follow_the_installed_distribution() -> None:
    expected = version("dnadesign-tools")
    for module in (
        "dnadesign",
        "dnadesign.opal.src",
        "dnadesign.seqledger.src.version",
        "dnadesign.latentdna.src.version",
        "dnadesign.permuter",
    ):
        assert import_module(module).__version__ == expected


def test_source_readme_uses_local_routes_and_private_repository_image() -> None:
    root = _repo_root()
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    assert "readme" in project["dynamic"]
    text = (root / "README.md").read_text()
    targets = re.findall(r"\]\(([^)]+)\)", text)
    local_targets = [target for target in targets if not target.startswith(("https://", "#"))]
    assert local_targets
    assert all((root / target.split("#", 1)[0]).exists() for target in local_targets)
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    banner = images[0]
    assert banner == "assets/dnadesign-banner.png"
    data = (root / banner).read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) < 10_000_000


@pytest.mark.parametrize("shelf", ["outputs", "runs", "batch_results"])
def test_generated_root_shelves_never_supply_python_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shelf: str
) -> None:
    root = _repo_root()
    with monkeypatch.context() as scoped:
        scoped.setattr("setuptools.setup", lambda **kwargs: None)
        backend = runpy.run_path(str(root / "setup.py"))
    distribution = Distribution({"long_description": ""})
    distribution.script_name = str(root / "setup.py")
    apply_configuration(distribution, str(root / "pyproject.toml"))
    builder = backend["PortableBuild"](distribution)
    builder.ensure_finalized()
    (tmp_path / "__init__.py").write_text("")
    (tmp_path / "snapshot.py").write_text("snapshot = True\n")
    assert builder.find_package_modules(f"dnadesign.baserender.{shelf}.example", str(tmp_path)) == []
    runtime = builder.find_package_modules(f"dnadesign.baserender.src.{shelf}", str(tmp_path))
    assert any(module[1] == "snapshot" for module in runtime)
