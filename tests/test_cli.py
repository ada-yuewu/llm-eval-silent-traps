import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from silent_traps.cli import main


def test_module_entrypoint() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    run = subprocess.run(
        [sys.executable, "-m", "silent_traps", "demo"],
        env={**os.environ, "PYTHONPATH": str(src)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert not run.stderr
    result = json.loads(run.stdout)
    assert result["gqa-audit"]["directional_asymmetry"]
    assert result["phantom-fix"]["phantom_fix_flag"]
    assert result["readout-audit"]["winner_changes"] == 1


def test_demo(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 3


@pytest.mark.parametrize("ext", ["json", "csv"])
@pytest.mark.parametrize("command", ["phantom-fix", "gqa-audit", "readout-audit"])
def test_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, ext: str
) -> None:
    data: list[dict[str, object]]
    args = [command, str(tmp_path / f"rows.{ext}")]
    if command == "phantom-fix":
        data = [dict(item_id="1", pre_state="error", post_state="both_right")]
        args.extend(["--target-error", "error", "--draws", "100", "--seed", "99"])
    elif command == "gqa-audit":
        data = [
            dict(
                cluster_id=c,
                item_id=i,
                target_inject=1,
                target_restore=1,
                complement_inject=-1,
                complement_restore=1,
                joint_inject=0,
                joint_restore=1,
                target_pass=True,
                joint_pass=False,
            )
            for c in ("a", "b")
            for i in ("a", "b")
        ]
        args.extend(["--welch", "--draws", "100"])
    else:
        data = [dict(native=[2, 2, 1], reference=[1, 2, 1])]
    path = Path(args[1])
    if ext == "json":
        path.write_text(json.dumps(data))
    else:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    if command == "phantom-fix":
        assert report["seed"] == 99 and report["genuine_recovery"]["count"] == 1
    elif command == "gqa-audit":
        assert report["discordance"]["target_only_pass"] == 4
        assert report["restore"]["welch_interval"] == [-1, -1]
    else:
        assert report["winner_changes"] == 1


@pytest.mark.parametrize(
    ("command", "content", "ext"),
    [
        ("readout-audit", "native,native\n1,2", "csv"),
        ("readout-audit", "native,reference\n1", "csv"),
        ("readout-audit", "{}", "json"),
        ("readout-audit", "[{}]", "json"),
        ("readout-audit", '[{"native":1,"native":2}]', "json"),
        ("readout-audit", '[{"native":1,"reference":[1,2]}]', "json"),
        ("readout-audit", '[{"native":[false,1],"reference":[1,2]}]', "json"),
        ("readout-audit", '[{"native":[1,NaN],"reference":[1,2]}]', "json"),
        ("readout-audit", "[]", "txt"),
        ("phantom-fix", '[{"item_id":1,"pre_state":"a","post_state":"b"}]', "json"),
        (
            "gqa-audit",
            "cluster_id,item_id,target_inject,target_restore,complement_inject,"
            "complement_restore,joint_inject,joint_restore,target_pass,joint_pass\n"
            "a,b,1,1,1,1,1,1,true,maybe",
            "csv",
        ),
    ],
)
def test_invalid_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, content: str, ext: str
) -> None:
    path = tmp_path / f"bad.{ext}"
    path.write_text(content)
    with pytest.raises(SystemExit) as error:
        main([command, str(path)])
    output = capsys.readouterr()
    assert error.value.code == 2 and not output.out
    assert "error" in output.err and "Traceback" not in output.err


def test_main_module_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import runpy

    monkeypatch.setattr(sys, "argv", ["silent_traps", "--help"])
    with pytest.raises(SystemExit) as status:
        runpy.run_module("silent_traps", run_name="__main__")
    assert status.value.code == 0
    assert "readout-audit" in capsys.readouterr().out
