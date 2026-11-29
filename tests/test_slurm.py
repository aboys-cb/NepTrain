from __future__ import annotations

import subprocess

import pytest

from NepTrain.core.slurm import (
    SlurmScript,
    SlurmSubmissionError,
    SlurmSubmissionThrottled,
    aggregate_states,
    parse_submission_job_id,
    query_job,
    render_script,
    setup_line,
    submit_job,
    submission_is_throttled,
)
from NepTrain.core.execution import ExecutionError, ExecutionTarget


@pytest.mark.parametrize("field,value", [
    ("mpi_ranks", 0), ("mpi_ranks", 2.5), ("tasks_per_job", True),
])
def test_md_packing_requires_positive_integer_on_slurm(field, value):
    with pytest.raises(ExecutionError, match=field):
        ExecutionTarget.from_mapping("md", {"executor": "slurm", "partition": "gpu", field: value})
    with pytest.raises(ExecutionError, match=field):
        ExecutionTarget.from_mapping("md", {"executor": "process", field: 2})


def test_execution_target_normalizes_sexagesimal_yaml_time():
    """Unquoted YAML `24:00:00` arrives as 86400 and must render as hours."""

    base = {"executor": "slurm", "partition": "cpu", "qos": "huge-cpu"}

    assert (
        ExecutionTarget.from_mapping("a", {**base, "time": 86400}).time
        == "1-00:00:00"
    )
    assert ExecutionTarget.from_mapping("b", {**base, "time": 1800}).time == "00:30:00"
    assert ExecutionTarget.from_mapping("b2", {**base, "time": 14400}).time == "04:00:00"
    assert (
        ExecutionTarget.from_mapping("c", {**base, "time": 90000}).time
        == "1-01:00:00"
    )
    assert (
        ExecutionTarget.from_mapping("d", {**base, "time": "04:00:00"}).time
        == "04:00:00"
    )
    assert ExecutionTarget.from_mapping("e", {**base}).time == "01:00:00"

    target = ExecutionTarget.from_mapping("f", {**base, "time": 86400})
    script = render_script(
        SlurmScript(
            job_name="nt-time",
            output_path="/work/logs/out.log",
            workdir="/work",
            command="neptrain stage-worker /work/bundle",
            partition="cpu",
            time_limit=target.time,
            qos="huge-cpu",
        )
    )
    assert "#SBATCH --time=1-00:00:00" in script


def test_shared_script_renderer_owns_resources_environment_and_array():
    script = render_script(
        SlurmScript(
            job_name="nt-example",
            output_path="/work/logs/%A_%a.out",
            workdir="/work/run with spaces",
            command='neptrain manual-worker /work/run "$SLURM_ARRAY_TASK_ID"',
            partition="cpu",
            time_limit="02:00:00",
            qos="normal",
            cpus_per_task=8,
            gpus_per_node=1,
            directives=("--exclusive", "#SBATCH --mem=16G"),
            environment={"NEP_MODE": "value with spaces"},
            setup_line="source /work/setup.sh",
            array="0,2,4%2",
        )
    )

    assert "#SBATCH --array=0,2,4%2" in script
    assert "#SBATCH --cpus-per-task=8" in script
    assert "#SBATCH --gpus-per-node=1" in script
    assert "#SBATCH --exclusive" in script
    assert "#SBATCH --mem=16G" in script
    assert "cd '/work/run with spaces'" in script
    assert 'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"' in script
    assert "export NEP_MODE='value with spaces'" in script
    assert script.endswith("\n")


def test_shared_query_aggregates_array_failure_from_accounting():
    calls = []

    def run(command):
        calls.append(list(command))
        if command[0] == "squeue":
            return subprocess.CompletedProcess(command, 0, "", "")
        return subprocess.CompletedProcess(
            command,
            0,
            "COMPLETED|0:0|\nOUT_OF_MEMORY|0:125|\n",
            "",
        )

    result = query_job(run, "123")

    assert result.state == "OUT_OF_MEMORY"
    assert result.exit_code == "0:125"
    assert result.source == "sacct"
    assert calls[1] == [
        "sacct",
        "--noheader",
        "-X",
        "--parsable2",
        "--jobs",
        "123",
        "--format",
        "State,ExitCode",
    ]


def test_shared_state_and_submission_policy_cover_site_annotations():
    assert aggregate_states(["COMPLETED+", "COMPLETED"]) == "COMPLETED"
    assert aggregate_states(["CANCELLED by 1000", "CANCELLED"]) == "CANCELLED"
    assert parse_submission_job_id("701234;cluster\n") == "701234"
    assert parse_submission_job_id("Submitted batch job 701234") is None
    assert submission_is_throttled(
        "sbatch: error: QOSMaxSubmitJobPerUserLimit"
    )


def test_wall_time_policy_error_is_not_submission_throttling():
    detail = (
        "sbatch: error: QOSMaxWallDurationPerJobLimit\n"
        "sbatch: error: Batch job submission failed: Job violates "
        "accounting/QOS policy (job submit limit, user's size and/or time limits)"
    )

    assert not submission_is_throttled(detail)

    def rejected(command):
        return subprocess.CompletedProcess(command, 1, "", detail)

    try:
        submit_job(rejected, "job.sbatch")
    except SlurmSubmissionError as error:
        assert type(error) is SlurmSubmissionError
        assert "QOSMaxWallDurationPerJobLimit" in str(error)
    else:  # pragma: no cover - assertion explains the expected exception
        raise AssertionError("wall-time policy rejection was misclassified")


def test_shared_setup_line_uses_packaged_remote_copy(tmp_path):
    setup = tmp_path / "setup.sh"
    setup.write_text("module load nep\n", encoding="utf-8")

    assert setup_line(str(setup), local=True) == f"source {setup.resolve()}"
    assert setup_line(
        str(setup),
        local=False,
        packaged_remote_path="/remote/task/target-setup.sh",
    ) == "source /remote/task/target-setup.sh"


def test_shared_setup_line_expands_remote_home():
    assert setup_line("~/env/setup.sh", local=False) == (
        'source "$HOME"/env/setup.sh'
    )


def test_shared_submission_parses_cluster_suffix_and_classifies_throttling():
    def accepted(command):
        return subprocess.CompletedProcess(
            command,
            0,
            "701234;cluster\n",
            "",
        )

    assert submit_job(accepted, "job.sbatch") == "701234"

    def throttled(command):
        return subprocess.CompletedProcess(
            command,
            1,
            "",
            "sbatch: error: QOSMaxSubmitJobPerUserLimit",
        )

    try:
        submit_job(throttled, "job.sbatch")
    except SlurmSubmissionThrottled as error:
        assert "QOSMaxSubmitJobPerUserLimit" in str(error)
    else:  # pragma: no cover - assertion explains the expected exception
        raise AssertionError("submission throttling was not classified")


def test_completing_queue_state_takes_precedence_over_cancelled_accounting():
    calls = []
    def run(command):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "COMPLETING|node05\n", "")
    result = query_job(run, "123")
    assert result.state == "COMPLETING"
    assert result.nodes == "node05"
    assert result.source == "squeue"
    assert len(calls) == 1
    assert aggregate_states(["COMPLETING", "COMPLETED"]) == "COMPLETING"


def test_array_element_query_ignores_siblings_and_steps():
    def run(command):
        if command[0] == "squeue":
            assert command[command.index("--jobs") + 1] == "123_2"
            return subprocess.CompletedProcess(command, 0, "123_1|RUNNING|node1\n", "")
        assert command[command.index("--jobs") + 1] == "123"
        return subprocess.CompletedProcess(
            command, 0,
            "123_1|RUNNING|0:0\n123_2|TIMEOUT|0:9\n123_2.batch|FAILED|1:0\n", "",
        )

    result = query_job(run, "123_2")
    assert (result.state, result.exit_code, result.source) == ("TIMEOUT", "0:9", "sacct")
