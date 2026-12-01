import errno
import json
import os

import pytest
from ase import Atoms

from NepTrain.core.content_addressing import file_sha256
from NepTrain.core.dft.toy import ToyTeacher
from NepTrain.core.iteration import GenerationPlan, StageContext, StageOutcome, WorkflowIterationError
from NepTrain.core.label_stage import LabelStage, dft_receipt, merge_label_batches
from NepTrain.core.labeling import LabelResult
from NepTrain.core.persistence import atomic_write_json
from NepTrain.core.scientific_data import bind_labeled_frames_to_inputs
from NepTrain.core.xyz import read_atoms, write_extxyz


@pytest.mark.parametrize("frame_id,receipt_id,accepted", [
    (None, None, False), (None, "expected", True), ("expected", None, True),
    ("wrong", "expected", False), ("expected", "wrong", False),
])
def test_coverage_requires_positive_evidence_of_protocol(tmp_path, frame_id, receipt_id, accepted):
    frame = Atoms("Fe", cell=[4, 4, 4], pbc=True)
    labeled = ToyTeacher("ordinary").label(frame)
    ids = bind_labeled_frames_to_inputs([frame], [labeled])
    if frame_id:
        labeled.info["neptrain_dft_protocol_sha256"] = frame_id
    path = tmp_path / "labels.xyz"
    write_extxyz(path, [labeled])
    receipt = {"origin": "dft", "backend": "vasp", "input_structure_ids": ids, "labels_sha256": file_sha256(path)}
    if receipt_id:
        receipt["dft_protocol_sha256"] = receipt_id
    artifacts = {"labeled": path, "label_provenance": atomic_write_json(tmp_path / "receipt.json", receipt)}
    if accepted:
        assert list(dft_receipt(artifacts, backend="vasp", protocol="expected")) == ids
        if receipt_id == "expected":
            receipt["project_dft_protocol_sha256"] = "frozen-project"
            atomic_write_json(artifacts["label_provenance"], receipt)
            assert list(dft_receipt(artifacts, backend="vasp", protocol="frozen-project")) == ids
    else:
        with pytest.raises(WorkflowIterationError):
            dft_receipt(artifacts, backend="vasp", protocol="expected")


def test_inconsistent_batch_provenance_preserves_previous_labels(tmp_path):
    frames = [Atoms("Fe", positions=[[x, 0, 0]], cell=[4, 4, 4], pbc=True) for x in (0, 1)]
    source = tmp_path / "selected-input.xyz"
    write_extxyz(source, frames)
    context = StageContext(1, tmp_path, GenerationPlan(1, 0, 2), {"selected_input": source}, {})
    teacher = ToyTeacher("ordinary")
    outcomes = []
    for index, frame in enumerate(frames):
        labeled = teacher.label(frame)
        bind_labeled_frames_to_inputs([frame], [labeled])
        path = tmp_path / f"batch-{index}.xyz"
        write_extxyz(path, [labeled])
        receipt = atomic_write_json(tmp_path / f"batch-{index}.json", {
            "backend": "model", "origin": "model", "model_sha256": str(index) * 64,
        })
        outcomes.append(StageOutcome({"labeled": path, "label_provenance": receipt}, {"backend": "model"}))

    output = tmp_path / "selected-labels.xyz"
    output.write_bytes(b"previous labels")
    with pytest.raises(WorkflowIterationError, match="inconsistent provenance"):
        merge_label_batches(context, outcomes, default_backend="model")
    assert output.read_bytes() == b"previous labels"


def test_empty_selection_replaces_old_labels(tmp_path):
    source = tmp_path / "selected-input.xyz"
    source.touch()
    previous = tmp_path / "previous-labels.xyz"
    previous.write_bytes(b"accepted labels")
    output = tmp_path / "selected-labels.xyz"
    os.link(previous, output)
    stage = LabelStage({"backend": "vasp"}, tmp_path, False, lambda *_: pytest.fail("empty input"))
    context = StageContext(1, tmp_path, GenerationPlan(1, 0, 1), {"selected_input": source}, {})
    outcome = stage.run(context)

    assert output.read_bytes() == b""
    assert previous.read_bytes() == b"accepted labels"
    assert outcome.metrics["labeled_count"] == 0
    assert dft_receipt(outcome.artifacts, backend="vasp") == {}


@pytest.mark.parametrize(
    "damage", ["missing_labels", "missing_receipt", "invalid_json", "wrong_root", "bad_xyz", "io_error"]
)
def test_cached_label_damage_keeps_valid_siblings(tmp_path, monkeypatch, damage):
    frames = [Atoms("Fe", positions=[[i, 0, 0]], cell=[5, 5, 5], pbc=True) for i in range(2)]
    for index, frame in enumerate(frames):
        frame.info["scenario_attempt_id"] = f"attempt-{index}"
    source = tmp_path / "selected-input.xyz"
    selection = tmp_path / "selection.json"
    write_extxyz(source, frames)
    atomic_write_json(selection, {"base_count": 1})
    context = StageContext(
        1, tmp_path, GenerationPlan(1, 0, 1, max_extra_selected=1),
        {"selected_input": source, "selection_result": selection, "coverage_features": tmp_path / "coverage"},
        {},
    )
    calls = []

    def label(request, backend):
        inputs = read_atoms(request.source, index=":")
        labels = [ToyTeacher("ordinary").label(frame) for frame in inputs]
        bind_labeled_frames_to_inputs(inputs, labels)
        write_extxyz(request.output_file, labels)
        calls.extend(frame.info["scenario_attempt_id"] for frame in inputs)
        return LabelResult(backend, request.output_file, tuple(labels), {
            "backend": backend, "origin": "dft", "dft_protocol_sha256": request.settings["dft_protocol_sha256"],
        })

    stage = LabelStage({"backend": "vasp", "structures_per_job": 1}, tmp_path, False, label)
    assert stage.run(context).metrics["labeled_count"] == 2
    batch = next(tmp_path.glob("batch-000000-*"))
    receipt = batch / "label-provenance.json"
    if damage == "missing_labels":
        (batch / "selected-labels.xyz").unlink()
    elif damage == "missing_receipt":
        receipt.unlink()
    elif damage == "invalid_json":
        receipt.write_text("{")
    elif damage == "wrong_root":
        receipt.write_text("[]")
    elif damage == "bad_xyz":
        labels = batch / "selected-labels.xyz"
        labels.write_text("1\nProperties=species:S:1:pos:R:3\n")
        record = json.loads(receipt.read_text())
        record["labels_sha256"] = file_sha256(labels)
        atomic_write_json(receipt, record)
    else:
        def unavailable(*args, **kwargs):
            raise OSError(errno.EIO, "fixture read error")

        monkeypatch.setattr("NepTrain.core.label_stage.read_atoms", unavailable)
        with pytest.raises(OSError, match="fixture read error"):
            stage.run(context)
        assert calls == ["attempt-0", "attempt-1"]
        return

    outcome = stage.run(context)
    assert calls == ["attempt-0", "attempt-1"]
    assert outcome.metrics["failed_frame_indices"] == [0]
    assert outcome.metrics["labeled_count"] == 1
    assert list(dft_receipt(outcome.artifacts, backend="vasp").values()) == ["attempt-1"]
    failures = json.loads(outcome.artifacts["label_failures"].read_text())["failures"]
    assert [failure["frame_indices"] for failure in failures] == [[0]]
