import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrain.core.iteration import WorkflowIterationError
from NepTrain.core.prediction import compare_predictions


@pytest.mark.parametrize("spin", [False, True])
def test_prediction_pairs_unequal_frames_and_full_virial(spin):
    frames = [Atoms("Fe"), Atoms("Fe2")]
    virial = np.arange(9, dtype=float).reshape(3, 3)
    forces = []
    magnetic_forces = []
    for count, frame in enumerate(frames, start=1):
        labels = np.arange(count * 3, dtype=float).reshape(count, 3)
        frame.calc = SinglePointCalculator(frame, energy=2.0 * count, forces=labels)
        frame.info["virial"] = count * virial
        forces.append(labels + count)
        if spin:
            frame.set_array("spin", np.ones_like(labels))
            frame.set_array("mforce", -labels)
            magnetic_forces.append(-labels + 2 * count)

    # NEP returns nine flat virial components, while labels can be 3 by 3.
    prediction = np.stack([virial, virial.T])
    if spin:
        prediction = prediction.reshape(2, 9)
    result = compare_predictions(
        frames, np.array([[3.0], [2.0]]), forces, prediction, magnetic_forces if spin else None
    )

    # Energies compare per frame after normalization. Forces weight each component.
    expected = {
        "energy_rmse": 1.0,
        "force_rmse": np.sqrt((1.0 + 2 * 4.0) / 3),
        "virial_rmse": np.sqrt(np.sum((virial - virial.T) ** 2) / 18),
    }
    units = {"energy": "eV/atom", "force": "eV/Å", "virial": "eV/atom"}
    if spin:
        expected["mforce_rmse"] = 2 * expected["force_rmse"]
        units["mforce"] = "eV/μB"
    assert result.metrics == pytest.approx(expected)
    assert {name: pair.unit for name, pair in result.comparisons.items()} == units
    np.testing.assert_array_equal(
        result.comparisons["virial"].reference, np.tile(virial.ravel(), 2)
    )

    if spin:
        with pytest.raises(WorkflowIterationError, match="magnetic force predictions"):
            compare_predictions(frames, np.array([3.0, 2.0]), forces, prediction)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("energy", "energy prediction count is 1"),
        ("forces", "predicted force frame 0"),
        ("magnetic_forces", "predicted mforce frame 0"),
        ("virial_per_atom", "predicted virial has shape"),
    ],
)
def test_prediction_rejects_misaligned_frames(field, message):
    frames = [Atoms("Fe"), Atoms("Fe2")]
    blocks = [np.zeros((len(frame), 3)) for frame in frames]
    for frame, block in zip(frames, blocks):
        frame.calc = SinglePointCalculator(frame, energy=0.0, forces=block)
        frame.info["virial"] = np.zeros((3, 3))
        frame.set_array("spin", np.ones_like(block))
        frame.set_array("mforce", block)
    predictions = dict(
        energy=np.zeros(2), forces=blocks, magnetic_forces=blocks,
        virial_per_atom=np.zeros((2, 9)),
    )
    if field == "energy":
        predictions[field] = np.zeros(1)
    elif field == "virial_per_atom":
        predictions[field] = np.zeros((1, 18))
    else:
        predictions[field] = blocks[::-1]
    with pytest.raises(WorkflowIterationError, match=message):
        compare_predictions(frames, **predictions)


def test_single_frame_prediction_accepts_unbatched_arrays():
    frame = Atoms("Fe2")
    force = np.arange(6.0).reshape(2, 3)
    frame.calc = SinglePointCalculator(frame, energy=4.0, forces=force)
    frame.info["virial"] = np.arange(9.0).reshape(3, 3)
    evaluation = compare_predictions(
        [frame], np.array(4.0), force, frame.info["virial"] / 2
    )
    assert evaluation.metrics == {"energy_rmse": 0.0, "force_rmse": 0.0, "virial_rmse": 0.0}


def test_six_component_virial_preserves_shear_order_and_tensor_weight():
    frames = [Atoms("Fe2"), Atoms("Fe")]
    tensor = np.array([[1., 6., 5.], [6., 2., 4.], [5., 4., 3.]])
    for frame in frames:
        frame.info["virial"] = len(frame) * tensor
        frame.calc = SinglePointCalculator(frame, energy=0.0, forces=np.zeros((len(frame), 3)))
    # Only yz differs on frame zero. Both off-diagonal entries contribute.
    predictions = [np.array([1., 2., 3., 7., 5., 6.]), tensor.ravel()]
    result = compare_predictions(frames, np.zeros(2), [f.get_forces() for f in frames], predictions)
    assert result.metrics["virial_rmse"] == pytest.approx(np.sqrt(2 * 3.0**2 / 18))
    np.testing.assert_array_equal(
        result.comparisons["virial"].predicted[:9], [1., 6., 5., 6., 2., 7., 5., 7., 3.]
    )
