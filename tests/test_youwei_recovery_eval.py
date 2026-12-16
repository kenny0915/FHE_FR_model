import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from youwei_works.record_index import scan_labels
from youwei_works.evaluate_verification import BinPairs, evaluate, score_pairs, load_evaluation_model, normalize_embeddings
from youwei_works.calibrate_bn import calibrate_cyclic_bn, scale_residual_gates
from youwei_works.cyclic_model import CyclicQATNet


@pytest.mark.parametrize('directory', [False, True])
def test_record_scan_keeps_real_labels_with_optional_directory(directory):
    class Reader:
        _keys = np.array([0, 1, 2, 3, 4]) if directory else np.array([1, 2, 3, 4])

        def read_ir_header(self, key):
            if key == 0:
                if not directory:
                    raise KeyError(key)
                return SimpleNamespace(flag=2, label=np.array([5, 7]))
            return SimpleNamespace(flag=0, label=(key-1)//2)

    indices, labels = scan_labels(Reader(), progress=False)
    np.testing.assert_array_equal(indices, [1, 2, 3, 4])
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])


def test_bin_decode_is_rgb_without_resize(tmp_path):
    bgr = np.zeros((112, 112, 3), np.uint8)
    bgr[..., 2] = 255
    ok, encoded = cv2.imencode('.png', bgr)
    assert ok
    path = tmp_path/'faces.bin'
    with path.open('wb') as stream:
        pickle.dump(([encoded.tobytes()]*2, [True]), stream)
    dataset = BinPairs(path)
    assert dataset[0].shape == (3, 112, 112)
    torch.testing.assert_close(dataset[0][:, 0, 0], torch.tensor([1., -1., -1.]))


def test_scoring_learns_threshold_on_train_fold_only():
    # Fold 0's negatives are indistinguishable from positives. They must not
    # change the threshold selected from the remaining separable pairs.
    embeddings = np.array([[1., 0.], [1., 0.]]*4 +
                          [[1., 0.], [-1., 0.]]*4)
    labels = np.array([True, False, True, True, False, False, False, False])
    result = score_pairs(embeddings, labels, folds=4)
    assert result['fold_threshold'][0] == .01
    assert result['fold_accuracy'][0] == .5
    with pytest.raises(ValueError, match='finite unit'):
        score_pairs(embeddings*np.nan, labels, folds=4)


def test_invalid_features_get_no_accuracy():
    class BadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Identity()])

        def forward(self, images):
            return self.blocks[0](images).mean((2, 3))*float('nan')

    class Pairs(torch.utils.data.Dataset):
        labels = np.array([True]*10)

        def __len__(self):
            return 20

        def __getitem__(self, index):
            return torch.ones(3, 112, 112)

    result = evaluate(BadModel(), Pairs(), device=torch.device('cpu'),
                      batch_size=4, workers=0)
    assert not result['valid'] and result['accuracy'] is None
    assert result['nonfinite_embeddings'] == 20


def test_finite_large_embedding_normalization_does_not_overflow_or_change_normal_scores():
    ordinary=torch.tensor([[1.,2.,3.],[.2,-.4,.3]])
    large=torch.tensor([[1e30,-2e30,3e30]])
    vectors=torch.cat((ordinary,large,torch.zeros(1,3),torch.full((1,3),float('nan'))))
    normalized,overflows=normalize_embeddings(vectors)
    assert overflows==1 and torch.isfinite(large).all() and not torch.isfinite(large.norm())
    torch.testing.assert_close(normalized[:2],torch.nn.functional.normalize(ordinary,dim=1),rtol=0,atol=0)
    torch.testing.assert_close(normalized[2],torch.nn.functional.normalize(large.double(),dim=1).float()[0],rtol=0,atol=0)
    torch.testing.assert_close(normalized[:3].norm(dim=1),torch.ones(3))
    assert normalized[3].eq(0).all() and not torch.isfinite(normalized[4]).all()


def test_pilot_cap_is_saved_and_scheduler_uses_capped_length(tmp_path):
    out = tmp_path/'pilot'
    subprocess.run([sys.executable, '-m', 'youwei_works.train_cyclic_qat',
                    '--smoke', '--device', 'cpu', '--stage', 'cyclic',
                    '--epochs', '2', '--batch-size', '2', '--smoke-steps', '3',
                    '--steps-per-epoch', '1', '--bn-calibration-images', '4', '--output', str(out)],
                   cwd=Path(__file__).resolve().parents[1], check=True,
                   capture_output=True, text=True)
    checkpoint = torch.load(out/'last.pt', map_location='cpu', weights_only=True)
    assert checkpoint['step'] == 2 and checkpoint['steps_per_epoch'] == 1
    assert checkpoint['dataset_size'] == 6
    assert checkpoint['scheduler']['T_max'] == 2
    metrics = [json.loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
    assert [row['step'] for row in metrics] == [1, 2]
    assert metrics[-1]['lr'] == 0
    assert json.loads((out/'bn_calibration.json').read_text())['images'] == 4
    assert (out/'student_calibrated.pt').is_file()


def test_sequential_bn_calibration_preserves_parameters_and_folded_forward():
    torch.manual_seed(7)
    model = CyclicQATNet(arch_config='c8d2p16k3bs', qat_enabled=False).eval()
    parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
    images = torch.rand(8, 3, 112, 112)*2-1
    report = calibrate_cyclic_bn(model, images)
    assert report['images'] == 8
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, parameters[name], atol=0, rtol=0)
    peaks = []
    handles = [block.register_forward_hook(lambda m, i, out: peaks.append(float(out.abs().max())))
               for block in model.blocks]
    with torch.no_grad():
        assert torch.isfinite(model(images)).all()
    for handle in handles:
        handle.remove()
    np.testing.assert_allclose(peaks, [row['max_abs'] for row in report['blocks']], rtol=1e-5)
    model.set_qat(True)
    with pytest.raises(ValueError, match='before QAT'):
        calibrate_cyclic_bn(model, images)


def test_residual_gate_scaling_only_changes_plaintext_parameter():
    model = CyclicQATNet(arch_config='c8d2p16k3bs', qat_enabled=False)
    before = [block.gate.sigmoid().detach().clone() for block in model.blocks]
    scale_residual_gates(model, .5)
    for block, gain in zip(model.blocks, before):
        torch.testing.assert_close(block.gate.sigmoid(), gain*.5)
    with pytest.raises(ValueError):
        scale_residual_gates(model, 0)


def test_evaluator_preserves_saved_qat_and_supports_explicit_ptq(tmp_path):
    model = CyclicQATNet(arch_config='c8d2p16k3bs', qat_enabled=True).eval()
    path = tmp_path/'qat.pt'
    torch.save({**model.export_metadata(), 'state_dict': model.state_dict()}, path)
    restored, _ = load_evaluation_model(path, 'cyclic')
    assert restored.qat_enabled
    assert all(block.qat_enabled for block in restored.blocks)
    restored.eval()
    images = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        torch.testing.assert_close(restored(images), model(images), atol=0, rtol=0)
    disabled, _ = load_evaluation_model(path, 'cyclic', 'off')
    assert not disabled.qat_enabled
    disabled.set_qat(False)
    fp_path = tmp_path/'fp.pt'
    torch.save({**disabled.export_metadata(), 'state_dict': disabled.state_dict()}, fp_path)
    ptq, _ = load_evaluation_model(fp_path, 'cyclic', 'on')
    assert ptq.qat_enabled
