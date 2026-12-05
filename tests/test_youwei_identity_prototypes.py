import hashlib

import pytest
import torch
from torch.nn import functional as F

from youwei_works.identity_prototypes import (
    FORMAT, build_prototypes, load_prototypes, mapped_labels, prototype_loss, verify_label_index,
)


def test_prototypes_use_identity_means_and_exclude_singletons():
    x = torch.tensor([[2., 0.], [0., 1.], [-1., 0.], [0., -2.], [5., 1.]])
    result = build_prototypes(x, torch.tensor([2, 2, 7, 7, 9]), class_count=12)
    torch.testing.assert_close(result['prototypes'], torch.tensor([[1., 1.], [-1., -1.]])/2**.5)
    assert result['source_counts'].tolist() == [2, 2]
    assert mapped_labels(torch.tensor([-1, 2, 7, 9, 20]), result['class_map']).tolist() == [-1, 0, 1, -1, -1]
    with pytest.raises(ValueError):
        build_prototypes(x, torch.arange(5))


def test_frozen_prototype_loss_has_finite_student_gradients_and_ignores_unknown_labels():
    x = torch.tensor([[.2, .7], [.8, -.2], [.1, -.9]], requires_grad=True)
    prototypes = torch.eye(2, requires_grad=True)
    targets = torch.tensor([1, 0, -1])
    value = prototype_loss(x, targets, prototypes, .2, 32.)
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(x.grad).all()
    assert x.grad[:2].abs().sum() > 0 and torch.count_nonzero(x.grad[2]) == 0
    assert prototypes.grad is None
    logits = F.normalize(x[:2].detach(), dim=1)
    logits[torch.arange(2), targets[:2]] -= .2
    torch.testing.assert_close(value, F.cross_entropy(logits*32, targets[:2]))


def test_distributed_masked_loss_normalization_matches_global_gradient():
    torch.manual_seed(91)
    x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    prototypes = F.normalize(torch.randn(4, 3), dim=1)
    labels = torch.tensor([0, -1, 2, 1, 3])
    global_loss = prototype_loss(x, labels, prototypes, scale=4.)
    gradient = torch.autograd.grad(global_loss, x)[0]
    split_loss = (prototype_loss(x[:2], labels[:2], prototypes, scale=4., global_count=4, world_size=2)
                  + prototype_loss(x[2:], labels[2:], prototypes, scale=4., global_count=4, world_size=2))/2
    torch.testing.assert_close(split_loss, global_loss)
    torch.testing.assert_close(torch.autograd.grad(split_loss, x)[0], gradient)
    empty = prototype_loss(x, torch.full((5,), -1), prototypes, global_count=0)
    assert empty == 0 and empty.requires_grad


def test_prototype_loader_rejects_wrong_teacher_and_keeps_classifier_outside_backbone(tmp_path):
    path = tmp_path/'prototypes.pt'
    torch.save({'format': FORMAT, 'teacher_sha256': 'original', 'prototypes': torch.eye(2),
                'class_map': torch.tensor([0, -1, 1]), 'class_ids': torch.tensor([0, 2]),
                'source_counts': torch.tensor([2, 2])}, path)
    prototypes, mapping, metadata = load_prototypes(path, 'original', 'cpu')
    assert not prototypes.requires_grad and 'prototypes' not in metadata
    assert mapping.tolist() == [0, -1, 1] and metadata['sha256']
    with pytest.raises(ValueError, match='exact floating teacher'):
        load_prototypes(path, 'another', 'cpu')
    label_index = tmp_path/'labels.npz'
    label_index.write_bytes(b'original training identity order')
    provenance = dict(training_labels_sha256=hashlib.sha256(label_index.read_bytes()).hexdigest())
    verify_label_index(provenance, label_index)
    label_index.write_bytes(b'reordered training identities')
    with pytest.raises(ValueError, match='another training label index'):
        verify_label_index(provenance, label_index)


def test_supervised_update_exports_only_the_same_dyadic_backbone():
    from youwei_works.cyclic_model import CyclicQATNet
    from youwei_works.dyadic_skip import DyadicSkipQATNet
    from youwei_works.fft_qat import ScaleBudget
    from youwei_works.weighted_sum_qat import WeightedSumPolicy
    torch.set_num_threads(1)
    source = CyclicQATNet(arch_config='c8d2p16k3bs', budget=ScaleBudget(2, 20, 6, 28), qat_enabled=True)
    model = DyadicSkipQATNet.from_model(source, WeightedSumPolicy(3)).train()
    model.freeze_skip_scalars()
    keys, before = set(model.state_dict()), model.fc.weight.detach().clone()
    prototypes = F.normalize(torch.randn(3, 512), dim=1)
    optimizer = torch.optim.SGD([v for v in model.parameters() if v.requires_grad], lr=.001)
    loss = prototype_loss(model(torch.randn(2, 3, 112, 112)), torch.tensor([0, 1]), prototypes)
    loss.backward()
    optimizer.step()
    assert set(model.state_dict()) == keys and not torch.equal(before, model.fc.weight)
    assert all('prototype' not in key for key in keys)
    assert model.export_metadata()['weighted_scale_budget'] == dict(
        skip_bits=3, dw_bits=17, pw1_bits=6, pw2_bits=2, total_bits=28)
    assert all(not p.requires_grad for block in model.blocks for p in (block.s0, block.s1))
