import ast
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import sklearn
from skimage import transform as trans

from youwei_works.evaluate_ijbc import (
    ALIGNMENT, IJBCImages, aggregate_templates, aligned_rgb, pair_scores,
    prepare_features, score_extraction, tar_report,
)
from youwei_works.ijbc_target import assess


def legacy_functions():
    path = Path(__file__).resolve().parents[1]/'eval_ijbc.py'
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
             n.name in ('image2template_feature', 'replace_nonfinite', 'verification')]
    embedding = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Embedding')
    nodes.append(next(n for n in embedding.body if isinstance(n, ast.FunctionDef) and n.name == 'get'))
    tree.body = nodes
    scope = {'np': np, 'sklearn': sklearn, 'cv2': cv2, 'trans': trans}
    exec(compile(tree, str(path), 'exec'), scope)
    return scope


def test_alignment_matches_existing_evaluator_and_reader_is_rgb(tmp_path):
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (140, 150, 3), np.uint8)
    landmarks = ALIGNMENT+np.array([9.3, 7.5], np.float32)
    original_src = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366],
                             [33.5493, 92.3655], [62.7299, 92.2041]], np.float32)
    original_src[:, 0] += 8
    old = legacy_functions()['get'](SimpleNamespace(src=original_src, image_size=(112, 112)),
                                   image, landmarks)
    np.testing.assert_array_equal(aligned_rgb(image, landmarks), old[0])
    path = tmp_path/'red.png'
    red = np.zeros((112, 112, 3), np.uint8)
    red[:, :, 2] = 255
    assert cv2.imwrite(str(path), red)
    row = 'red.png '+' '.join(str(v) for v in ALIGNMENT.flatten())+' 0.99'
    rgb = IJBCImages(tmp_path, [row])[0].numpy()
    assert rgb.shape == (3, 112, 112) and rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb[:, 50, 50], [255, 0, 0])


def test_media_and_template_aggregation_matches_existing_evaluator():
    rng = np.random.default_rng(4)
    features = rng.normal(size=(11, 7)).astype(np.float32)
    templates = np.array([20, 10, 20, 30, 10, 20, 10, 20, 30, 10, 20])
    medias = np.array([1, 1, 3, 1, 1, 3, 7, 1, 4, 1, 3])
    old = legacy_functions()
    expected, expected_ids = old['image2template_feature'](features, templates, medias)
    actual, ids, zero = aggregate_templates(features, templates, medias)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-6)
    assert not zero.any()
    pairs = np.array([[10, 20, 0], [10, 30, 0], [20, 30, 0], [10, 10, 1]])
    np.testing.assert_allclose(pair_scores(actual, ids, pairs, chunk=3),
                               old['verification'](actual, ids, pairs[:, 0], pairs[:, 1]), atol=1e-14)
    with pytest.raises(ValueError, match='missing template'):
        pair_scores(actual, ids, np.array([[10, 999, 0]]))


def test_invalid_view_zeros_whole_source_and_counts_before_replacement():
    views = np.array([[[1., 2.], [3., 4.]], [[5., 6.], [np.inf, 1.]],
                      [[np.nan, 0.], [np.inf, 2.]], [[1., 0.], [-1., 0.]]], np.float32)
    weighted, bad, counts = prepare_features(views, np.full(4, .5, np.float32))
    np.testing.assert_array_equal(weighted, [[2, 3], [0, 0], [0, 0], [0, 0]])
    np.testing.assert_array_equal(bad, [False, True, True, True])
    assert counts['nonfinite_augmented_embeddings'] == 3
    assert counts['nonfinite_original_embeddings'] == 1
    assert counts['nonfinite_flip_embeddings'] == 2
    assert counts['sources_with_nonfinite_view'] == counts['nonfinite_fused_embeddings'] == 2
    assert counts['zero_fused_embeddings'] == 1 and counts['invalid_sources'] == 3
    with pytest.raises(ValueError, match='faceness'):
        prepare_features(views, np.full(4, np.nan))


def test_far_constraint_never_uses_nearest_point_above_requested_far():
    # One false positive would mean FAR=0.5, exceeding all requested points.
    points = tar_report(np.array([0, 0, 1, 1]), np.array([.9, .1, .95, .8]))
    for point in points.values():
        assert point['actual_far'] == 0
        assert point['tar_percent'] == 50


@pytest.mark.parametrize('has_invalid', [False, True])
def test_full_scoring_includes_last_shard_and_keeps_all_pairs(tmp_path, has_invalid):
    meta = tmp_path/'meta'
    meta.mkdir()
    rows = [f'{i}.png '+' '.join(map(str, ALIGNMENT.flatten()))+' 1' for i in range(5)]
    (meta/'ijbc_name_5pts_score.txt').write_text('\n'.join(rows)+'\n')
    (meta/'ijbc_face_tid_mid.txt').write_text('0.png 1 1\n1.png 1 1\n2.png 2 1\n3.png 2 2\n4.png 3 3\n')
    (meta/'ijbc_template_pair_label.txt').write_text('1 1 1\n2 2 1\n1 2 0\n1 3 0\n2 3 0\n')
    output = tmp_path/'output'
    output.mkdir()
    views = np.zeros((5, 2, 512), np.float32)
    views[:, :, 0] = 1
    views[2:4, :, 1] = 1
    if has_invalid:
        views[-1, 1, 0] = np.nan
    np.save(output/'views_rank_0.npy', views[:2])
    np.save(output/'views_rank_1.npy', views[2:])
    score_extraction(tmp_path, output, rows, 2, {'qat_enabled': True})
    report = json.loads((output/'report.json').read_text())
    assert report['counts']['source_images'] == 5
    assert report['counts']['augmented_embeddings'] == 10
    assert report['pairs'] == 5 and report['templates'] == 3
    assert report['counts']['nonfinite_augmented_embeddings'] == int(has_invalid)
    assert report['valid_unmodified_embeddings'] == (not has_invalid)
    assert (report['tar_at_far'] is None) == has_invalid
    assert (report['zero_invalid_source_diagnostic_tar_at_far'] is not None) == has_invalid
    assert len(np.load(output/'pair_scores.npy')) == 5
    manifest = (output/'invalid_sources.csv').read_text()
    assert ('4,4.png' in manifest) == has_invalid
    assert report['pairs_touching_templates_with_invalid_sources'] == (2 if has_invalid else 0)


def target_report(invalid=49, tar=96., actual_far=1e-4):
    return {'complete': True, 'target': 'IJBC', 'qat_enabled': True,
            'counts': {'source_images': 469375, 'augmented_embeddings': 938750,
                       'invalid_sources': invalid, 'sources_with_nonfinite_view': invalid,
                       'nonfinite_augmented_embeddings': 2*invalid},
            'pairs': 15658489, 'zero_templates': 0, 'valid_unmodified_embeddings': False,
            'tar_at_far': None, 'zero_invalid_source_diagnostic_tar_at_far': {
                '0.0001': {'tar_percent': tar, 'actual_far': actual_far}},
            'checkpoint_sha256': 'test'}


def test_ijbc_target_uses_tar_and_strictly_fewer_than_50_source_images():
    assert assess(target_report())['target_achieved']
    assert not assess(target_report(invalid=50))['target_achieved']
    assert not assess(target_report(tar=95.999))['target_achieved']
    assert not assess(target_report(actual_far=1.00001e-4))['target_achieved']
    report = target_report()
    report['qat_enabled'] = False
    assert not assess(report)['target_achieved']
    report['qat_enabled'] = True
    report['counts']['source_images'] -= 1
    assert not assess(report)['target_achieved']


def test_folded_target_requires_all_four_scale_factors_and_consistent_mask_scales():
    report = target_report(tar=96.1)
    assert not assess(report, required_weight_scale_bits=28)['target_achieved']
    report['weighted_scale_budget'] = dict(skip_bits=17, dw_bits=3, pw1_bits=6, pw2_bits=2, total_bits=28)
    report['folded_policy'] = dict(dw_bits=20, skip_bits=17)
    report['budget'] = dict(dw_bits=20, pw1_bits=6, pw2_bits=2, total_bits=28)
    assert assess(report, required_weight_scale_bits=28)['target_achieved']
    report['weighted_scale_budget']['skip_bits'] = 18
    assert not assess(report, required_weight_scale_bits=28)['target_achieved']
    report['weighted_scale_budget']['dw_bits'] = 2
    report['folded_policy']['skip_bits'] = 18
    assert assess(report, required_weight_scale_bits=28)['target_achieved']
    report['folded_policy']['dw_bits'] = 21
    assert not assess(report, required_weight_scale_bits=28)['target_achieved']


def test_unweighted_target_requires_three_factor_budget_and_fixed_skip():
    report = target_report(tar=96.1)
    report.update(skip_mode='current_plus_previous', skip_parameters=False,
                  budget=dict(pw2_bits=2, dw_bits=20, pw1_bits=6, total_bits=28))
    assert assess(report, required_weight_scale_bits=28)['target_achieved']
    report['skip_parameters'] = True
    assert not assess(report, required_weight_scale_bits=28)['target_achieved']
    report['skip_parameters'] = False
    report['budget']['dw_bits'] = 21
    assert not assess(report, required_weight_scale_bits=28)['target_achieved']


def test_float_recovery_gate_does_not_silently_accept_qat_weighted_or_partial_results():
    report = target_report(tar=96.1)
    report.update(qat_enabled=False, skip_mode='current_plus_previous', skip_parameters=False)
    assert assess(report, require_qat=False, require_unweighted_skip=True)['target_achieved']
    assert not assess(report)['target_achieved']
    for key, value in (('qat_enabled', True), ('skip_parameters', True), ('complete', False)):
        changed = {**report, key: value}
        assert not assess(changed, require_qat=False, require_unweighted_skip=True)['target_achieved']


def test_float_recovery_cli_records_failure_and_exits_before_qat(tmp_path):
    import subprocess
    import sys
    report = target_report(tar=95.)
    report.update(qat_enabled=False, skip_mode='current_plus_previous', skip_parameters=False)
    source, output = tmp_path/'report.json', tmp_path/'assessment.json'
    source.write_text(json.dumps(report))
    command = [sys.executable, '-m', 'youwei_works.ijbc_target', '--report', str(source),
               '--output', str(output), '--floating-recovery', '--require-unweighted-skip', '--require-pass']
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode == 3 and json.loads(output.read_text())['target_achieved'] is False
    report['zero_invalid_source_diagnostic_tar_at_far']['0.0001']['tar_percent'] = 96.1
    source.write_text(json.dumps(report))
    passed = subprocess.run(command, capture_output=True, text=True)
    assert passed.returncode == 0 and json.loads(output.read_text())['target_achieved'] is True
