import json
from collections import Counter
from pathlib import Path

import pytest

import config
from model.recover_resnet import quality_gate, selection_key


def test_always_forged_cannot_pass_selection_gate():
    collapse = dict(balanced_accuracy=.5, roc_auc=.51, bona_fide_recall=0, forged_recall=1, mean_loss=.69)
    useful = dict(balanced_accuracy=.7, roc_auc=.75, bona_fide_recall=.6, forged_recall=.8, mean_loss=.6)
    assert not quality_gate(collapse)
    assert quality_gate(useful) and selection_key(useful) > selection_key(collapse)


def test_layer4_finetuning_preserves_batchnorm_and_frozen_gradients():
    import torch
    from torchvision.models import resnet18
    from model.train_resnet import set_training_mode
    model = resnet18(weights=None)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    model.fc = torch.nn.Linear(512, 2)
    set_training_mode(model, False)
    before = model.layer4[0].bn1.running_mean.clone()
    model(torch.rand(2, 3, 64, 64)).sum().backward()
    assert torch.equal(before, model.layer4[0].bn1.running_mean)
    assert model.layer4[0].conv1.weight.grad is not None
    assert model.layer3[0].conv1.weight.grad is None


def test_release_fixture_cohorts_are_source_disjoint_and_audited():
    """The demo cohort and the frozen final cohort must share no source family."""
    if not config.SIDTD_REPLAY_CATALOG.is_file():
        pytest.skip('Release fixture package unavailable')
    rows = json.loads(config.SIDTD_REPLAY_CATALOG.read_text(encoding='utf-8'))
    cohorts = {}
    for row in rows:
        assert row['split'] in {'validation', 'test'}, 'training rows must never ship as fixtures'
        for source in [row['base_document_id'], *row['sources']]:
            assert cohorts.setdefault(source, row['cohort']) == row['cohort']
    pools = Counter((row['cohort'], row['pool']) for row in rows)
    for cohort in ('validation', 'final'):
        assert pools[(cohort, 'control')] >= 1 and pools[(cohort, 'forged')] == 25
        assert pools[(cohort, 'biometric')] >= 2 and pools[(cohort, 'reuse')] >= 2
    assert len({row['sha256'] for row in rows}) == len(rows), 'fixtures must not repeat content'

    audit = json.loads((config.RELEASE_FIXTURE_DIR / 'audit' / 'near_duplicate_audit.json')
                       .read_text(encoding='utf-8'))
    assert audit['passed'], audit['unexpected_same_content_pairs']
    assert not audit['exact_sha256_duplicates']
    assert not audit['shared_source_group_across_cohorts']


def test_research_generator_and_memory_only_selfie(tmp_path):
    if not config.SIDTD_REPLAY_CATALOG.is_file():
        pytest.skip('Optional research dataset unavailable')
    from simulator.traffic_generator import generate_traffic
    from simulator.research_evidence import selfie_proxy
    events = generate_traffic('validation', output_dir=tmp_path, research_documents=True)
    assert len(events) == 255
    legit = next(e for e in events if e['attack_type'] == 'legitimate')
    before = set(tmp_path.rglob('*'))
    proxy = selfie_proxy(legit)
    assert proxy and set(tmp_path.rglob('*')) == before
    # Evaluation truth is irrelevant to the image adapter and is stripped by pipeline.
    assert selfie_proxy(legit | {'attack_type': 'forged', 'attack_variant': 'HARD'}) == proxy
    assert len([e for e in events if e['attack_type'] == 'biometric']) == 20


def test_dominant_document_portrait_and_ambiguous_selfie():
    import numpy as np
    import torch
    from PIL import Image
    from detectors.face_verification import _one_face
    class Detector:
        def detect(self, image):
            return np.array([[10,10,210,210], [220,10,280,70]]), [.99,.99]
        def extract(self, image, boxes, save_path):
            assert save_path is None and len(boxes) == 1
            return torch.zeros(1, 3, 160, 160)
    picture = Image.new('RGB', (320,320))
    assert _one_face(Detector(), picture, 'document')[1] is None
    assert _one_face(Detector(), picture, 'selfie')[0] is None


def test_native_sampling_preserves_pixel_only_shared_inference():
    import torch
    from PIL import Image
    from model.document_views import native_views, logits_for_images
    picture = Image.new('RGB', (900, 700), 'white')
    views = native_views(picture)
    assert views.shape == (9, 3, 224, 224)
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.stack([x.mean((1,2,3)), -x.mean((1,2,3))], dim=1)
    assert torch.allclose(logits_for_images(Model(), views[None]), Model()(views).mean(0)[None])


def test_final_seed_rejects_observed_and_repeated_values(tmp_path, monkeypatch):
    from evaluation.final_seed import reserve_seed
    monkeypatch.setattr(config, 'OUTPUT_DIR', tmp_path)
    with pytest.raises(ValueError, match='observed'):
        reserve_seed(90909, 'test-run', 'snapshot')
    assert reserve_seed(123456001, 'test-run', 'snapshot') == 123456001
    with pytest.raises(ValueError, match='observed'):
        reserve_seed(123456001, 'test-run', 'snapshot')


def test_actual_document_and_facenet_complete_validation_can_allow(tmp_path):
    if not config.SIDTD_REPLAY_CATALOG.is_file() or not config.DOCUMENT_MODEL_PATH.is_file() or not config.FACENET_WEIGHTS_PATH.is_file():
        pytest.skip('Optional research models/dataset unavailable')
    from simulator.traffic_generator import generate_traffic
    from simulator.research_evidence import selfie_proxy
    from pipeline import process_attempt
    from db.database import connect
    events = generate_traffic('validation', output_dir=tmp_path, research_documents=True)
    events = [e for e in events if e['attack_type'] == 'legitimate'][:3]
    conn = connect(':memory:')
    results = [process_attempt(e, conn, Path(e['document_path']).read_bytes(), 'document.jpg', selfie_proxy(e)) for e in events]
    assert all(r['evidence_json']['document']['cnn_probability'] is not None for r in results)
    assert any(r['face_verdict'] == 'MATCH' and r['decision'] == 'ALLOW' for r in results)
    assert conn.execute('select count(*) from attempts').fetchone()[0] == 3
    conn.close()
