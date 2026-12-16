import copy
from dataclasses import replace
import pytest
import torch
from youwei_works.cyclic_model import CyclicQATNet,load_checkpoint
from youwei_works.fft_qat import CKKSChannelCodec,ScaleBudget,packed_pointwise
from youwei_works.encoded_skip_qat import EncodingPolicy,EncodedSkipQATNet
from youwei_works.verify_integer_export import verify
from youwei_works.ijbc_target import assess
from youwei_works.progressive_recovery import ProgressiveStudent,teacher_features

torch.set_num_threads(1)


def make_model(folded=False):
    torch.manual_seed(83)
    source=CyclicQATNet(arch_config='c8d2p16k3bs',budget=ScaleBudget(6,16,10,32))
    with torch.no_grad():
        for b in source.blocks:
            b.s0.copy_(torch.linspace(.83,1.13,8));b.s1.copy_(torch.linspace(.12,.27,8))
            b.pw2.weight.copy_(3.5*torch.eye(8)[:,:,None,None])
            for bn in (b.bn1,b.bn2,b.bn3):bn.bias.uniform_(-.01,.01)
    return EncodedSkipQATNet.from_model(source,EncodingPolicy(folded_dw=folded))


@pytest.mark.parametrize('folded',[False,True])
def test_all_trunk_masks_and_biases_match_explicit_encoding_and_dw_count(folded):
    model=make_model(folded).train();b=model.blocks[1]
    x,prev=torch.randn(2,8,8,8),torch.randn(2,8,8,8)
    params=b.effective_parameters();q=lambda v,s:CKKSChannelCodec.quantize(v,s)
    m=x*q(b.s0[None,:],2**8).view(1,8,1,1)+prev*q(b.s1[None,:],2**8).view(1,8,1,1)
    biases={n:q(v[1][None,:],2**32).flatten() for n,v in params.items()}
    if folded:
        u=b.dw(x,q((params['dw'][0]*b.s0[:,None]).T,2**24).T)
        u=u+b.dw(prev,q((params['dw'][0]*b.s1[:,None]).T,2**24).T)+biases['dw'][None,:,None,None]
    else:u=b.dw(m,q(params['dw'][0].T,2**16).T,biases['dw'])
    g=packed_pointwise(u,params['pw1'][0],biases['pw1'],2**6)
    expected=m+packed_pointwise(u*g,params['pw2'][0],biases['pw2'],2**2)
    calls=[];hook=b.dw.register_forward_hook(lambda *_:calls.append(1))
    actual=b(x,prev);hook.remove()
    assert len(calls)==(2 if folded else 1)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual.square().mean().backward()
    for p in (b.s0,b.s1,b.dw.weight,b.pw1.weight,b.pw2.weight,b.bn1.bias,b.bn2.bias,b.bn3.bias):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0


@pytest.mark.parametrize('folded',[False,True])
def test_complete_integer_payload_strict_reload_and_corruption(folded,tmp_path):
    model=make_model(folded).eval();image=torch.randn(1,3,112,112)
    payload=model.integer_payload()
    assert len(payload['layers'])==2*(9 if folded else 8)
    assert verify(model,payload)['passed']
    path=tmp_path/'student.pt';saved={**model.export_metadata(),'state_dict':model.state_dict()}
    torch.save(saved,path);loaded,_=load_checkpoint(path)
    torch.testing.assert_close(loaded.eval()(image),model(image),atol=0,rtol=0)
    bad=copy.deepcopy(payload);bad['layers']['blocks.0.bias.dw']['coefficients'][0,0]+=1
    with pytest.raises(ValueError,match='integer mismatch'):verify(model,bad)
    saved['encoding_policy']['skip_bits']=7;saved['encoding_policy']['dw_bits']=17
    torch.save(saved,path)
    with pytest.raises(ValueError,match='metadata'):load_checkpoint(path)


def test_folded_variant_preserves_float_equivalence_and_progressive_endpoint():
    one=make_model(False).eval();one.set_qat(False)
    two=EncodedSkipQATNet.from_model(one,replace(one.encoding_policy,folded_dw=True)).eval()
    image=torch.randn(2,3,112,112)
    torch.testing.assert_close(one(image),two(image),rtol=1e-5,atol=1e-6)
    _,states=teacher_features(one,image)
    one.set_qat(True)
    with torch.no_grad():out,loss,peaks=ProgressiveStudent(one,allow_qat=True)(image,states,1.)
    torch.testing.assert_close(out,one(image),atol=0,rtol=0)
    assert torch.isfinite(loss).all() and torch.isfinite(peaks).all()


def test_weight_budget_is32_including_skip_and_target_rejects_omissions():
    m=make_model();r={**m.export_metadata(),'target':'IJBC','complete':True,
        'counts':dict(source_images=469375,augmented_embeddings=938750,invalid_sources=7,
                      sources_with_nonfinite_view=7,nonfinite_augmented_embeddings=7),
        'pairs':15658489,'zero_templates':0,'valid_unmodified_embeddings':False,'tar_at_far':None,
        'zero_invalid_source_diagnostic_tar_at_far':{'0.0001':{'tar_percent':96.04,'actual_far':.000099}},
        'checkpoint_sha256':'fixture'}
    assert assess(r,required_weight_scale_bits=32)['target_achieved']
    assert not assess(r,required_weight_scale_bits=28)['target_achieved']
    r['encoding_scope']['covered'].remove('trunk.biases')
    assert not assess(r,required_weight_scale_bits=32)['target_achieved']
    for kwargs in ({'skip_bits':0},{'dw_bits':15},{'bias_bits':0},{'folded_dw':1}):
        with pytest.raises(ValueError):EncodingPolicy(**kwargs)


def test_smoke_audit_requires_actual_skip_updates_and_frozen_endpoints():
    from youwei_works.audit_encoded_skip import audit_smoke
    model=make_model();initial={**model.export_metadata(),'state_dict':copy.deepcopy(model.state_dict())}
    smoke=copy.deepcopy(initial);smoke['step']=2;smoke['state_dict']['blocks.0.s0']+=.001
    status={'steps':2,'smoke_only':True,'skipped_gradient_batches':0}
    assert audit_smoke(initial,smoke,status)['passed']
    bad=copy.deepcopy(smoke);bad['state_dict']['conv1.weight']+=1
    with pytest.raises(ValueError,match='frozen endpoints'):audit_smoke(initial,bad,status)
    bad=copy.deepcopy(smoke);bad['state_dict']['blocks.0.s0'][0]=float('nan')
    with pytest.raises(ValueError,match='nonfinite'):audit_smoke(initial,bad,status)
    with pytest.raises(ValueError,match='smoke-only'):audit_smoke(initial,smoke,{**status,'smoke_only':False})


def test_folded_fallback_waits_for_complete_matched_serial_result(tmp_path):
    import hashlib
    from youwei_works.audit_encoded_skip import fallback_needed
    path=tmp_path/'student.pt';path.write_bytes(b'checkpointfixture')
    report={**make_model().export_metadata(),'target':'IJBC','complete':True,
        'counts':dict(source_images=469375,augmented_embeddings=938750,invalid_sources=7,
                      sources_with_nonfinite_view=7,nonfinite_augmented_embeddings=7),
        'pairs':15658489,'zero_templates':0,'valid_unmodified_embeddings':False,'tar_at_far':None,
        'zero_invalid_source_diagnostic_tar_at_far':{'0.0001':{'tar_percent':95.99,'actual_far':.000099}},
        'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    assert fallback_needed(report,assess(report,required_weight_scale_bits=32),path)
    report['zero_invalid_source_diagnostic_tar_at_far']['0.0001']['tar_percent']=96.04
    assert not fallback_needed(report,assess(report,required_weight_scale_bits=32),path)
    with pytest.raises(ValueError,match='mismatch'):fallback_needed(report,{},path)
    report['complete']=False
    with pytest.raises(ValueError,match='full QAT'):fallback_needed(report,assess(report,required_weight_scale_bits=32),path)
    report['complete']=True;report['counts']['invalid_sources']=50
    with pytest.raises(ValueError,match='other checks'):fallback_needed(report,assess(report,required_weight_scale_bits=32),path)
