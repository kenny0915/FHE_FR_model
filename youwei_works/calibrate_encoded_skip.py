"""Fit existing parameter coordinates for32-bit skip encoding using MS1M only."""
import argparse,copy,hashlib,json,os
from pathlib import Path
import torch
import torch.distributed as dist
from youwei_works.author_data import load_author_dataset_builder
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.encoded_skip_qat import EncodingPolicy,EncodedSkipQATNet
from youwei_works.fft_qat import ScaleBudget
from youwei_works.progressive_recovery import teacher_features
from youwei_works.quant_equalization import rescale_product_branch,rebase_qat_scale_budget
from youwei_works.search_weighted_sum_equalization import select_reciprocal_gain,compose_equalization,embedding_comparison
from youwei_works.train_cyclic_qat import atomic_save,cpu_state


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','adaface-repo','data-root','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--skip-bits',type=int,default=8)
    p.add_argument('--folded-dw',action='store_true')
    p.add_argument('--images',type=int,default=64)
    p.add_argument('--max-power',type=int,default=12)
    a=p.parse_args()
    policy=EncodingPolicy(skip_bits=a.skip_bits,dw_bits=24-a.skip_bits,folded_dw=a.folded_dw)
    if a.output.exists() or a.images<16: p.error('new output and at least16 calibration images required')
    rank,local,world=(int(os.environ.get(n,v)) for n,v in (('RANK','0'),('LOCAL_RANK','0'),('WORLD_SIZE','1')))
    torch.set_num_threads(1);torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if world>1: dist.init_process_group('gloo')
    try:
        teacher,source=load_checkpoint(a.checkpoint)
        if source['format']!='youwei-cyclic-qat-v1' or source['budget']['total_bits']!=32 or not teacher.qat_enabled:
            raise ValueError('use the verified original32-bit cyclic QAT teacher')
        teacher.cuda().eval().requires_grad_(False)
        # Establish the already-proven2/20/6 bilinear coordinates before
        # splitting the new32-bit budget. This preserves the old QAT lattice
        # only at this intermediate conversion, not after quantizing skips.
        base=copy.deepcopy(teacher)
        rebase=rebase_qat_scale_budget(base,ScaleBudget(2,20,6,28))
        parent_equalization=compose_equalization(source.get('equalization'),[
            {'block':i,'dw_gain':rebase['dw_gain'],'gate_gain':rebase['gate_gain']}
            for i in range(len(base.blocks))])
        model=EncodedSkipQATNet.from_model(base,policy).cuda().eval()
        del base
        dataset=load_author_dataset_builder(a.adaface_repo)(str(a.data_root),'ms1m-retinaface-t1',augment=False)
        indices=torch.randperm(len(dataset),generator=torch.Generator().manual_seed(123))[:2*a.images].tolist()
        images=torch.stack([dataset[i][0] for i in indices]).flip(1).cuda()
        target,states=teacher_features(teacher,images)
        finite=torch.isfinite(target).all(1)
        for value in states: finite &= torch.isfinite(value).flatten(1).all(1)
        fit=torch.nonzero(finite[:a.images]).flatten();hold=torch.nonzero(finite[a.images:]).flatten()+a.images
        if min(len(fit),len(hold))<16: raise FloatingPointError('not enough finite teacher images')
        model.set_qat(False);floating=model(images)
        model.set_qat(True)
        before=embedding_comparison(model(images),target)
        rows=[]
        for i in range(rank,len(model.blocks),world):
            row=select_reciprocal_gain(model.blocks[i],states[i][fit],None if i==0 else states[i-1][fit],
                                       states[i+1][fit],a.max_power,(-2,-1,0,1,2))
            row['block']=i;rows.append(row)
            print(json.dumps({k:row[k] for k in ('block','dw_gain','gate_gain','teacher_nmse')}),flush=True)
        gathered=[None]*world if rank==0 else None
        if world>1: dist.gather_object(rows,gathered,dst=0)
        else: gathered=[rows]
        if rank==0:
            rows=sorted([r for part in gathered for r in part],key=lambda r:r['block'])
            for row in rows: rescale_product_branch(model.blocks[row['block']],row['dw_gain'],row['gate_gain'])
            model.set_qat(False);preserved=model(images)
            torch.testing.assert_close(preserved[finite],floating[finite],atol=2e-5,rtol=2e-5)
            model.set_qat(True);output=model(images)
            report={'source':str(a.checkpoint),'source_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                    'encoding_policy':vars(policy),'initial_coordinate_rebase':rebase,
                    'calibration_source':'seeded MS1M training images only; no IJB-C',
                    'fit_indices':[indices[i] for i in fit.tolist()],'holdout_indices':[indices[i] for i in hold.tolist()],
                    'floating_embedding_max_difference':float((preserved[finite]-floating[finite]).abs().max()),
                    'before':before,'fit_after':embedding_comparison(output[fit],target[fit]),
                    'holdout_after':embedding_comparison(output[hold],target[hold]),'blocks':rows,
                    'encoding_scope':model.export_metadata()['encoding_scope']}
            a.output.mkdir(parents=True)
            (a.output/'calibration.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            # Trainer enables formal QAT. This initialized checkpoint itself is
            # saved quantized to support an independent PTQ diagnostic if needed.
            atomic_save({**model.export_metadata(),'state_dict':cpu_state(model),
                         'equalization':compose_equalization(parent_equalization,rows),
                         'source_checkpoint':str(a.checkpoint),'source_sha256':report['source_sha256'],
                         'calibration_report':report},a.output/'student_initialized.pt')
    finally:
        if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
