"""One tiny two-process CPU/Gloo QAT step; no dataset or GPU required."""
from pathlib import Path
import sys
import uuid
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from youwei_works.cyclic_model import CyclicQATNet

def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=Path(rendezvous).as_uri(), rank=rank, world_size=2)
    torch.manual_seed(5)
    model = CyclicQATNet(arch_config='c8d2p16k3bs', qat_enabled=True)
    ddp = DistributedDataParallel(model)
    opt = torch.optim.SGD(model.parameters(), lr=.001)
    x = torch.rand(2,3,112,112)*2-1
    ddp(x).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    opt.step()
    if rank == 0:
        print('PASS: two-process Gloo DDP forward, backward and optimizer step', flush=True)
    dist.destroy_process_group()

if __name__ == '__main__':
    Path('outputs').mkdir(exist_ok=True)
    rendezvous = str((Path('outputs')/('ddp_'+uuid.uuid4().hex)).resolve())
    mp.spawn(worker, args=(rendezvous,), nprocs=2, join=True)
