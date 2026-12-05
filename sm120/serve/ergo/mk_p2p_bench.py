"""4-GPU PCIe P2P microbench (push vs pull, ring vs one-destination shift schedule vs 3 concurrent peers, flag ping-pong)."""
import os,sys,time,torch,torch.distributed as dist,torch.multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def work(rank):
    torch.cuda.set_device(rank); dev=torch.device("cuda",rank)
    os.environ["MASTER_ADDR"]="127.0.0.1"; os.environ["MASTER_PORT"]="29546"
    dist.init_process_group("gloo",rank=rank,world_size=4)
    import mk_decode as MK; m=MK.ext()
    r=m.ipc_alloc(64<<20); hs=[None]*4; dist.all_gather_object(hs,(rank,r[1:])); hs=dict(hs)
    peer=[r[0] if p==rank else m.ipc_open(hs[p]) for p in range(4)]
    src=torch.randn(16<<20,device=dev); loc=torch.empty(16<<20,device=dev)
    ss=[torch.cuda.Stream() for _ in range(3)]
    def tm(go,n=20):
        dist.barrier(); go(); torch.cuda.synchronize(); dist.barrier(); t=time.perf_counter()
        for _ in range(n): go()
        torch.cuda.synchronize(); us=(time.perf_counter()-t)/n*1e6; tl=[None]*4; dist.all_gather_object(tl,us); return max(tl)
    # copy local src into own IPC buffer so peers can pull it
    torch.cuda.synchronize()
    out=[]
    for nbytes in [16384,131072,589824]:
        for nb in [8,32,64]:
            out.append(f"{nbytes:7d}B nb{nb:2d} push_ring {tm(lambda: m.push(src.data_ptr(), peer[(rank+1)%4]+(8<<20), nbytes, nb)):7.1f}  "
                       f"pull_ring {tm(lambda: m.push(peer[(rank+1)%4], loc.data_ptr(), nbytes, nb)):7.1f}  "
                       f"pull_shift_seq {tm(lambda: [m.push(peer[(rank+s)%4], loc.data_ptr()+s*(1<<22), nbytes, nb) for s in (1,2,3)]):7.1f}  "
                       f"push_shift_seq {tm(lambda: [m.push(src.data_ptr(), peer[(rank+s)%4]+(8<<20)+rank*(1<<22), nbytes, nb) for s in (1,2,3)]):7.1f}")
        def p3():
            for i,s_ in enumerate((1,2,3)):
                with torch.cuda.stream(ss[i]): m.push(peer[(rank+s_)%4], loc.data_ptr()+s_*(1<<22), nbytes, 32)
            for x in ss: torch.cuda.current_stream().wait_stream(x)
        out.append(f"{nbytes:7d}B pull_3conc {tm(p3):7.1f}")
    # ping-pong latency rank0<->rank1
    dist.barrier()
    if rank in (0,1):
        o=1-rank; it=2000
        torch.cuda.synchronize(); t=time.perf_counter()
        m.pingpong(peer[o]+(60<<20), r[0]+(60<<20), it, int(rank==0), 0); torch.cuda.synchronize()
        if rank==0: out.append(f"pingpong RTT {(time.perf_counter()-t)/it*1e6:.2f} us")
    if rank==0: print("\n".join(out),flush=True)
    dist.barrier()
if __name__=="__main__": mp.spawn(work,nprocs=4)
