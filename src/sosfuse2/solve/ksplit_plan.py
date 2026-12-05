"""Visitor plan of the VPROD aerosol producer (SOSFUSE2_KSPLIT=2 and 3).

The plan of one chunk sorts its (point, corner) records by source cell and groups them into visitors and blocks, so
that kernel.cu sos_vprod can evaluate every record of a cell together. VPROD_PLAN_SRC is the CUDA source of the plan
kernels and KsplitPlanMixin drives them: vprod_plan_module compiles the source, vprod_c0cp returns the records of a
chunk, vprod_plan picks the stored plan or builds one and vprod_build_plan is the builder. The mixin reads self.xp,
self.host and self.deterministic of the Kernel. solve/ksplit.py inherits these methods in KsplitMixin and re-exports
the constants. The builder needs a CUDA device; its range check runs with a stand-in module in
tests/test_review_fixes.py.
"""

import numpy as np

from ..backends import vram_budget

# SOSFUSE2_KSPLIT=2: PROD is replaced by kernel.cu sos_vprod (visitor-stream producer, same module and
# options as PROD). Plan per fixed chunk (aerosol cap, once per state): records (slot = (point-base)*4+corner) stable-sorted by
# source cell (one uint64 sort of cell<<32|slot), visitors = runs of one (cell, ray), blocks = <= VPROD_VISITORS visitors of one cell.
VPROD_VISITORS = vram_budget.PLAN_VISITORS
VPROD_ORDER = (
    64,
    4,
)  # VPROD block order: (heights, chi columns) cell tiles, None = cell index order (vprod_build_plan)
VPROD_COUNT_BLOCKS = 1024  # counting-sort blocks per plan (segment >= 4096 records; vprod_build_plan)
VPROD_COUNT_SHARED = vram_budget.COUNT_SHARED_BYTES  # shared cell counters (4 B/cell)
VPROD_PLAN_SRC = r'''
// Test a bounded contiguous span. Treat both signs of zero as zero, and
// every other FP32 bit pattern (including subnormals and NaNs) as nonzero.
extern "C" __global__ void vp_source_nonzero(int n, const float *source, int *found) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = i < n && (__float_as_uint(source[i]) & 0x7fffffffu);
    if (__syncthreads_or(live) && threadIdx.x == 0)
        atomicOr(found, 1);
}
extern "C" __global__ void vp_keys(long long nrec,const int*c0cp,int nc,unsigned long long*key){
 const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=nrec)return;
 const int c=c0cp[2*(i>>2)],k=(int)(i&3);
 const unsigned long long cell=c<0?0xFFFFFFFFull:(unsigned long long)(c+(k==0?0:k==1?1:k==2?nc:nc+1));
 key[i]=(cell<<32)|(unsigned long long)i;}
extern "C" __global__ void vp_split(long long n,const unsigned long long*key,int*slot,int*cell){
 const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 const unsigned long long x=key[i];slot[i]=(int)(x&0xFFFFFFFFull);cell[i]=(int)(x>>32);}
// Stable counting sort by source cell (same slot/cell as the key sort above, 3.9x
// faster, 8.6 vs 24 B/record pool peak). Block b owns records [b*seg, (b+1)*seg): vp_count counts its records per cell,
// the host takes the exclusive cumsum of counts in [cell][block] order, and vp_scatter (one warp per block, 32-record
// tiles in order, __match_any_sync ranks) writes each record's slot after all lower cells, lower blocks and lower records.
// The scattered stores were the cost (real chunk: 2.57 -> 0.40 ms without them), so cell is not scattered: the sorted
// cell column is the run-length expansion of rstart[c] = offs[c*nb] (records in lower cells), which vp_rstart reads and
// vp_fill_cell writes coalesced (2.86 -> 1.17 ms with both). vp_scatter reads one point per lane for 4 tiles and keeps
// the next 4x32 points in flight; seg is a multiple of 128 records so the tiles match the 32-record order.
__device__ __forceinline__ int vp_rec_cell(long long i,const int*c0cp,int nc){
 const int c=c0cp[2*(i>>2)],k=(int)(i&3);return c<0?-1:c+(k==0?0:k==1?1:k==2?nc:nc+1);}
extern "C" __global__ void vp_count(long long n,const int*c0cp,int nc,int ncell,int seg,int nb,int*counts,int*err){
 extern __shared__ int cnt[];
 for(int c=threadIdx.x;c<ncell;c+=blockDim.x)cnt[c]=0;
 __syncthreads();
 const long long i0=(long long)blockIdx.x*seg,i1=min(n,i0+seg);
 for(long long i=i0+threadIdx.x;i<i1;i+=blockDim.x){const int c=vp_rec_cell(i,c0cp,nc);
  if(c>=ncell)atomicOr(err,1);else if(c>=0)atomicAdd(&cnt[c],1);}
 __syncthreads();
 for(int c=threadIdx.x;c<ncell;c+=blockDim.x)counts[(long long)c*nb+blockIdx.x]=cnt[c];}
#define VP_PF 4
extern "C" __global__ void vp_scatter(long long n,const int*c0cp,int nc,int ncell,int seg,int nb,const int*offs,int*slot){
 extern __shared__ int run[];
 const int lane=threadIdx.x;
 for(int c=lane;c<ncell;c+=32)run[c]=offs[(long long)c*nb+blockIdx.x];
 __syncwarp();
 const long long i0=(long long)blockIdx.x*seg,i1=min(n,i0+seg),p0=i0>>2,p1=(i1+3)>>2;
 int buf[VP_PF];
 #pragma unroll
 for(int j=0;j<VP_PF;j++)buf[j]=p0+32*j+lane<p1?c0cp[2*(p0+32*j+lane)]:-1;
 for(long long pb=p0;pb<p1;pb+=32*VP_PF){
  int cur[VP_PF];
  #pragma unroll
  for(int j=0;j<VP_PF;j++){cur[j]=buf[j];const long long q=pb+32*(VP_PF+j)+lane;buf[j]=q<p1?c0cp[2*q]:-1;}
  #pragma unroll
  for(int j=0;j<VP_PF;j++){
   if(pb+32*j>=p1)break;
   #pragma unroll
   for(int t=0;t<4;t++){
    const long long i=4*(pb+32*j)+32*t+lane;
    const int c0=__shfl_sync(0xffffffffu,cur[j],8*t+(lane>>2)),k=lane&3;
    const int c=i<i1&&c0>=0?c0+(k==0?0:k==1?1:k==2?nc:nc+1):-1;
    const unsigned peers=__match_any_sync(0xffffffffu,c);
    const int rank=__popc(peers&((1u<<lane)-1u)),pos=c>=0?run[c]+rank:-1;
    __syncwarp();
    if(c>=0 && rank==__popc(peers)-1)run[c]+=rank+1;
    __syncwarp();
    if(pos>=0)slot[pos]=(int)i;}}}}
extern "C" __global__ void vp_rstart(int ncell,int nb,long long nrec,const int*offs,long long*rstart){
 const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>ncell)return;rstart[c]=c<ncell?(long long)offs[(long long)c*nb]:nrec;}
extern "C" __global__ void vp_fill_cell(int ncell,const long long*rstart,int*cell){
 const int c=blockIdx.x;const long long a=rstart[c],b=rstart[c+1];
 for(long long i=a+threadIdx.x;i<b;i+=blockDim.x)cell[i]=c;}
extern "C" __global__ void vp_point_ray(int nray,long long r0,const unsigned int*eo,int nq,long long base,int*pray){
 const int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=nray)return;const long long r=r0+t;
 const long long a=((long long)eo[r]-r)*nq-base,b=((long long)eo[r+1]-(r+1))*nq-base;
 for(long long p=a;p<b;p++)pray[p]=t;}
extern "C" __global__ void vp_flags(long long n,const int*slot,const int*cell,const int*pray,unsigned char*flag){
 const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 flag[i]=(unsigned char)(i==0||cell[i]!=cell[i-1]||pray[slot[i]>>2]!=pray[slot[i-1]>>2]);}
extern "C" __global__ void vp_visitors(long long n,const unsigned char*flag,const int*scan,const int*slot,const int*pray,
 int*vis_rbeg,int*vis_ray){
 const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||!flag[i])return;
 const int j=scan[i]-1;vis_rbeg[j]=(int)i;vis_ray[j]=pray[slot[i]>>2];}
extern "C" __global__ void vp_cells(int ncell,long long nrec,int nvis,const long long*rstart,const int*scan,long long*cstart){
 const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>ncell)return;
 const long long r=rstart[c];cstart[c]=r<nrec?(long long)(scan[r]-1):(long long)nvis;}
extern "C" __global__ void vp_blocks(int ncell,const long long*cstart,const long long*bstart,int vb,const int*vis_rbeg,
 int*blk,long long*work){
 const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=ncell)return;
 const long long vs=cstart[c],ve=cstart[c+1];
 for(long long t=bstart[c];t<bstart[c+1];t++){const long long v0=vs+(t-bstart[c])*vb,v1=v0+vb<ve?v0+vb:ve;
  blk[3*t]=c;blk[3*t+1]=(int)v0;blk[3*t+2]=(int)v1;if(work)work[t]=(long long)(vis_rbeg[v1]-vis_rbeg[v0])+4*(v1-v0);}}
'''


class KsplitPlanMixin:
    """Visitor plan methods of ksplit.KsplitMixin (see the module docstring)."""

    def vprod_plan_module(self):
        mod = self.__dict__.get('_vprod_plan_mod')
        if mod is None:
            mod = self._vprod_plan_mod = self.xp.RawModule(
                code=VPROD_PLAN_SRC, options=('-std=c++17', f'-DSOSFUSE2_DETERMINISTIC={int(self.deterministic)}')
            )
        return mod

    def vprod_c0cp(self, kb, base, npt):
        """The chunk's (c0, cp) int2 records as an int32 [2*npt] device array (view, or upload of the pinned host copy)."""
        if kb['c0cp_dev'] is not None:
            return kb['c0cp_dev'][2 * base : 2 * (base + npt)]
        stage_ = kb['c0cp_stage'][: 2 * npt]
        stage_.set(kb['c0cp_host'][2 * base : 2 * (base + npt)])
        return stage_

    def vprod_plan(self, kb, ci, bundle, c0cp, nh, nc):
        """Visitor plan of fixed chunk ci: the stored one (built once per state by vprod_columns) or a new one."""
        if ci in kb['plans']:
            return kb['plans'][ci], True
        return self.vprod_build_plan(kb, ci, bundle, c0cp, nh, nc), False

    def vprod_build_plan(self, kb, ci, bundle, c0cp, nh, nc, *, count_blocks=VPROD_COUNT_BLOCKS, measure_blocks=True):
        """Records stable-sorted by source cell (slot order within a cell), visitors = runs of one (cell, ray), blocks of
        <= VPROD_VISITORS visitors of one cell. The y rows are not part of the plan (vprod_launch computes them per chunk)."""
        xp = self.xp
        mod = self.vprod_plan_module()
        T = 256
        g = lambda m: ((int(m) + T - 1) // T,)
        c0, c1 = kb['chunks'][ci]
        pc = kb['pcum']
        co = kb['co']
        base = int(pc[c0])
        npt = int(pc[c1]) - base
        r0, r1 = int(co[c0]), int(co[c1])
        nray = r1 - r0
        ncell = nh * nc
        n = 4 * npt
        nrec = 4 * int(xp.count_nonzero(c0cp[0::2] >= 0)) if npt else 0
        slot = xp.empty(max(nrec, 1), 'i4')
        cell = xp.empty(max(nrec, 1), 'i4')
        rstart = None
        if nrec and 4 * ncell <= VPROD_COUNT_SHARED:
            seg, nb = vram_budget.count_segments(n, count_blocks)
            err = xp.zeros(1, 'i4')
            counts = xp.empty(ncell * nb, 'i4')
            args = (np.int64(n), c0cp, np.int32(nc), np.int32(ncell), np.int32(seg), np.int32(nb))
            mod.get_function('vp_count')((nb,), (T,), args + (counts, err), shared_mem=4 * ncell)
            if int(err[0]):  # before vp_scatter, which indexes its shared counters by the record cell
                raise ValueError(f'E_VPROD_CELL_RANGE: a record cell is outside 0..{ncell - 1} (chunk {ci})')
            offs = xp.cumsum(counts, dtype=xp.int32)
            offs -= counts
            mod.get_function('vp_scatter')((nb,), (32,), args + (offs, slot), shared_mem=4 * ncell)
            rstart = xp.empty(ncell + 1, xp.int64)
            mod.get_function('vp_rstart')(
                g(ncell + 1), (T,), (np.int32(ncell), np.int32(nb), np.int64(nrec), offs, rstart)
            )
            mod.get_function('vp_fill_cell')((ncell,), (T,), (np.int32(ncell), rstart, cell))
            del err, counts, offs
        elif nrec:  # more cells than one block's shared counters: the key sort (same slot/cell)
            key = xp.empty(n, xp.uint64)
            mod.get_function('vp_keys')(g(n), (T,), (np.int64(n), c0cp, np.int32(nc), key))
            key.sort()
            # The keys for negative base cells sort after all nrec valid records.
            if int(key[nrec - 1]) >> 32 >= ncell:
                raise ValueError(f'E_VPROD_CELL_RANGE: a record cell is outside 0..{ncell - 1} (chunk {ci})')
            mod.get_function('vp_split')(g(nrec), (T,), (np.int64(nrec), key, slot, cell))
            del key
        pray = xp.empty(max(npt, 1), 'i4')
        if nray:
            mod.get_function('vp_point_ray')(
                g(nray),
                (T,),
                (np.int32(nray), np.int64(r0), bundle.arrays['edge_off'], np.int32(bundle.nq), np.int64(base), pray),
            )
        flag = xp.zeros(max(nrec, 1), xp.uint8)
        if nrec:
            mod.get_function('vp_flags')(g(nrec), (T,), (np.int64(nrec), slot, cell, pray, flag))
        scan = xp.cumsum(flag, dtype=xp.int32)
        nvis = int(scan[nrec - 1]) if nrec else 0
        vis_rbeg = xp.empty(nvis + 1, 'i4')
        vis_ray = xp.empty(max(nvis, 1), 'i4')
        if nrec:
            mod.get_function('vp_visitors')(g(nrec), (T,), (np.int64(nrec), flag, scan, slot, pray, vis_rbeg, vis_ray))
        vis_rbeg[nvis:].fill(nrec)
        if rstart is None:
            rstart = xp.searchsorted(cell[:nrec], xp.arange(ncell + 1, dtype=xp.int32)).astype(xp.int64)
        cstart = xp.empty(ncell + 1, xp.int64)
        mod.get_function('vp_cells')(
            g(ncell + 1), (T,), (np.int32(ncell), np.int64(nrec), np.int32(nvis), rstart, scan, cstart)
        )
        del flag, scan, cell, rstart, pray
        nb = (xp.diff(cstart) + VPROD_VISITORS - 1) // VPROD_VISITORS
        bstart = xp.concatenate([xp.zeros(1, xp.int64), xp.cumsum(nb)])
        nblk = int(bstart[-1])
        blk = xp.empty(max(3 * nblk, 3), 'i4')
        work = xp.zeros(max(nblk, 1), xp.int64) if measure_blocks else np.uint64(0)
        mod.get_function('vp_blocks')(
            g(ncell), (T,), (np.int32(ncell), cstart, bstart, np.int32(VPROD_VISITORS), vis_rbeg, blk, work)
        )
        if VPROD_ORDER and nblk:
            # Block issue order: source cells in tiles of th heights x tc chi columns (row-major
            # inside a tile, tiles row-major), a cell's blocks consecutive (stable argsort). Every record is computed and written
            # on its own, so the order changes no value; it only changes which y rows and aerosol lines share L2 in time.
            th, tc = VPROD_ORDER
            b3 = blk[: 3 * nblk].reshape(nblk, 3)
            cb = b3[:, 0].astype(xp.int64)
            ih, ic = cb // nc, cb % nc
            order = xp.argsort(
                ((ih // th) * ((nc + tc - 1) // tc) + ic // tc) * (th * tc) + (ih % th) * tc + ic % tc, kind='stable'
            )
            blk = xp.ascontiguousarray(b3[order]).reshape(-1)
            if measure_blocks:
                work = work[order]
            del b3, cb, ih, ic, order
        bcum = np.r_[0.0, np.cumsum(np.asarray(self.host(work[:nblk]), 'f8'))] if measure_blocks else None
        del work, cstart, bstart, nb
        plan = dict(
            slot=slot,
            vis_rbeg=vis_rbeg,
            vis_ray=vis_ray,
            blk=blk,
            nrec=nrec,
            nvis=nvis,
            nblk=nblk,
            bcum=bcum,
            npt=npt,
            nray=nray,
        )
        plan['bytes'] = int(sum(a.nbytes for a in (slot, vis_rbeg, vis_ray, blk)))
        return plan
