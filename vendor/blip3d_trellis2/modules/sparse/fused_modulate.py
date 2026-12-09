"""Fused (LayerNorm affine=False + adaLN modulate) for varlen SLAT — LOSSLESS:
  out[i] = LN_fp32(x[i]) * (1 + scale[elem(i)]) + shift[elem(i)]
Fuses norm reduce + fp32 round-trip + scale/shift broadcast + modulate into ONE fwd kernel; backward
is per-row LN backward (fp32) + per-element fp32 segment-sum (row-tiled partials -> combine, stays
occupied for small batch K). Verified vs fp64 truth (>= eager accuracy) and 1.4-3.3x faster on the op.
See BLIP3o/scripts/normmod_triton.py. Disable with env FUSED_MODULATE=0.
"""
import os, math
import torch
try:
    import triton
    import triton.language as tl
    _HAVE = True
except Exception:
    _HAVE = False

ENABLED = os.environ.get("FUSED_MODULATE", "1") == "1" and _HAVE
_BC = 256
_TILE = 512

if _HAVE:
    @triton.jit
    def _fwd(X,S,SH,EID,O,MU,RS,C,eps,BLK:tl.constexpr):
        r=tl.program_id(0); cols=tl.arange(0,BLK); m=cols<C
        x=tl.load(X+r*C+cols,mask=m,other=0.).to(tl.float32)
        mu=tl.sum(x,axis=0)/C; xc=tl.where(m,x-mu,0.); var=tl.sum(xc*xc,axis=0)/C
        rs=1.0/tl.sqrt(var+eps); n=xc*rs
        k=tl.load(EID+r); s=tl.load(S+k*C+cols,mask=m,other=0.).to(tl.float32); sh=tl.load(SH+k*C+cols,mask=m,other=0.).to(tl.float32)
        tl.store(O+r*C+cols,(n*(1.0+s)+sh).to(tl.bfloat16),mask=m); tl.store(MU+r,mu); tl.store(RS+r,rs)

    @triton.jit
    def _bwd_dx(G,X,S,EID,MU,RS,DX,C,BLK:tl.constexpr):
        r=tl.program_id(0); cols=tl.arange(0,BLK); m=cols<C
        g=tl.load(G+r*C+cols,mask=m,other=0.).to(tl.float32); x=tl.load(X+r*C+cols,mask=m,other=0.).to(tl.float32)
        mu=tl.load(MU+r); rs=tl.load(RS+r); n=tl.where(m,(x-mu)*rs,0.)
        k=tl.load(EID+r); s=tl.load(S+k*C+cols,mask=m,other=0.).to(tl.float32)
        dn=tl.where(m,g*(1.0+s),0.); c1=tl.sum(dn,axis=0)/C; c2=tl.sum(dn*n,axis=0)/C
        tl.store(DX+r*C+cols,(rs*(dn-c1-n*c2)).to(tl.bfloat16),mask=m)

    @triton.jit
    def _bwd_part(G,X,MU,RS,CUM,PS,PB,C,NT,TILE:tl.constexpr,BC:tl.constexpr):
        k=tl.program_id(0); t=tl.program_id(1); cb=tl.program_id(2)
        cols=cb*BC+tl.arange(0,BC); mc=cols<C; start=tl.load(CUM+k); end=tl.load(CUM+k+1)
        rows=start+t*TILE+tl.arange(0,TILE); mr=rows<end; msk=mr[:,None]&mc[None,:]
        g=tl.load(G+rows[:,None]*C+cols[None,:],mask=msk,other=0.).to(tl.float32)
        x=tl.load(X+rows[:,None]*C+cols[None,:],mask=msk,other=0.).to(tl.float32)
        mu=tl.load(MU+rows,mask=mr,other=0.); rs=tl.load(RS+rows,mask=mr,other=0.); n=(x-mu[:,None])*rs[:,None]
        base=(k*NT+t)*C; tl.store(PS+base+cols,tl.sum(g*n,axis=0),mask=mc); tl.store(PB+base+cols,tl.sum(g,axis=0),mask=mc)

    @triton.jit
    def _bwd_comb(PS,PB,GS,GB,NT,C,BC:tl.constexpr):
        k=tl.program_id(0); cb=tl.program_id(1); cols=cb*BC+tl.arange(0,BC); mc=cols<C
        aS=tl.zeros([BC],tl.float32); aB=tl.zeros([BC],tl.float32)
        for t in range(0,NT):
            base=(k*NT+t)*C; aS+=tl.load(PS+base+cols,mask=mc,other=0.); aB+=tl.load(PB+base+cols,mask=mc,other=0.)
        tl.store(GS+k*C+cols,aS.to(tl.bfloat16),mask=mc); tl.store(GB+k*C+cols,aB.to(tl.bfloat16),mask=mc)

    class _NormMod(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,s,sh,eid,cum,maxseq,eps):
            N,C=x.shape; BLK=triton.next_power_of_2(C)
            o=torch.empty_like(x); mu=torch.empty(N,device=x.device,dtype=torch.float32); rs=torch.empty(N,device=x.device,dtype=torch.float32)
            _fwd[(N,)](x,s,sh,eid,o,mu,rs,C,eps,BLK=BLK)
            ctx.save_for_backward(x,s,eid,cum,mu,rs); ctx.K=s.shape[0]; ctx.maxseq=maxseq
            return o
        @staticmethod
        def backward(ctx,g):
            x,s,eid,cum,mu,rs=ctx.saved_tensors; N,C=x.shape; K=ctx.K; BLK=triton.next_power_of_2(C)
            g=g.contiguous(); dx=torch.empty_like(x)
            _bwd_dx[(N,)](g,x,s,eid,mu,rs,dx,C,BLK=BLK)
            NT=max(1,math.ceil(ctx.maxseq/_TILE))
            PS=torch.empty(K,NT,C,device=x.device,dtype=torch.float32); PB=torch.empty(K,NT,C,device=x.device,dtype=torch.float32)
            _bwd_part[(K,NT,triton.cdiv(C,_BC))](g,x,mu,rs,cum,PS,PB,C,NT,TILE=_TILE,BC=_BC)
            gs=torch.empty(K,C,device=x.device,dtype=x.dtype); gb=torch.empty(K,C,device=x.device,dtype=x.dtype)
            _bwd_comb[(K,triton.cdiv(C,_BC))](PS,PB,gs,gb,NT,C,BC=_BC)
            return dx,gs,gb,None,None,None,None


def _i32(x, key, src):
    v = x.get_spatial_cache(key)
    if v is None:
        v = src().to(torch.int32).contiguous(); x.register_spatial_cache(key, v)
    return v

def _max_seq(x):
    ms = x.get_spatial_cache('fm_max_seq')
    if ms is None:
        ms = int(x.seqlen.max().item()); x.register_spatial_cache('fm_max_seq', ms)
    return ms

def fused_norm_modulate(x, norm, scale, shift):
    """x: SparseTensor; norm: LayerNorm32 (affine=False); scale/shift: [K,C].
    Returns x.replace( LN(x.feats) * (1+scale[elem]) + shift[elem] ). Falls back to eager otherwise."""
    if (not ENABLED or x.feats.dim()!=2 or scale.dim()!=2 or scale.shape[0]!=len(x.layout)
            or getattr(norm,'weight',None) is not None):
        return x.replace(norm(x.feats)) * (1 + scale) + shift
    eid = _i32(x, 'fm_eid', lambda: x.batch_boardcast_map)
    cum = _i32(x, 'fm_cum', lambda: x.cum_seqlen)
    out = _NormMod.apply(x.feats, scale.contiguous(), shift.contiguous(), eid, cum, _max_seq(x), float(norm.eps))
    return x.replace(out)


# ---- fused gated residual: out = x + h * gate[elem] (lossless) ----
if _HAVE:
    @triton.jit
    def _gr_fwd(X,H,G,EID,O,C,BLK:tl.constexpr):
        r=tl.program_id(0); cb=tl.program_id(1); cols=cb*BLK+tl.arange(0,BLK); m=cols<C
        k=tl.load(EID+r)
        x=tl.load(X+r*C+cols,mask=m,other=0.).to(tl.float32); h=tl.load(H+r*C+cols,mask=m,other=0.).to(tl.float32)
        g=tl.load(G+k*C+cols,mask=m,other=0.).to(tl.float32)
        tl.store(O+r*C+cols,(x+h*g).to(tl.bfloat16),mask=m)

    @triton.jit
    def _gr_bwd_h(GO,G,EID,DH,C,BLK:tl.constexpr):
        r=tl.program_id(0); cb=tl.program_id(1); cols=cb*BLK+tl.arange(0,BLK); m=cols<C
        k=tl.load(EID+r); go=tl.load(GO+r*C+cols,mask=m,other=0.).to(tl.float32); g=tl.load(G+k*C+cols,mask=m,other=0.).to(tl.float32)
        tl.store(DH+r*C+cols,(go*g).to(tl.bfloat16),mask=m)

    @triton.jit
    def _gr_part(GO,H,CUM,PG,C,NT,T:tl.constexpr,BCc:tl.constexpr):
        k=tl.program_id(0); t=tl.program_id(1); cb=tl.program_id(2); cols=cb*BCc+tl.arange(0,BCc); mc=cols<C
        start=tl.load(CUM+k); end=tl.load(CUM+k+1); rows=start+t*T+tl.arange(0,T); mr=rows<end; msk=mr[:,None]&mc[None,:]
        go=tl.load(GO+rows[:,None]*C+cols[None,:],mask=msk,other=0.).to(tl.float32)
        h=tl.load(H+rows[:,None]*C+cols[None,:],mask=msk,other=0.).to(tl.float32)
        tl.store(PG+(k*NT+t)*C+cols,tl.sum(go*h,axis=0),mask=mc)

    @triton.jit
    def _gr_comb(PG,DG,NT,C,BCc:tl.constexpr):
        k=tl.program_id(0); cb=tl.program_id(1); cols=cb*BCc+tl.arange(0,BCc); mc=cols<C; a=tl.zeros([BCc],tl.float32)
        for t in range(0,NT): a+=tl.load(PG+(k*NT+t)*C+cols,mask=mc,other=0.)
        tl.store(DG+k*C+cols,a.to(tl.bfloat16),mask=mc)

    class _GateRes(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,h,g,eid,cum,maxseq):
            N,C=x.shape; o=torch.empty_like(x); _gr_fwd[(N,triton.cdiv(C,_BC))](x,h,g,eid,o,C,BLK=_BC)
            ctx.save_for_backward(h,g,eid,cum); ctx.K=g.shape[0]; ctx.maxseq=maxseq; return o
        @staticmethod
        def backward(ctx,go):
            h,g,eid,cum=ctx.saved_tensors; N,C=h.shape; K=ctx.K; go=go.contiguous()
            dh=torch.empty_like(h); _gr_bwd_h[(N,triton.cdiv(C,_BC))](go,g,eid,dh,C,BLK=_BC)
            NT=max(1,math.ceil(ctx.maxseq/_TILE)); PG=torch.empty(K,NT,C,device=h.device,dtype=torch.float32)
            _gr_part[(K,NT,triton.cdiv(C,_BC))](go,h,cum,PG,C,NT,T=_TILE,BCc=_BC)
            dg=torch.empty(K,C,device=h.device,dtype=h.dtype); _gr_comb[(K,triton.cdiv(C,_BC))](PG,dg,NT,C,BCc=_BC)
            return go,dh,dg,None,None,None

def fused_gate_residual(x, h, gate):
    """returns x.replace( x.feats + h.feats * gate[elem] ). x,h same layout; gate [K,C]."""
    if not ENABLED or x.feats.dim()!=2 or gate.dim()!=2 or gate.shape[0]!=len(x.layout):
        return x + h * gate
    eid = _i32(x, 'fm_eid', lambda: x.batch_boardcast_map)
    cum = _i32(x, 'fm_cum', lambda: x.cum_seqlen)
    out = _GateRes.apply(x.feats, h.feats.contiguous(), gate.contiguous(), eid, cum, _max_seq(x))
    return x.replace(out)
