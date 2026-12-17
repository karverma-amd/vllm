# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/cta_map.py
# ruff: noqa
# fmt: off
"""Build-time static audit of the step kernel's CTA roles (c4, 12-03). Pure python on integers: no device code, no ELF change.

The step runs 256 CTAs; each stage gives a fixed range of CTA indices a role (the attention D CTAs, the D-idle CTAs that run the
attention-side mix, the level-1 / Sinkhorn CTAs, wo_a's CTAs, the tap and kv CTAs, ...). Some ranges grow with the rows TR (the D CTAs:
ceil(TR / RPC) clusters x CL), the others are constants chosen for TR = 6. When a TR-dependent range reaches a constant one, a stage's
CTAs silently never run (c4 12-03: at TR = 24 the D CTAs reach 192 > ASK0 = 186, so the level-1 / Sinkhorn CTAs 186..191 were D CTAs,
never ran the mix, and every layer's ASINK poll timed out -- 39 layers x POLL_TICKS) and the loopback (NL = 1: no newA layer) did not
see it. check(TR) asserts, per width TR, every role fits the 256 CTAs and the roles that must be disjoint are."""

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import attention as AS
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import front as FS


def roles(TR, mx0all=False, *, dg):
    """(name, lo, hi) CTA index ranges [lo, hi) of width TR, and the sets that must not intersect."""
    RPC = AS.smem_layout(TR, dg)["RPC"]
    CL = AS.CL
    G = AS.d_geom(TR, dg)
    DCT = G["DCTA"]                              # the attention D CTAs (a pass: DCL / ncl clusters of CL CTAs, RPC rows each)
    MX0 = G["MX0"] if (not mx0all and G["MX0"] < FS.CTAS and not (2 * (FS.CTAS - G["MX0"]) < FS.NOWN or (FS.CTAS - G["MX0"] < FS.NOWN and TR > 32))) else 0   # (A16: the last pass fills every CTA: the mix runs after D on all of them; mixall2: also for >= 3 D-idle rounds, or >= 2 at TR > 32; step.py's condition)                             
    ASK0 = max(FS.ASK0, MX0)                     # step.py ASK0_: the level-1 / Sinkhorn CTAs
    r = {
        "D": (0, DCT),
        "mix_idle": (MX0, FS.CTAS),
        "mix_l1+sinkhorn2": (ASK0, ASK0 + FS.NL1),
        "wo_a": (AS.E4_CTA0, FS.CTAS),
        "kv": (AS.KV_CTA0, AS.KV_CTA0 + (TR + 3) // 4),
        "tap": (FS.RCTA0, FS.RCTA0 + (TR * 160 + 255) // 256),   # (c4) ceil(TR * (HID // 32) / 256) CTAs, HID // 32 = 160
        "owners": (0, FS.NOWN),
    }
    return r, RPC


def check(TR, verbose=False, mx0all=False, *, dg):
    r, RPC = roles(TR, mx0all, dg=dg)
    bad = []
    for n, (lo, hi) in r.items():
        if not (0 <= lo <= hi <= FS.CTAS):
            bad.append("%s CTAs [%d, %d) do not fit the %d CTAs" % (n, lo, hi, FS.CTAS))
    dlo, dhi = r["D"]
    if dhi > FS.CTAS:
        bad.append("D needs %d CTAs (TR %d, RPC %d clusters x %d) > %d: rows past %d are never computed" % (dhi, TR, RPC, AS.CL, FS.CTAS, FS.CTAS // AS.CL * RPC))
    # the attention-side mix runs on the D-idle CTAs (b >= MX0) and needs its level-1 / Sinkhorn CTAs among them
    l1lo, l1hi = r["mix_l1+sinkhorn2"]
    if l1lo < r["mix_idle"][0]:
        bad.append("level-1 / Sinkhorn CTAs start at %d < the D-idle CTAs' start %d" % (l1lo, r["mix_idle"][0]))
    if r["mix_idle"][0] >= FS.CTAS:
        bad.append("no D-idle CTA left for the attention-side mix (D takes %d of %d)" % (dhi, FS.CTAS))
    G = AS.d_geom(TR, dg)   # (c16) the D passes: ncl row clusters in NG passes of at most DCL; every (cluster, segment) has its own flag / partial slot
    if G["NG"] > 1 and (G["NG"] - 1) * G["DCTA"] // AS.CL + 1 > G["ncl"]:
        bad.append("D pass count %d too many for %d clusters of DCL %d" % (G["NG"], G["ncl"], AS.DCL))
    if G["ncl"] * AS.CL * 8 > 4096:   # a flag site is 2 parities x 4096 B (step.flag: + (Ly % 2) * 4096): a parity holds 512 flags; (c16) past it the flags live in plog_map's own region (PMap.dfl / dfstr)
        from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import step as _S2
        pm2 = _S2.plog_map(TR, dg)
        if not (pm2.dfl and pm2.dfstr >= G["ncl"] * AS.CL * 8 and pm2.dfl + 2 * pm2.dfstr <= pm2.end):
            bad.append("dflag area: %d flags x 8 B > 4096 B and no own region in the plog (dfstr %d)" % (G["ncl"] * AS.CL, pm2.dfstr))
    # (c16) the D partial slots (apart / aml: a slot a (row cluster, key segment), cl * CL + jj) must fit the scratch the buffers allocate for T_MAX rows
    # (buffers.scratch_bytes: max(256, ncl(T_MAX) * CL) slots; the loopback fixtures' own buffers.py must carry the same formula: TR 48 read past an 8 MB apart)
    from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as _D
    have = max(256, max(AS.d_geom(_D.T_MAX, r_)["ncl"] for r_ in AS.WP.DGEOM_ALL) * AS.CL)
    if G["ncl"] * AS.CL > have:
        bad.append("D partial slots %d > the %d the scratch is sized for (T_MAX %d)" % (G["ncl"] * AS.CL, have, _D.T_MAX))
    # (c16) Engram's gate flags take PASSES(TR) x NOWN x 8 B a parity (front.py: a flag set a pass): the F_ENG site holds 4096 B a parity, so from TR 25 they live in step.plog_map's own region
    # (PMap.engfl / engstr, past the plog's end) -- assert the region really holds them, two parities
    from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import step as _S
    from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import PASSES as _P
    need = _P(TR) * FS.NOWN * 8
    pm = _S.plog_map(TR, dg)
    if need > 4096 and not (pm.engfl and pm.engstr >= need):
        bad.append("Engram gate flags need %d B a parity (PASSES %d): beyond the F_ENG site's 4096 B and no own region (engstr %d)" % (need, _P(TR), pm.engstr))
    if need > 4096 and pm.engfl and pm.engfl + 2 * pm.engstr > pm.end:
        bad.append("Engram gate flag region [%d, %d) past the plog's end %d" % (pm.engfl, pm.engfl + 2 * pm.engstr, pm.end))
    # (c16) the compressor rows' CTAs CROW0 .. CROW0 + T (a plan row a CTA, one LL flag each) must exist: CROW0 + T <= 256 (192 only held T <= 64)
    from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import compressor as _CS
    if _CS.CROW0 + AS.T > 256:
        bad.append("compressor-row CTAs [%d, %d) past the 256 CTAs" % (_CS.CROW0, _CS.CROW0 + AS.T))
    # (c16) the MoE block's capacity and slots (union entries vs the shared MID slots and mid8, the LL flags vs shact): moe.capacity_violations
    from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import moe as _M
    bad += _M.capacity_violations(TR)
    if (_M.shflag0(TR * _M.TOPK) + ((TR + _M.MAXTOK - 1) // _M.MAXTOK) * _M.NUG) * 8 > _S.plog_map(TR, dg).shact:
        bad.append("MoE LL flags past the plog's shact offset %d" % _S.plog_map(TR, dg).shact)
    if verbose or bad:
        print("[cta_map] TR=%d RPC=%d NG=%d" % (TR, RPC, AS.d_geom(TR, dg)["NG"]))
        for n, (lo, hi) in sorted(r.items(), key=lambda t: t[1]):
            print("  %-18s [%3d, %3d)" % (n, lo, hi))
    assert not bad, "CTA role violations at TR=%d: %s" % (TR, "; ".join(bad))
    return r
