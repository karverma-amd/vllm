# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/lds_map.py
# ruff: noqa
# fmt: off
"""Build-time static LDS audit (c4, 12-03). Pure python on integers: emits no device code, so no ELF changes.

Every stage's LDS extent is listed as an absolute [lo, hi) byte interval from the kernel's dynamic LDS base (the MoE-phase
regions are offsets past FRONT_LDS_OFF). check() asserts, per width TR:
  1. every interval's end <= HWOFF (the helpers' wake word sits at HWOFF: anything past it corrupts the park/wake protocol --
     the entry kv's B ring did, c4 12-03);
  2. the regions live at the same time in a phase are pairwise disjoint, except the pairs in ALLOW (intended reuse of dead
     storage, each with its reason).
Coverage is what is listed here (engram entry kv, attention D segment (attention.smem_layout: k q s p m l red red2 wgt ids kvl stg + the 512 B past it, for the target
and the draft width), MoE UG / down phase, x8 rows, RKEEP, owner tiles, head); a stage not listed is
not checked: add it when it gains LDS."""

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import attention as AS
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import engram as ES
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import front as FS
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import index_score as _SC   # (yf_kfix D)
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import topk as _TK
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import moe as MS
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import rows as RW
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import tail as ST


LDS_CAP = 327680   # gfx1250 LDS a workgroup (320 KB)  【未确认：按 gfx1250 公开规格；c1 smem 315920 已能启动】


def _entry_kv(TR, hwoff):
    """(engram.stage_engkv_ent) at the kernel entry on the Engram CTAs: A (a K chunk of it past MT 2), A's codes, the 8-wave B ring."""
    MT = (TR + 15) // 16
    ed, kc = ES.ent_geom(MT, hwoff)
    RA = MT * 16
    a = RA * (kc * 128 + 16)
    c = RA * kc * 4
    return [("engkv.A", 0, a), ("engkv.codes", a, a + c), ("engkv.ring", a + c, a + c + 8 * ed * ES.BST)]


def _attn(TR, tag, dg):
    """(attention D segment) smem_layout(TR): every named region from the kernel's LDS base, then the 512 B past SMEM that the launch's
    LDS (L["LDS"]) counts. RPC rows a cluster (2 from TR 9), so SMEM grows with RPC (2 rows: 190032 B at the FP8 KV config)."""
    L = AS.smem_layout(TR, dg)
    o = L["o"]
    names = sorted(o, key=lambda n: o[n])
    r = []
    for i, n in enumerate(names):
        hi = o[names[i + 1]] if i + 1 < len(names) else L["SMEM"]
        r.append(("%s.%s" % (tag, n), o[n], hi, (tag,)))
    r.append(("%s.tail" % tag, L["SMEM"], L["LDS"], (tag,)))
    # word-level layout of D's 16-byte kvl region: each RPC row's kv_len (attention.py: lstore(kvl + rr * 4)) and the helper's C-tag word (hpp_word: the kvl + 8 slot the helper posts C's flags seen to);
    # they must not share a word (RPC 3 wrote its third kv_len over the tag: D waited for its ctag forever)
    kvl = o["kvl"]
    r = [it for it in r if it[0] != "%s.kvl" % tag]
    r.append(("%s.kvl.rows" % tag, kvl, kvl + 4 * L["RPC"], (tag,)))
    r.append(("%s.kvl.hpp" % tag, AS.hpp_word(TR, dg), AS.hpp_word(TR, dg) + 4, (tag,)))
    return r


# (attn-d-onepass, main 12-08) D's own LDS lifetimes across its sub-phases, for the pass-1 key prefetch (d2pf) and d1p's block-1 prefetch: the
# raw stage `stg` is written by the NEXT pass / block's async copies while this one's QK / softmax / PV still run. D_SEQ = one CTA's two passes in
# program order (pass p: ids, fetch, decode, q copy, b4 barrier, QK, softmax, PV; then the merge on the k region past the cluster sync).
D_SEQ = ("ids0", "fetch0", "decode0", "q0", "qk0", "soft0", "pv0", "ids1", "fetch1", "decode1", "q1", "qk1", "soft1", "pv1", "merge")


def d_life(TR, dg, tag="D"):
    """Rows (name, lo, hi, first, last) of D's regions by sub-phase where the prefetch is compiled in (d1e: pass 1's ids at entry, its keys
    fetched under the early pass-0 merge; d1p: block 1's right after block 0's decode barrier), else the plain pass order. Asserts no two different regions
    overlap in bytes while their windows intersect. Returns the rows."""
    L = AS.smem_layout(TR, dg)
    o, RPC = L["o"], L["RPC"]
    G = AS.d_geom(TR, dg)
    pre = G.get("D1E") or G.get("D1P")
    nb1 = RPC * AS.KC * 4
    rows = [("k.p0", o["k"], o["q"], "decode0", "pv0"), ("k.p1", o["k"], o["q"], "decode1", "pv1"),
            ("q", o["q"], o["s"], "q0", "qk1"), ("s/p/m/l/red/red2", o["s"], o["wgt"], "qk0", "pv1"),
            ("ids.p0", o["ids"], o["ids"] + nb1, "ids0", "decode0"), ("kvl.rows", o["kvl"], o["kvl"] + 4 * RPC, "ids0", "pv1"),
            ("stg.p0", o["stg"], o["stg"] + RPC * AS.KC * AS.KG_WIN_FP8_BYTES, "fetch0", "decode0"),
            ("merge.ob/prd", o["k"], o["k"] + 4096 + AS.CL * L["QV"] * 4, "merge", "merge")]
    if pre:   # pass / block 1's ids written at entry (pass 0) and read by its fetch and decode; its keys staged from pass 0's QK on
        rows += [("ids.p1", o["ids"] + nb1, o["ids"] + 2 * nb1, "ids0", "decode1"),
                 ("stg.p1", o["stg"], o["stg"] + RPC * AS.KC * AS.KG_WIN_FP8_BYTES, "qk0", "decode1")]
        if G.get("D1E"):
            rows.append(("kvl1", o["kvl1"], o["kvl1"] + 4 * RPC, "ids0", "soft1"))
    else:
        rows += [("ids.p1", o["ids"], o["ids"] + nb1, "ids1", "decode1"),
                 ("stg.p1", o["stg"], o["stg"] + RPC * AS.KC * AS.KG_WIN_FP8_BYTES, "fetch1", "decode1")]
    ix = {n: i for i, n in enumerate(D_SEQ)}
    win = lambda r: set(range(ix[r[3]], ix[r[4]] + 1))
    same = {frozenset(("k.p0", "k.p1")), frozenset(("stg.p0", "stg.p1")), frozenset(("k.p0", "merge.ob/prd")), frozenset(("k.p1", "merge.ob/prd"))}
    bad = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if frozenset((a[0], b[0])) in same and not (win(a) & win(b)):
                continue
            if a[1] < b[2] and b[1] < a[2] and win(a) & win(b):
                bad.append("%s %s [%d,%d) %s..%s x %s [%d,%d) %s..%s" % (tag, a[0], a[1], a[2], a[3], a[4], b[0], b[1], b[2], b[3], b[4]))
    assert not bad, "D LDS lifetime overlaps at TR=%d: %s" % (TR, "; ".join(bad))
    return rows


def _moe(TR, flo, dnl, x8g_min=15):
    """MoE CTA regions (udir path), offsets past FRONT_LDS_OFF `flo`. Each: (name, lo, hi, phase set)."""
    M = MS
    nps = M.dn_passes(TR)
    ug, dn = "ug", "dn"
    r = []
    def add(n, lo, hi, ph):
        r.append((n, flo + lo, flo + hi, ph))
    add("cnt_pid", 0, M.O_LST, (ug, dn))
    add("R1(w0-2)", M.UGT_R1, M.UGT_R1 + 3 * M.UGT_WB, (ug, dn))   # (down-chain dnt) the routed down streams its weights through the main waves' rings
    add("lst_uni_mq", M.O_LST, M.O_WTS, (ug, dn))           # the udir path reads neither the lists nor O_MQ: ALLOW with R1
    add("wts_tail", M.O_WTS, M.O_RED8, (ug, dn))
    add("ugc_slots", M.UGC_OFF, M.UGC_OFF + M.UGC_POS * M.UGC_STR, (ug,))          # (ugc) the routed UG's group-slot cache, in O_CNT2
    add("uni_ent", M.UNI_NW, M.UNI_ENT + 4 * M.NENT_MAX, (ug, dn))                 # (uet) the layer's union entry table + count, in O_OVP
    add("red8_amax", M.O_RED8, M.O_RED8 + 2176, (ug,))        # slots 0/1 + counters + helper tags (UGH_TAG)
    add("R2(w3-4)", M.UGT_R2, M.UGT_R2 + 2 * M.UGT_WB, (ug, dn))   # (down-chain dnt) the routed down streams its weights through the main waves' rings
    if TR > 12:
        add("uga2", M.UGA2, M.UGA2 + 2048, (ug,))
        add("ugq_aw", M.UGQ_AW, M.UGQ_END, (ug,))   # (cN C1 ugfix / ugq) the main quads' arrival words (listed at every wide width: the stricter audit)
    add("SHDL", M.SHDL, M.SHDL + 8 * M.DNU * M.UNIT8, (ug, dn))
    if not M.dnu_on(TR, M.TOPK):   # dn_row's MID rows and tags (the union down stages over them instead: dnu_stg1)
        add("SHAL", M.SHAL, M.SHAL + 660, (dn,))
        add("PAL", M.PAL, M.PAL + 6 * M.PALW, (dn,))
        add("DFL", M.DFL, M.UGT_R3, (dn,))
    add("R3(w5-7)", M.UGT_R3, M.UGT_R3 + 3 * M.UGT_WB, (ug, dn))   # (down-chain dnt) the routed down streams its weights through the main waves' rings
    # TR <= 14: rows + codes + rstd in LDS; past 14 the rows are global and LDS X8LO.. holds only the rows' rstd (front.py x8_self)
    x8 = (RW.X8LS(TR) + RW.X8RS(TR) + TR * 4) if TR < x8g_min else (M.X8LO + TR * 4)   # (band-narrow x8g) the target's x8split from x8g_min (default 15)
    add("x8rows", M.X8LO, x8, ("front",))                    # the front's own x8 rows: dead in a routed CTA's UG / down (R3 and DRED sit over them)
    add("DRED", M.DRED, M.DRED + M.dred_bytes(TR, dnl), (dn,))
    if M.dnu_on(TR, M.TOPK):   # (c16) the union down's MID staging: its main waves stage while the helpers may still be in the UG's round 2
        add("dnu_stg0", M.DNU_STG0, M.DNU_STG0 + 8 * M.PALW, (ug, dn))
        add("dnu_stg1", M.DNU_STG1, M.DNU_STG1 + 8 * M.PALW, (ug, dn))   # (c16) up to 8 passes a block each; past that one scratch + 256 B a pass
        add("dyc", M.DYC_L, M.DYC_END, (dn,))   # (cN c1s1 S1, YF_DYCNT) the DY tile-pick histograms + the consumer's broadcast word (listed at every union-down width: the stricter audit)
    return r



def _index(TR):
    """(yf_kfix D) the index scorer's LDS (stage_score_any: query / weight slots, per-row counts, the page batches' key rows O_PF + RB * SUB * 256 * 8) and the select_ma / select_mf regions,
    offsets from the kernel's LDS base. select_ma_prep's values (O_MAP) are KEPT through the scorer (phase idxscore + idxma): they must not overlap it (TR >= 33: SUB 3 / 4 reached them
    before yf_kfix B moved O_MAP). O_MFR (select_mf) shares O_MAP's bytes by design: another layer kind (phase idxmf)."""
    _TK.configure(TR)
    sub = _SC.IP.score_sub(TR, _SC.CTAS)
    sc, ma, mf = ("idxscore",), ("idxscore", "idxma"), ("idxmf",)
    return [("score.q", _SC.O_Q, _SC.O_W, sc), ("score.w", _SC.O_W, _SC.SCORE_LDS, sc), ("score.cnt", _SC.O_SCNT, _SC.O_SRB, sc),
            ("score.srb", _SC.O_SRB, _SC.O_PF, sc), ("score.pf", _SC.O_PF, _SC.O_PF + 4 * sub * 256 * 8, sc),
            ("ma.map", _TK.O_MAP, _TK.O_MAP + 16 + 256 * 16, ma),
            ("ma.mc", _TK.O_MC, _TK.O_MCH + 1024, ("idxma",)), ("ma.mal", _TK.O_MAL, _TK.O_MAL + 1024, ("idxma",)),
            ("ma.hbo", _TK.O_HBO, _TK.O_HBO + 1024, ("idxma",)), ("ma.hba", _TK.O_HBA, _TK.O_HBA + 1024, ("idxma",)),
            ("mf.mfr", _TK.O_MFR, _TK.O_MFR + 2048, mf)]


ALLOW = {
    frozenset(("ugc_slots", "wts_tail")): "udir: the legacy moe_union's overflow counters O_CNT2 are unused; ugc's slots sit there (union_init's zeroing is before the UG)",
    frozenset(("uni_ent", "wts_tail")): "udir: the legacy moe_union's overflow picks O_OVP are unused; uet's table sits there (nothing on the udir path writes O_OVP)",
    frozenset(("R1(w0-2)", "lst_uni_mq")): "udir: lists / O_MQ unused, the TDM rings live there (moe.py ring comment)",
    frozenset(("R3(w5-7)", "DFL")): "adjacent by construction (DFL ends at R3)",
    frozenset(("dnu_stg0", "lst_uni_mq")): "udir: lists / O_MQ unused; the union down's staging sits there past ring set R1",
}


# ---- (cN ldslife, 12-07) lifetimes across stages (the phase sets above only say "same phase"; a region written in one stage and read in a later
# one is live in every stage between). One row: LdsLife(name, lo, hi, group, first, last, obj) -- bytes [lo, hi) from the kernel's LDS base, the
# wave group (main / helper / kvh), the first and last stage of LAYER_SEQ (the routed CTA's layer in the main waves' order; last before first =
# live across the layer boundary, the sequence read as a ring), obj = the storage's identity (rows of the same obj are the same array seen by
# different groups: not compared). Two rows conflict when their bytes overlap and their stage windows intersect (LIFE_ALLOW: an explicit waiver
# with the barrier / flag that makes it safe). A helper row's window is the main-wave stages during which the helpers may still run that work:
# the synchronisation assumption, written as data. One table per (segment, rows): target (TR) and draft (TRD) run one after the other and are not
# compared with each other; offsets follow the target width's layout. Format for WidthPlan's geom LDS table (P0 "LDS layout"; P3 moves it).
from typing import NamedTuple


class LdsLife(NamedTuple):
    name: str
    lo: int
    hi: int
    group: str
    first: str
    last: str
    obj: str


LAYER_SEQ = ("entry", "A", "kv", "C", "iq", "iw", "score", "topk", "D", "e4", "F", "tp3", "post_a", "rt", "ug", "dn", "push", "post_f")


def stage_a_hi(rows, mts=None):
    """[0, hi) stage A's partial slots: the OFF rounds reuse [0, 6144); the mts ON arm (MT 4..6) puts tile r at 8192 r. mts: None = by MT (both arms
    in the ELF where MT > 3, P1), "off" / "on" / "ab" = the plan's switch mode (P2: "ab" = the union of the arms, "off" = no second slot)."""
    MT = (rows + 15) // 16
    two = (MT > 3) if mts is None else (mts in ("on", "ab") and MT > 3)
    return 8192 * ((-(-MT // 3)) - 1 if two else 0) + 6144


def life_table(seg, rows, flo, ylds=None, mts=None):
    """The LDS lifetime rows of one segment ("target": rows = TR; "draft": rows = TRD) in the target width's layout (flo; ylds = (lo, hi) of the
    TP receive rows y2 in LDS, step.Y2LF)."""
    M = MS
    ktop = M.TOPK if seg == "target" else 3
    ud = M.udir_ok(rows, rows * ktop)
    cnt = (flo + M.O_CNT, flo + M.O_LST)
    wts = (flo + M.O_WTS, flo + M.O_WTS + M.WTS_WORDS * 4)
    out = [
        LdsLife("A.part", 0, stage_a_hi(rows, mts), "main", "A", "A", "A.part"),
        LdsLife("A.bst", AS.ABST_OFF, AS.ABST_END, "main", "A", "A", "A.bst"),   # (stagea-tail abst: filled before the fan-in barrier, read by the GEMM)
        LdsLife("union.cnt_pid", cnt[0], cnt[1], "main", "rt", "dn", "union.cnt_pid"),   # union_init / topk_take (rt) .. dn_union's entries (dn)
        LdsLife("union.wts", wts[0], wts[1], "main", "rt", "dn", "union.wts"),
        # the helpers read the union (ug_union_help: uni_masks / uni_entry; dn_union_shared) until their part 1 ends; the main waves' dn_combine waits
        # their DNU tags before push_row: done by "push" -- the next layer's A cannot meet them
        LdsLife("union.cnt_pid@helpers", cnt[0], cnt[1], "helper", "ug", "push", "union.cnt_pid"),
        LdsLife("union.wts@helpers", wts[0], wts[1], "helper", "ug", "push", "union.wts"),
    ]
    if ylds is not None:   # y2 in LDS: the attention's tp3 sum -> its post (post_a); the FFN's recv_owner (push) -> ffn_post_owner (post_f), read before the next A
        out.append(LdsLife("ylds.attn", ylds[0], ylds[1], "main", "tp3", "post_a", "ylds"))
        out.append(LdsLife("ylds.ffn", ylds[0], ylds[1], "main", "push", "post_f", "ylds"))
    if not ud:   # (the legacy moe_union path: the sorted lists / O_UNI / O_MQ, from the union build to the down)
        out.append(LdsLife("union.lst_uni_mq", flo + M.O_LST, flo + M.O_WTS, "main", "rt", "dn", "union.lst"))
    elif M.dnu_on(rows, ktop):   # (udir) the lists region holds only the union down's staging, within dn
        out.append(LdsLife("dnu_stg0", flo + M.DNU_STG0, flo + M.DNU_STG0 + 8 * M.PALW, "main", "dn", "dn", "dnu_stg0"))
    if ud and seg == "target":   # (ugc / uet: compiled only where the plan says; listed at every udir target width -- the stricter audit)
        out.append(LdsLife("ugc_slots", flo + M.UGC_OFF, flo + M.UGC_OFF + M.UGC_POS * M.UGC_STR, "main", "ug", "ug", "ugc_slots"))
        if M.dnu_on(rows, ktop):
            out.append(LdsLife("uni_ent", flo + M.UNI_NW, flo + M.UNI_ENT + 4 * M.NENT_MAX, "main", "ug", "dn", "uni_ent"))   # built at the UG's entry, read through the down
    return out


LIFE_ALLOW = {}   # frozenset((name1, name2)) -> the reason (which barrier / flag orders them), as gfx950's plain_waive


def _window(first, last):
    ix = {n: i for i, n in enumerate(LAYER_SEQ)}
    f, e = ix[first], ix[last]
    return set(range(f, e + 1)) if f <= e else set(range(f, len(LAYER_SEQ))) | set(range(0, e + 1))   # (last before first: across the layer boundary)


def check_life(TR, flo, trd=None, ylds=None, mts=None):
    """Assert, per segment, that no two LDS rows of different storage overlap in bytes while their stage windows intersect. Returns {segment: rows}
    (describe prints the 16 widths' maps)."""
    tabs = {"target": life_table("target", TR, flo, ylds, mts)}
    if trd is not None:
        tabs["draft"] = life_table("draft", trd, flo, ylds, mts)
    bad = []
    for seg, rows in tabs.items():
        for i, r1 in enumerate(rows):
            for r2 in rows[i + 1:]:
                if r1.obj == r2.obj or frozenset((r1.name, r2.name)) in LIFE_ALLOW:
                    continue
                if r1.lo < r2.hi and r2.lo < r1.hi and _window(r1.first, r1.last) & _window(r2.first, r2.last):
                    bad.append("%s: %s [%d,%d) %s %s..%s x %s [%d,%d) %s %s..%s" % (seg, r1.name, r1.lo, r1.hi, r1.group, r1.first, r1.last,
                                                                                   r2.name, r2.lo, r2.hi, r2.group, r2.first, r2.last))
    assert not bad, "LDS lifetime overlaps at TR=%d: %s" % (TR, "; ".join(bad))
    return tabs


def check(TR, hwoff, rkoff, flo, rk_bytes, other=(), verbose=False, trd=None, ylds=None, *, dg, dnl, x8g_min=15):
    """Assert the LDS map for width TR; returns the table (list of (name, lo, hi))."""
    items = []
    for n, lo, hi in _entry_kv(TR, hwoff):
        items.append((n, lo, hi, ("entry",)))
    items += _moe(TR, flo, dnl, x8g_min)
    items += _attn(TR, "D", dg)
    if AS.d_geom(TR, dg)["NG"] > 1:   # (attn-d-onepass) D's sub-phase lifetimes (the next pass / block's stage written under this one's compute)
        d_life(TR, dg, "D")
        if trd is not None and AS.d_geom(trd, dg)["NG"] > 1:
            d_life(trd, dg, "Dd")
    items += _index(TR)   # (yf_kfix D)
    if trd is not None:
        items += _attn(trd, "Dd", dg)
    items.append(("RKEEP", rkoff, rkoff + rk_bytes, ("ug", "dn", "front", "D", "Dd")))
    for n, lo, hi in other:
        items.append((n, lo, hi, ("rt",) if n.startswith("router") else ("front",)))   # (router.XN: only the HWOFF bound; it sits over RKEEP at TR 19..24 by history: RKEEP is a TR <= 8 region)
    # (yf_ldsfix) the router's LDS regions (offsets past FRONT_LDS_OFF `flo`): gate rows, the square sums, the scores (live after the GEMM only: its own phase), E4's partials; the TP payload warning
    items.append(("router.gate", flo + FS.GL_OFF, flo + FS.XN_OFF, ("rt",)))
    items.append(("router.rs", flo + FS.rs_off(TR), flo + FS.rs_off(TR) + 8 * FS.RSTR(TR) * 4, ("rt",)))
    items.append(("router.scores", flo, flo + 8 * FS.EPR * FS.RSTR(TR) * 4, ("rtscores",)))
    items.append(("E4.part", 0, 16384 * ((TR + 15) // 16), ("e4",)))
    # (stagea-tail abst) stage A's B stash [ABST_OFF, ABST_END) (MT > 1, both segments' rows > 16; listed at every width: the bound holds
    # either way), with what lives in phase "A" on a stage-A CTA: its partial slots (both mts arms), the owner helpers' d2 / d2b tag words
    # (they poll / post them while the main waves run A), the hpp2 helper's C-tag word (D's kvl slot), the helpers' wake words at HWOFF
    items.append(("A.bst", AS.ABST_OFF, AS.ABST_END, ("A",)))
    items.append(("A.part", 0, stage_a_hi(max(TR, trd or 0), "ab"), ("A",)))
    items.append(("A.ps_tags", flo + FS.PS_TAG(TR), flo + FS.PS_TAGF(TR) + 36, ("A",)))
    items.append(("A.hpp", AS.hpp_word(TR, dg), AS.hpp_word(TR, dg) + 4, ("A",)))   # (e4f3 e4a: the K-eighth form's 16 KB a M group; the K-quarter form 8 KB -- the larger bounds both)
    # (tr54-fault) stage F3's per-wave partials [w][16][TR] f32 (attention.F3Q_BASE: 0 up to 8 rows, below the fronts' LDS; 8192 past it,
    # read by tp3_push before the bar_lds that orders tp3_sum's y2 writes). They replace c1's "[TR][20] f32 TP payload at LDS 0" (c1's
    # tp_allreduce: no caller left), whose 80 TR B warning was a stale model of nothing the kernel stores.
    f3q = AS.F3Q_BASE(TR)
    items.append(("F3.q", f3q, f3q + 512 * TR, ("F3",)))
    if f3q == 0:
        assert 512 * TR <= flo, ("F3's partials at LDS 0 run past FRONT_LDS_OFF", TR, flo)
    # (tr54-fault) the heads at the rows they run on (tail.head_rows), each its own phase (the target's at the target tail, the draft's at the
    # draft tail): every byte below HWOFF. head_lds is not monotone in rows (K-phased past 48 rows), so the target width's head does not bound
    # the draft's: TR 54's draft head (QR 45) ran 7936 B past HWOFF over the helpers' and pfdefer's words.
    items.append(("head.target", 0, ST.head_lds(ST.head_rows(TR)), ("head_t",)))
    if trd is not None:
        items.append(("head.draft", 0, ST.head_lds(ST.head_rows(trd)), ("head_d",)))
    bad = []
    if hwoff + 16 + MS.hx.PFW_BYTES > LDS_CAP:   # (band-narrow pfdefer: +16 B of parked-failure words; cN stopcold: +8 B STOP address)
        bad.append("launch smem %d (HWOFF + 16) > the CU's LDS %d" % (hwoff + 16, LDS_CAP))
    for n, lo, hi, ph in items:
        if hi > hwoff:
            bad.append("%s ends %d > HWOFF %d (+%d)" % (n, hi, hwoff, hi - hwoff))
    for i, (n1, l1, h1, p1) in enumerate(items):
        for n2, l2, h2, p2 in items[i + 1:]:
            if set(p1) & set(p2) and l1 < h2 and l2 < h1 and frozenset((n1, n2)) not in ALLOW:
                bad.append("overlap %s [%d,%d) x %s [%d,%d)" % (n1, l1, h1, n2, l2, h2))
    if verbose or bad:
        print("[lds_map] TR=%d HWOFF=%d" % (TR, hwoff))
        for n, lo, hi, ph in sorted(items, key=lambda t: t[1]):
            print("  %-12s [%7d, %7d) %s" % (n, lo, hi, "/".join(ph)))
    assert not bad, "LDS map violations at TR=%d: %s" % (TR, "; ".join(bad))
    check_life(TR, flo, trd, ylds)   # (cN ldslife)
    return [(n, lo, hi) for n, lo, hi, ph in items]

# yf_ldsfix
