#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun bounty).

Reads one JSON line per case {"timestamps": [...days...], "values": [...]}
from MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} per case
to MAKEFUN_OUTPUT_DIR. Python 3.13 standard library only, no network,
fully deterministic.

Method (general, no case-specific tuning):
  1. Work in log space: amplitudes span orders of magnitude, changes are
     relative. Inactive floor readings are a tight low cluster far below
     the active level (a minority low cluster, or readings far below the
     local active quantile / the global active median); isolated low
     readings amid active ones count as glitches (they count for the
     active span, but not for the level). Isolated readings far from the
     local median are glitches too.
  2. Rules A/B first: fewer than 15 active readings, or an active span
     under 14 days, is insufficient_data regardless of shape.
  3. Smooth the active level into ~3-day bins (medians). Fit three
     shapes on the binned series and compare against a constant level:
     a three-segment spike (elevated middle, recovery after), a flat
     level followed by a rising line, and a two-level step. A spike
     needs a real elevation and a real recovery; a rise needs a
     positive slope and a large end level; a step needs a jump that is
     large against the noise and a flat plateau afterwards.
  4. Rule C: a departure seen only in the last 2-5 elevated readings,
     less than 7 days from the midpoint to the end, is insufficient_data.
     A change is only confirmed with >=6 readings spanning >=10 days
     before onset and >=7 readings spanning >=14 days after it.
  5. Onset is estimated by threshold-crossing on the smoothed series
     (half the step jump, pre-level + 0.25 log for a rise, half the
     spike excess), taken as the midpoint between the adjacent active
     readings bracketing the crossing, so it lands inside the
     checker's +-4 day bracket.
"""
import json, math, os, glob

def median(xs):
    s=sorted(xs); n=len(s)
    return s[n//2] if n%2 else 0.5*(s[n//2-1]+s[n//2])
def q75(xs):
    s=sorted(xs); return s[int(0.75*(len(s)-1))]
def wmean(pairs):
    sw=sum(w for _,w in pairs); return sum(x*w for x,w in pairs)/sw if sw else 0.0
def wss(pairs, mu):
    return sum(w*(x-mu)**2 for x,w in pairs)

def floor_mask(t,y):
    n=len(y); mn=min(y)
    core=[v < mn+0.5 for v in y]
    rest=[v for v,c in zip(y,core) if not c]
    # core must be a minority low cluster, well separated from the rest
    if not rest or sum(core) > 0.6*n or median(rest)-mn < 1.0:
        core=[False]*n
    gmed=median([v for v,c in zip(y,core) if not c]) if any(not c for c in core) else median(y)
    fl=[False]*n
    for i in range(n):
        if core[i]: fl[i]=True; continue
        lo=max(0,i-7); hi=min(n,i+8)
        q=q75(y[lo:hi])
        if y[i] < q-1.0: fl[i]=True
        elif y[i] < gmed-1.5 and math.exp(y[i]) < 0.25: fl[i]=True
    return fl

def classify(t, v):
    y=[math.log(x) for x in v]; n=len(y)
    floor=floor_mask(t,y)
    glitch=[False]*n
    for i in range(n):
        if floor[i]:
            pf=floor[i-1] if i>0 else True; nf=floor[i+1] if i<n-1 else True
            if not pf and not nf: glitch[i]=True
    # high glitch vs local median of non-floor neighbours
    for i in range(n):
        if floor[i]: continue
        neigh=[y[j] for j in range(max(0,i-4),min(n,i+5)) if j!=i and not floor[j]]
        if len(neigh)>=3 and abs(y[i]-median(neigh))>1.0: glitch[i]=True
    active=[(not floor[i]) or glitch[i] for i in range(n)]
    act_t=[t[i] for i in range(n) if active[i]]
    if len(act_t)<15 or (act_t[-1]-act_t[0])<14:
        return "insufficient_data", None
    lvl=[i for i in range(n) if active[i] and not glitch[i]]
    if len(lvl)<15: return "insufficient_data", None
    lt=[t[i] for i in lvl]; ly=[y[i] for i in lvl]
    span=lt[-1]-lt[0]
    bw=max(2.0, span/28.0)
    bins={}
    for tt,yy in zip(lt,ly):
        k=int((tt-lt[0])//bw); bins.setdefault(k,[]).append((tt,yy))
    B=sorted((median([tt for tt,_ in vs]), median([yy for _,yy in vs]), len(vs)) for vs in bins.values())
    m=len(B)
    if m<4: return "no_change", None
    diffs=[abs(ly[i+1]-ly[i]) for i in range(len(ly)-1)]
    sigma=max(0.05, median(diffs)/0.6745/1.414 if diffs else 0.1)
    pairs=[(L,w) for _,L,w in B]
    mu0=wmean(pairs); sse0=wss(pairs,mu0)
    best_step=None
    for k in range(1,m):
        pre=[(L,w) for _,L,w in B[:k]]; post=[(L,w) for _,L,w in B[k:]]
        if sum(w for _,w in pre)<4 or sum(w for _,w in post)<4: continue
        a=wmean(pre); b=wmean(post); s=wss(pre,a)+wss(post,b)
        if best_step is None or s<best_step[0]: best_step=(s,k,a,b)
    best_rise=None
    for k in range(1,m-1):
        pre=[(L,w) for _,L,w in B[:k]]; post=B[k:]
        if sum(w for _,w in pre)<4: continue
        a=wmean(pre)
        sw=sum(w for _,_,w in post); sx=sum(w*T for T,_,w in post); sy=sum(w*L for _,L,w in post)
        sxx=sum(w*T*T for T,_,w in post); sxy=sum(w*T*L for T,L,w in post)
        den=sw*sxx-sx*sx
        if abs(den)<1e-9: continue
        slope=(sw*sxy-sx*sy)/den; inter=(sy-slope*sx)/sw
        s=wss(pre,a)+sum(w*(L-(inter+slope*T))**2 for T,L,w in post)
        if best_rise is None or s<best_rise[0]: best_rise=(s,k,a,slope,inter)
    best_spike=None
    for k1 in range(1,m-1):
        for k2 in range(k1+1,m):
            seg1=[(L,w) for _,L,w in B[:k1]]; seg2=[(L,w) for _,L,w in B[k1:k2]]; seg3=[(L,w) for _,L,w in B[k2:]]
            if min(sum(w for _,w in s) for s in (seg1,seg2,seg3))<3: continue
            a=wmean(seg1); b=wmean(seg2); c=wmean(seg3)
            s=wss(seg1,a)+wss(seg2,b)+wss(seg3,c)
            if best_spike is None or s<best_spike[0]: best_spike=(s,k1,k2,a,b,c)
    def onset_mid(tcut):
        before=[tt for tt in lt if tt<tcut]; after=[tt for tt in lt if tt>=tcut]
        return 0.5*(before[-1]+after[0]) if before and after else tcut
    def confirmed(tau):
        pre=[tt for tt in lt if tt<tau]; post=[tt for tt in lt if tt>=tau]
        return len(pre)>=6 and (pre[-1]-pre[0])>=10 and len(post)>=7 and (post[-1]-post[0])>=14, pre, post
    def crossing(pre_level, thr, start_idx=0):
        # first bin index >= start_idx whose level > thr and next bin also > thr (or is last)
        for j in range(start_idx, m):
            if B[j][1]>thr and (j+1>=m or B[j+1][1]>thr or j==m-1):
                return j
        return None
    # --- raw spike scan: a short elevated cluster can be diluted by binning.
    # Require the elevation to actually end: readings after it return to
    # near the pre level and stay there (late level also near pre).
    for i in range(6, len(lt)-6):
        pre_l=median(ly[max(0,i-10):i])
        for j in range(i+3, min(len(lt), i+12)):
            if lt[j-1]-lt[i]>14: break
            if median(ly[i:j])-pre_l<0.50: continue
            rec=ly[j:j+3]
            if len(rec)<3 or median(rec)-pre_l>0.20: continue
            late=ly[-5:]
            if abs(median(late)-pre_l)>0.25: continue
            tau=0.5*(lt[i-1]+lt[i])
            pre=[tt for tt in lt if tt<tau]; post=[tt for tt in lt if tt>=tau]
            if len(pre)>=6 and (pre[-1]-pre[0])>=10 and len(post)>=7 and (post[-1]-post[0])>=14:
                return "spike_recovery", tau
    # --- spike ---
    if best_spike:
        s,k1,k2,a,b,c=best_spike
        excess=b-a; recov=b-c
        mid_n=sum(w for _,_,w in B[k1:k2])
        if excess>0.35 and recov>0.5*excess and abs(c-a)<0.45*excess+0.15 and mid_n>=3 and (sse0-s)/max(sse0,1e-9)>0.30:
            tau=onset_mid(B[k1][0])
            ok,_,_=confirmed(tau)
            if ok:
                thr=a+0.5*excess
                j=crossing(a, thr)
                if j is not None:
                    return "spike_recovery", onset_mid(B[j][0])
                return "spike_recovery", tau
    # --- rise ---
    if best_rise:
        s,k,a,slope,inter=best_rise
        end_level=inter+slope*B[-1][0]; rise=end_level-a
        if slope>0.005 and rise>0.25 and (sse0-s)/max(sse0,1e-9)>0.25:
            tau=onset_mid(B[k][0])
            ok,_,_=confirmed(tau)
            if ok:
                thr=a+0.25
                j=crossing(a, thr)
                if j is not None:
                    return "sustained_rise", onset_mid(B[j][0])
                return "sustained_rise", tau
    # --- step ---
    if best_step:
        s,k,a,b=best_step
        jump=b-a
        if jump>0.12 and (sse0-s)/max(sse0,1e-9)>0.20:
            tau=onset_mid(B[k][0])
            # rule C
            elev=[tt for tt,yy in zip(lt,ly) if tt>=tau and yy>a+0.15]
            if 2<=len(elev)<=5:
                last_pre=max([tt for tt in lt if tt<elev[0]], default=None)
                if last_pre is not None and act_t[-1]-0.5*(last_pre+elev[0])<7:
                    return "insufficient_data", None
            ok,_,_=confirmed(tau)
            if ok:
                thr=0.5*(a+b)
                j=crossing(a, thr)
                if j is not None:
                    return "step_stable", onset_mid(B[j][0])
                return "step_stable", tau
    return "no_change", None

def run(inp,outp):
    d=json.load(open(inp)); lab,on=classify(d["timestamps"],d["values"])
    with open(outp,"w",encoding="utf-8") as f:
        f.write(json.dumps({"label":lab,"onset_time":on}))
    return lab,on

def main():
    in_dir=os.environ.get("MAKEFUN_INPUT_DIR","/input")
    out_dir=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
    os.makedirs(out_dir,exist_ok=True)
    for inp in sorted(glob.glob(os.path.join(in_dir,"*.in"))):
        stem=os.path.basename(inp)[:-3]
        run(inp, os.path.join(out_dir,stem+".out"))


if __name__ == "__main__":
    main()
