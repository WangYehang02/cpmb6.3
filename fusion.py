"""Label-free rank fusion. The detector never receives a dataset ID or seed."""
import json
import numpy as np
from edge import midrank as rank


def corr(a,b):
    u,v = a-a.mean(),b-b.mean()
    scale = np.sqrt(np.sum(u*u)*np.sum(v*v))
    return float(np.clip(np.sum(u*v)/scale,-1,1)) if scale else 0.


class Fusion:
    def __init__(self, arrays, edge):
        self.info = json.loads(str(arrays["info"]))
        self.angular = self.info["reference_type"] == "angular"
        self.predictable = self.info["graph_predictability"] > self.info["predictability_cutoff"]
        self.ref = arrays["reference"]
        self.anchor = arrays["anchor"]
        self.energy = rank(arrays["energy"])
        self.edge = edge
        self.arrays = arrays
        self.ranks = {}

    def read(self,key):
        if key not in self.ranks:
            self.ranks[key] = rank(self.arrays[key])
        return self.ranks[key]

    def score(self, remove="", *, base=0., energy_weight=1.5, edge_weight=1., power=1.):
        name = {"latent_shift":"flow", "residual":"flow", "centroid":"centroid"}.get(remove,"shift")
        if not self.predictable and name=="shift": name="flow"
        if remove=="agreement" and name=="shift":
            if corr(self.read("ae"),self.read("flow")) >= corr(self.read("ae"),self.read("shift")):
                name="flow"
        if remove=="flow": name="ae"
        p, anchor = self.ref, self.anchor
        smooth = not self.angular and abs(corr(self.read(name),p))>abs(corr(self.read(name+"_q"),p))
        suffix = "" if (smooth and remove!="smoothing") or remove=="always_smooth" else "_q"
        a = self.read("ae"+suffix)
        f = self.read(name+suffix)
        # Prefer direct decoding where it agrees much more strongly with the feature anchor.
        w = base
        if self.predictable and not self.angular and remove not in {"anchor","direct"}:
            ca, cf = corr(a,anchor),corr(f,anchor)
            w += (1-base)*np.clip(3*(ca*ca-cf*cf),0.,1.)
        if remove=="direct": w=0.
        if remove=="flow": w=1.
        if remove=="adaptive": w=.5
        raw = rank(w*a+(1-w)*f) if 0<w<1 else (a if w==1 else f)
        rho = corr(raw,p)
        invert = rho<=-.1 if self.angular else rho<np.sqrt(.5)
        oriented = 1-raw if invert and remove!="polarity" else raw
        diag = dict(direct_weight=float(w),rho=rho,smoothed=not suffix,flip=bool(invert and remove!="polarity"),
                    anchor_weight=0.,residual_weight=0.)
        use_energy = remove not in {"residual","energy"}
        ref = 0. if remove=="reference" else 1.
        if self.angular:
            # Positive error polarity: accumulate evidence across incident edges.
            # Reversed polarity: preserve single-node detail in the ego-only embedding.
            if invert:
                residual = self.energy
                rw = energy_weight if use_energy else 0.
            else:
                residual = self.edge
                rw = edge_weight if remove not in {"residual","edge"} else 0.
            diag["residual_weight"] = rw/(1.+ref+rw)
            return (oriented+ref*p+rw*residual)/(1.+ref+rw),diag
        rw = 0.
        energy = self.energy
        if not self.predictable and use_energy:
            align = corr(oriented,energy)
            rw = energy_weight*align**2
            if align<0: energy = 1-energy
        prior = 1-p if corr(oriented,p)<0 else p
        score = (oriented+.05*ref*prior+rw*energy)/(1+.05*ref+rw)
        diag["residual_weight"] = rw/(1+.05*ref+rw)
        if self.predictable and remove not in {"anchor","anchor_mix"}:
            # Strong concordance means the anchor measures the same phenomenon as the raw error.
            # Otherwise let radial variation and disagreement determine fallback strength.
            c = corr(raw,anchor)
            if c*c>=.5:
                mix = c*c
                if corr(oriented,anchor)<0: anchor=1-anchor
            else:
                mix = max(0.,2*self.info["radial_share"]-1)*max(0.,1-2*abs(rho))**power
            if mix>0: score = (1-mix)*rank(score)+mix*anchor
            diag["anchor_weight"] = mix
        return score,diag
