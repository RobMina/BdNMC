"""V1 (normalisation) and V2 (distributions) of the JAX port against the stock reference sets, with the thresholds
and binning frozen in v_config.json (its sha256 goes into the result).

Inputs per point <stem>: port shards validation/out/v/<stem>/shard*.npz; stock electrons
validation/out/stock/<stem>.npz (extract_stock.py); stock unweighted log phase0/out/ref/<stem>/O2/log.txt; stock
weighted replica logs phase0/out/ref_w/<stem>_r*/O2/log.txt.
Usage: compare_v.py [--config v_config.json] [--port-dir dir] [--json out.json] [--stock-dir dir] [--points stem ...]
(port shards in <port-dir>/<stem>/, default validation/out/v). A config's "unweighted_dirs" maps a point to its stock
unweighted run directory when that is not phase0/out/ref/<stem>/O2. --stock-dir takes the stock electrons from
another directory (a repeat reference) and --points runs a subset; V1 and the overall verdicts then cover only those
points, so such a result is not a V1/V2 verdict of the config. A config's "stock_runs" moves the stock run directories
(DEFAULT_RUNS), for example to split reference parts run on another machine.
A config whose V1 has "normalise_by_vnum" true (Inelastic_Dark_Matter, whose stock Vnum comes from a Monte Carlo
width integral that differs by up to ~1 % from run to run) compares se / Vnum: each stock run's se is divided by its
own logged Vnum and multiplied by the port's (deterministic) Vnum, and the port's Vnum is checked against the mean of
the stock runs' Vnum separately ("vnum_check"; V1 also needs its pull within "vnum_max_abs_pull", or, when every
stock run logs the same Vnum, a relative difference within "vnum_rtol").
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bdnmc_jax import card as cardmod, output, pipeline, rng, shards  # noqa: E402
from bdnmc_jax.constants import MASS_NEUTRON, MASS_PROTON  # noqa: E402

CONFIG = ROOT / "validation" / "v_config.json"
NOTE = 'V2 not applicable: the frozen config\'s "V2" is null (a signal whose stock run writes no events)'
# stock run directories (globs relative to gpu/, {stem} = point); a config's "stock_runs" overrides them and may give
# "unweighted_parts" (base -> number of split parts, phase0/make_split_ref_cards.py) and "weighted_replicas"
DEFAULT_RUNS = {"unweighted": "phase0/out/ref/{stem}/O2", "weighted": "phase0/out/ref_w/{stem}_r*/O2"}
SE = re.compile(r"^Predicted number of signal events = (\S+)", re.M)
ACC = re.compile(r" Events: (\S+) V_num: ", re.M)
TRIALS = re.compile(r"^Number of trials = (\d+)", re.M)
VNUM = re.compile(r" (?:Events|Weight): \S+ V_num: (\S+)", re.M)  # unweighted | weighted runs


# --- V1 ------------------------------------------------------------------------------------------------------------

def run_logs(stem, pattern, expected=None):
    logs = sorted(ROOT.glob(pattern.format(stem=stem) + "/log.txt"))
    if expected is not None and len(logs) != expected:
        raise ValueError(f"{stem}: {len(logs)} runs match {pattern}, expected {expected}")
    return logs


# stock bf45d75 SignalDecay_2: in a weighted run (no burn-in, pMax 0) every candidate with probability > 0 is accepted,
# and one whose probability underflows (~5e-324, a slow chi_2) makes generate_decay_time miss [t1, t2] 500 times:
# stock throws and the run ends there (Inelastic_Dark_Matter DM2_Signal_Decay, 2 of 8 replicas at 5e7 trials)
STOCK_ABORT = "has failed 500 times due to numerical errors"


def drop_aborted(logs):
    """The finished runs of `logs` and those stock terminated with STOCK_ABORT; any other unfinished run raises."""
    done, aborted = [], []
    for p in logs:
        text = p.read_text()
        if SE.search(text):
            done.append(p)
        elif any(STOCK_ABORT in q.read_text(errors="replace") for q in (p, p.with_name("time.txt")) if q.exists()):
            # stock's stderr is in the run's time.txt (stock_array_uva.sh)
            aborted.append(p)
        else:
            raise ValueError(f"{p}: unfinished stock run")
    return done, aborted


def run_vnum(text):
    """A stock run's total Vnum: the sum of its channels' logged V_num."""
    return sum(float(x) for x in VNUM.findall(text))


def _half_ulp(x):
    """Half a unit in the last printed digit of a logged number ("2.00574e+11": 5e5)."""
    mant, _, exp = x.lower().partition("e")
    digits = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (int(exp or 0) - digits)


def run_vnum_resolution(text):
    """The resolution of run_vnum: stock prints V_num to 6 significant digits (2.5e-6 relative at 2.00574e+11)."""
    return sum(_half_ulp(x) for x in VNUM.findall(text))


def stock_unweighted(logs, vnum=None):
    """se of one unweighted run, or of split parts (each with its own seed and pMax): the trial-weighted mean of the
    parts' se; sigma = se / sqrt(accepted events of all parts). With `vnum` each part's se is scaled to it (se / the
    part's own Vnum x vnum)."""
    trials = se_trials = acc = 0.0
    for p in logs:
        text = p.read_text()
        n = int(TRIALS.search(text).group(1))
        trials += n
        se_trials += n * float(SE.search(text).group(1)) * (1.0 if vnum is None else vnum / run_vnum(text))
        acc += sum(float(x) for x in ACC.findall(text))
    se = se_trials / trials
    return se, se / math.sqrt(acc)


def stock_weighted(logs, vnum=None):
    """The replicas' mean se and its error (stdev / sqrt(n)); with `vnum` each replica's se is scaled to it."""
    texts = [p.read_text() for p in logs]
    ses = [float(SE.search(t).group(1)) * (1.0 if vnum is None else vnum / run_vnum(t)) for t in texts]
    if len(ses) < 2:
        raise ValueError(f"{len(ses)} weighted replicas")
    return statistics.fmean(ses), statistics.stdev(ses) / math.sqrt(len(ses)), len(ses)


def vnum_check(logs, port_vnum, v1c):
    """The port's Vnum against the stock runs' logged Vnum (mean, stdev / sqrt(n)): a pull, or, when every run logs
    the same Vnum (a deterministic production rate), the relative difference."""
    texts = [p.read_text() for p in logs]
    vs = [run_vnum(t) for t in texts]
    mean = statistics.fmean(vs)
    sig = statistics.stdev(vs) / math.sqrt(len(vs)) if len(vs) > 1 else 0.0
    rel = port_vnum / mean - 1
    out = {"port": port_vnum, "stock_mean": mean, "stock_sigma": sig, "n": len(vs), "rel_diff": rel}
    if sig > 0:
        out["pull"] = (port_vnum - mean) / sig
        out["pass"] = bool(abs(out["pull"]) <= v1c["vnum_max_abs_pull"])
    else:
        # every run logs the same Vnum: |rel| within vnum_rtol, or within the log's printed digits when those are
        # coarser (stock's 6 significant digits are 2.5e-6 at 2.00574e+11, coarser than v_config_idm's 1e-6)
        res = max(run_vnum_resolution(t) for t in texts) / mean
        out["log_resolution"] = res
        out["pass"] = bool(abs(rel) <= max(v1c["vnum_rtol"], res))
    return out


def port_v1(res):
    c, n, scale = res["candidates"], res["trials"], res["vnum"] * res["efficiency"]
    w = np.where(c["ang_ok"], c["prob"], 0.0).astype(np.float64)  # a float32 run's weights summed in float64
    if "timing" in c:
        w = w * c["timing"]  # timing_cut: each DM counts with its timing factor (stock's scat_list)
    trial_id = c["block"].astype(np.int64) * rng.BLOCK + c["trial"]  # global block: unique over channels too
    uniq, inv = np.unique(trial_id, return_inverse=True)
    per_trial = np.bincount(inv, weights=w)
    if len(res.get("channels", ())) > 1:
        # stratified: each channel's per-trial variance on its own trials, scaled by its Vnum / trials x efficiency
        chan = np.zeros(len(uniq), np.int64)
        chan[inv] = c["channel"]
        se_w, var_s = 0.0, 0.0
        for i, ch in enumerate(res["channels"]):
            if not ch["trials"]:
                continue
            x, s = per_trial[chan == i], ch["vnum"] / ch["trials"] * res["efficiency"]
            se_w += x.sum() * s
            var_s += ((x ** 2).sum() - x.sum() ** 2 / ch["trials"]) * s * s
        sigma_w = math.sqrt(var_s)
    else:
        var = (per_trial ** 2).sum() - per_trial.sum() ** 2 / n
        se_w, sigma_w = w.sum() / n * scale, math.sqrt(var) / n * scale
    out = pipeline.finish(res)
    return {"se_weighted": se_w, "sigma_weighted": sigma_w,
            "se_unweighted": out["se"], "sigma_unweighted": out["se"] / math.sqrt(max(out["accepted"], 1)),
            "accepted": out["accepted"], "pmax": out["pmax"], "trials": n, "hits": res["n_hits"],
            "parent_over_bar": res["parent_over_bar"]}


# --- V2 ------------------------------------------------------------------------------------------------------------

def _theta(p4):
    return np.arccos(p4[:, 3] / np.linalg.norm(p4[:, 1:], axis=1))


def variables(electron, dm, parent, vertex, mass=None, lepton2=None):
    """The V2 variables. `mass`: each row's target mass for a nucleon signal, whose energy E_e is then rebuilt from
    its momentum (output.recoil_energy): a float32 run cannot hold a nucleus's T in its stored energy. `lepton2`
    (Dark_Scalar, `electron` then the first decay lepton and `dm` the scalar): adds the second lepton's energy E_l2
    and the leptons' opening angle open_angle."""
    # in float64 also for a float32 run: acos near 1 in float32 resolves angles only to ~3.5e-4 rad
    electron, dm, parent, vertex = (np.asarray(a, dtype=np.float64) for a in (electron, dm, parent, vertex))
    th = _theta(electron)
    e_e = electron[:, 0] if mass is None else output.recoil_energy(electron[:, 1:], mass)
    out = {"E_e": e_e, "theta_e": th, "E_e_theta_e2": electron[:, 0] * th ** 2, "E_chi": dm[:, 0],
           "theta_chi": _theta(dm), "vertex_x": vertex[:, 0], "vertex_y": vertex[:, 1], "vertex_z": vertex[:, 2],
           "parent_p": np.linalg.norm(parent[:, 1:], axis=1), "parent_theta": _theta(parent)}
    if lepton2 is not None:
        l2 = np.asarray(lepton2, dtype=np.float64)
        p1, p2 = electron[:, 1:], l2[:, 1:]
        out |= {"E_l2": l2[:, 0],
                "open_angle": np.arctan2(np.linalg.norm(np.cross(p1, p2), axis=1), np.sum(p1 * p2, axis=1))}
    return out


def channel_fraction(stock_names, port_channel, w, stock_label="Decay_Muon", port_label=1):
    """A category's share: stock's share of rows labelled `stock_label` (binomial) against the port's weighted share
    of rows labelled `port_label` (its variance from the weights), and their pull. Dark_Scalar: the mu mu share;
    Inelastic_Dark_Matter: the chi_2 share of the scattered DM and the neutron (or second material) share."""
    n = len(stock_names)
    fs = float(np.mean(np.asarray(stock_names) == stock_label)) if n else 0.0
    mu = np.asarray(port_channel) == port_label
    fp = float(w[mu].sum() / w.sum())
    var_p = float(np.sum(w * w * (mu - fp) ** 2) / w.sum() ** 2)
    # stock's binomial variance at its own share is 0 when none (or all) of its rows are in the category, which turns a
    # port share far below 1/n (Axion_Dark_Photon's A' share at a decaying A', ~1e-11) into a large pull although stock's
    # count is what that share predicts; there it takes the port's share (the share under H0)
    f0 = fs if 0 < fs < 1 else fp
    sig = math.sqrt(f0 * (1 - f0) / max(n, 1) + var_p)
    return {"stock": fs, "port": fp, "pull": (fp - fs) / sig if sig > 0 else (0.0 if fp == fs else math.inf)}


def chi2_test(xs, xp, w, nbins, min_expected):
    """Two-sample chi2 of normalised shapes: stock unweighted counts against port weighted sums."""
    if not (np.isfinite(xs).all() and np.isfinite(xp).all() and np.isfinite(w).all()):
        return {"fail": "non-finite values"}
    edges = np.quantile(xs, np.linspace(0, 1, nbins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    if np.any(np.diff(edges) <= 0):
        return {"fail": "degenerate stock quantiles"}
    n = np.histogram(xs, edges)[0].astype(float)
    wi = np.histogram(xp, edges, weights=w)[0]
    si = np.histogram(xp, edges, weights=w * w)[0]
    if n.min() < min_expected:
        return {"fail": f"stock bin with {n.min():.0f} < {min_expected}"}
    if (wi <= 0).any():
        return {"fail": "empty port bin"}
    N, W = n.sum(), wi.sum()
    chi2 = float((((W * n - N * wi) ** 2) / (W * W * n + N * N * si)).sum())
    ndf = nbins - 1
    return {"chi2": chi2, "ndf": ndf, "p": float(stats.chi2.sf(chi2, ndf)), "n_stock": int(N),
            "n_port": int(len(xp)), "port_eff_n": float(W * W / si.sum())}


def tail_test(xs, xp, w, q):
    cut = np.quantile(xs, q)
    fs = (xs > cut).mean()
    ss = math.sqrt(fs * (1 - fs) / len(xs))
    W = w.sum()
    fp = w[xp > cut].sum() / W
    sp = math.sqrt((w[xp > cut] ** 2).sum()) / W
    return {"cut": float(cut), "stock": float(fs), "port": float(fp), "pull": float((fp - fs) / math.hypot(ss, sp))}


def v2_tests(vs, vp, w, v2c):
    """The config's V2 histograms (and conditional slices) and tail tests: reference sample `vs` (unweighted) against
    the weighted sample (`vp`, `w`). Returns (histograms, tails)."""
    hist = {}
    for name in v2c["variables"]:
        hist[name] = chi2_test(vs[name], vp[name], w, v2c["n_bins"], v2c["min_expected_per_bin"])
    cond = v2c["conditional"]
    qs = np.quantile(vs[cond["in_quantiles_of"]], np.linspace(0, 1, cond["n_slices"] + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    for k in range(cond["n_slices"]):
        ms = (vs[cond["in_quantiles_of"]] > qs[k]) & (vs[cond["in_quantiles_of"]] <= qs[k + 1])
        mp = (vp[cond["in_quantiles_of"]] > qs[k]) & (vp[cond["in_quantiles_of"]] <= qs[k + 1])
        hist[f"{cond['variable']}|{cond['in_quantiles_of']}_q{k}"] = chi2_test(
            vs[cond["variable"]][ms], vp[cond["variable"]][mp], w[mp], v2c["n_bins"], v2c["min_expected_per_bin"])
    tails = {name: tail_test(vs[name], vp[name], w, v2c["tails"]["stock_quantile"]) for name in v2c["tails"]["variables"]}
    return hist, tails


def stock_target_masses(xs, card_path):
    """Each stock row's target mass from its recoil line's name (`target_name`, nucleon signals), with the masses
    stock uses: the card's material mass (coherent) or the nucleon's; None for an electron sample."""
    if "target_name" not in xs.files or set(map(str, xs["target_name"])) <= {"Electron"}:
        return None
    card = cardmod.parse_card(card_path)
    table = ({"proton": MASS_PROTON, "neutron": MASS_NEUTRON, "Proton": MASS_PROTON, "Neutron": MASS_NEUTRON}
             | {m.name: m.mass for m in card.materials})
    return np.array([table[str(n)] for n in xs["target_name"]])


def idm_target_masses(res, live):
    """Inelastic_Dark_Matter: each live row's target mass (target = scatter channel, two directions per target);
    None for an electron target or DM2_Signal_Decay."""
    card = cardmod.parse_card(res["card"])
    targets = output._idm_targets(card)
    if targets is None or targets[0][0] == "Electron":
        return None
    return np.array([t[1] for t in targets])[res["candidates"]["target"][live] // 2]


def idm_fractions(xs, res, live, w, card_path):
    """Inelastic_Dark_Matter's category pulls: the chi_2 share of the scattered (or decayed) DM, and for NCE_nucleon
    the share of the second target (neutron, or the second material)."""
    c = res["candidates"]
    out = {}
    if len(set(map(int, xs["dm_state"]))) > 1 or len(set(map(int, c["dm_state"][live]))) > 1:
        out["chi2_fraction"] = channel_fraction(xs["dm_state"], c["dm_state"][live], w, 2, 2)
    targets = output._idm_targets(cardmod.parse_card(card_path))
    if targets is not None and len(targets) > 1:
        out["target_fraction"] = channel_fraction(xs["target_name"], c["target"][live] // 2, w, targets[1][0], 1)
    return out


def port_v2_sample(res):
    c = res["candidates"]
    live = c["ang_ok"] & (c["prob"] > 0)
    w = c["prob"][live].astype(np.float64)  # histogram sums in float64 also for a float32 run
    if len(res.get("channels", ())) > 1:
        w = w * pipeline.channel_scale(res, np.flatnonzero(live))  # rows of different channels, each at its own scale
    mass = output.target_masses(res, np.flatnonzero(live)) if "dm_state" not in c else idm_target_masses(res, live)
    l2 = c["lepton2"][live] if "lepton2" in c else None
    return variables(c["electron"][live], c["dm"][live], c["parent"][live], c["vertex"][live], mass, l2), w


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--port-dir", type=Path, default=ROOT / "validation" / "out" / "v")
    ap.add_argument("--json", type=Path, default=ROOT / "validation" / "out" / "v_result.json")
    ap.add_argument("--stock-dir", type=Path, default=ROOT / "validation" / "out" / "stock")
    ap.add_argument("--points", nargs="+")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    v1c, v2c = cfg["V1"], cfg["V2"]
    runs = DEFAULT_RUNS | cfg.get("stock_runs", {})
    points = args.points or cfg["points"]
    if not set(points) <= set(cfg["points"]):
        raise ValueError(f"points not in {args.config.name}: {sorted(set(points) - set(cfg['points']))}")
    out = {"config": args.config.name, "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
           "port_dir": str(args.port_dir), "stock_dir": str(args.stock_dir), "points": {}}
    if args.points:
        out["subset"] = points
    pulls, pvals, tails, fails, vnum_fails = [], [], [], [], []
    for stem in points:
        res = pipeline.merge(shards.load_all((args.port_dir / stem).glob("shard*.npz")))
        if res["trials"] != res["n_trials"]:
            raise ValueError(f"{stem}: shards cover {res['trials']} of {res['n_trials']} trials")
        p1 = port_v1(res) | {"backend": res.get("backend", "cpu"), "device": res.get("device"),
                             "wall_s": res.get("wall_s")}
        base = stem.rsplit("_m", 1)[0]
        vnorm = res["vnum"] if v1c.get("normalise_by_vnum") else None
        w_logs, w_aborted = drop_aborted(run_logs(stem, runs["weighted"], runs.get("weighted_replicas")))
        sw, sw_sig, nrep = stock_weighted(w_logs, vnorm)
        if stem in cfg.get("unweighted_dirs", {}):
            u_logs = [ROOT / cfg["unweighted_dirs"][stem] / "log.txt"]
        else:
            parts = runs.get("unweighted_parts", {})  # by point, or by its base without the _m<mass> suffix
            u_logs = run_logs(stem, runs["unweighted"], parts.get(stem, parts.get(base, 1)))
        su, su_sig = stock_unweighted(u_logs, vnorm)
        pull = (p1["se_weighted"] - sw) / math.hypot(p1["sigma_weighted"], sw_sig)
        pulls.append(pull)
        point = {"port": p1, "stock_weighted": [sw, sw_sig, nrep], "stock_unweighted": [su, su_sig],
                 "pull_main": pull,
                 "rel_diff_secondary": p1["se_weighted"] / su - 1,
                 "secondary_ok": abs(p1["se_weighted"] - su) <= max(0.01 * su, 2 * math.hypot(p1["sigma_weighted"], su_sig)),
                 "port_unweighted_vs_stock_weighted_pull":
                     (p1["se_unweighted"] - sw) / math.hypot(p1["sigma_unweighted"], sw_sig)}
        if w_aborted:
            point["stock_aborted"] = [str(p.parent.relative_to(ROOT)) for p in w_aborted]
            print(f"{stem}: {len(w_aborted)} weighted replicas ended by stock's decay-time abort, {nrep} used")
        if vnorm is not None:
            point["vnum_check"] = vnum_check(w_logs + u_logs, res["vnum"], v1c)
            vnum_fails += [] if point["vnum_check"]["pass"] else [stem]
        if v2c is None:  # V2 not applicable (stock writes no events for this signal): V1 and the secondary only
            out["points"][stem] = point | {"V2": {}, "tails": {}}
            print(f"{stem}: port se_w {p1['se_weighted']:.5g} ± {p1['sigma_weighted']:.2g}, stock se_w {sw:.5g} ± "
                  f"{sw_sig:.2g}, pull {pull:+.2f}; no V2")
            continue
        xs_all = np.load(args.stock_dir / f"{stem}.npz")
        vs = variables(xs_all["electron"], xs_all["dm"], xs_all["parent"], xs_all["vertex"],
                       stock_target_masses(xs_all, ROOT / "phase0" / "cards" / "ref" / f"{stem}.dat"),
                       xs_all["lepton2"] if "lepton2" in xs_all.files else None)
        vp, w = port_v2_sample(res)
        v2p = v2c
        if "variables_dm2_decay" in v2c and "lepton2" in xs_all.files:  # Inelastic_Dark_Matter's DM2_Signal_Decay
            v2p = v2c | {"variables": v2c["variables_dm2_decay"]}  # (and Axion_Dark_Photon's DP decays)
        if stem in v2c.get("variables_by_point", {}):  # e.g. a point whose stock events have no parent line
            v2p = v2p | {"variables": v2c["variables_by_point"][stem]}
        hist, tl = v2_tests(vs, vp, w, v2p)
        c = res["candidates"]
        live = c["ang_ok"] & (c["prob"] > 0)
        if "dm_state" in c:  # Inelastic_Dark_Matter: the chi_2 and second-target shares, tail-like pulls
            # (Axion_Dark_Photon: the A' share)
            tl |= idm_fractions(xs_all, res, live, w, ROOT / "phase0" / "cards" / "ref" / f"{stem}.dat")
        elif "channel_fraction" in v2c:  # Dark_Scalar's mu mu share, a tail-like pull
            tl["channel_fraction"] = channel_fraction(xs_all["lepton_name"], c["decay_channel"][live], w)
        for name, h in hist.items():
            if "fail" in h:
                fails.append(f"{stem} {name}: {h['fail']}")
            else:
                pvals.append(h["p"])
        tails += [t["pull"] for t in tl.values()]
        point |= {"V2": hist, "tails": tl}
        out["points"][stem] = point
        print(f"{stem}: port se_w {p1['se_weighted']:.5g} ± {p1['sigma_weighted']:.2g}, stock se_w {sw:.5g} ± "
              f"{sw_sig:.2g}, pull {pull:+.2f}; min V2 p {min((h.get('p', 0) for h in hist.values())):.3g}")
    n = len(pulls)
    chi2 = sum(p * p for p in pulls)
    v1 = {"max_abs_pull": max(abs(p) for p in pulls), "mean_pull": statistics.fmean(pulls),
          "chi2": chi2, "ndf": n, "chi2_p": float(stats.chi2.sf(chi2, n))}
    v1["pass"] = bool(v1["max_abs_pull"] <= v1c["max_abs_pull_per_point"]
                  and abs(v1["mean_pull"]) * math.sqrt(n) <= v1c["max_abs_mean_pull_times_sqrt_n"]
                  and v1["chi2_p"] >= v1c["min_chi2_p_value_over_points"] and not vnum_fails)
    if v1c.get("normalise_by_vnum"):
        v1["vnum_failed"] = vnum_fails
    if v2c is None:
        v2 = {"applicable": False, "pass": None, "note": NOTE}
    else:
        ks = stats.kstest(pvals, "uniform").pvalue if pvals else 0.0
        v2 = {"n_tests": len(pvals), "n_failed_closed": len(fails), "failed_closed": fails, "ks_uniform_p": float(ks),
              "min_p": float(min(pvals)) if pvals else None, "max_abs_tail_pull": max(abs(t) for t in tails)}
        v2["pass"] = bool(not fails and ks > v2c["pass_ks_uniform_p_min"] and v2["min_p"] > v2c["pass_min_single_p"]
                      and v2["max_abs_tail_pull"] <= v2c["tails"]["max_abs_pull"])
    out |= {"V1": v1, "V2": v2}
    args.json.write_text(json.dumps(out, indent=1, default=lambda o: o.item()))  # numpy scalars
    print(json.dumps({"V1": v1, "V2": {k: v for k, v in v2.items() if k != "failed_closed"}}, indent=1))
    for f in fails:
        print("FAILED CLOSED:", f)


if __name__ == "__main__":
    main()
