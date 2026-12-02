"""One line per result file of compare_v.py or compare_precision.py: the V1 and V2 verdicts and statistics; with
--points, one line per point as well (pull, and for a precision result the relative se difference, the fraction of
electrons at theta_e = 0, and the smallest V2 p-value).
Usage: summarize_v.py result.json [...] [--points [--hists] [--tails]]
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--points", action="store_true")
    ap.add_argument("--hists", action="store_true", help="with --points: every V2 histogram's p-value")
    ap.add_argument("--tails", action="store_true", help="with --points: every tail test's pull")
    args = ap.parse_args()
    for f in args.files:
        d = json.loads(f.read_text())
        if "V1" not in d:
            continue  # not a compare_v / compare_precision result
        v1, v2 = d["V1"], d["V2"]
        head = (f"{f.name:28s} V1 {'pass' if v1['pass'] else 'FAIL'} max|pull| {v1['max_abs_pull']:.2f} mean "
                f"{v1['mean_pull']:+.2f} chi2 p {v1['chi2_p']:.2f} | ")
        if v2.get("applicable", True) is False:
            print(head + "V2 n/a (" + v2.get("note", "") + ")")
        else:
            print(head + f"V2 {'pass' if v2['pass'] else 'FAIL'} KS p {v2['ks_uniform_p']:.2f} min p {v2['min_p']:.2g} "
                  f"max|tail pull| {v2['max_abs_tail_pull']:.2f} failed closed {v2['n_failed_closed']}")
        ps = [h["p"] for p in d["points"].values() for h in p["V2"].values() if "p" in h]
        print(f"{'':28s} V2 p-values: {len(ps)}, {sum(x < 0.05 for x in ps)} below 0.05 ({0.05 * len(ps):.1f} "
              f"expected), {sum(x < 0.01 for x in ps)} below 0.01 ({0.01 * len(ps):.1f})")
        if not args.points:
            continue
        for stem, p in d["points"].items():
            pull = p.get("pull_main", p.get("pull_se_weighted"))
            min_p = min((h.get("p", 0.0) for h in p["V2"].values()), default=float("nan"))
            extra = ""
            if "rel_diff_se_weighted" in p:
                extra = (f" se_w f32/f64-1 {p['rel_diff_se_weighted']:+.2e}"
                         f" theta_e=0 {p['fraction_theta_e_zero']['float32']:.2e}")
            if "stock_weighted" in p:  # compare_v: port against stock weighted, and the secondary (stock unweighted)
                extra = (f" port/stock_w-1 {p['port']['se_weighted'] / p['stock_weighted'][0] - 1:+.2%}"
                         f" secondary {p['rel_diff_secondary']:+.2%} ({'ok' if p['secondary_ok'] else 'outside'})")
            print(f"    {stem:24s} pull {pull:+.2f}{extra} min V2 p {min_p:.2g}")
            if args.hists:
                print("        " + "  ".join(f"{k} {h['p']:.1e}" if "p" in h else f"{k} {h['fail']}"
                                             for k, h in p["V2"].items()))
            if args.tails:
                print("        tails: " + "  ".join(f"{k} {t['pull']:+.2f}" for k, t in p.get("tails", {}).items()))


if __name__ == "__main__":
    main()
