"""Markdown summary of claim_check.py outputs (dsec_<tag>.json, onempx_<tag>.json, dsecflow_<tag>.json). Slurm only:
    sbatch ... cpu_job.sbatch $W/claim_check_report.py --tag full
Writes measure/claim_check/report_<tag>.md and prints it."""
import argparse
import json
import os

OUT_DIR = "/fs/nexus-projects/DVS_Encodings/adaptive_perception/real/host_runs/measure/claim_check"


def num(x, k=3, sign=True):
    return "nan" if x is None else (f"{x:+.{k}f}" if sign else f"{x:.{k}f}")


def f(d, k=3, pct=False):
    if d is None:
        return "-"
    s = 100.0 if pct else 1.0
    v, c = d.get("value", d.get("share")), d.get("ci", [None, None])
    if isinstance(v, list):
        un = d.get("ci_unreliable") or [False] * len(v)
        return " / ".join(f(dict(value=x, ci=cc, ci_unreliable=u), k, pct) for x, cc, u in zip(v, c, un))
    if v is None:
        return "nan"
    c = c if c else [None, None]
    sc = lambda x: None if x is None else x * s  # noqa: E731
    flag = "*" if d.get("ci_unreliable") is True else ""
    return f"{num(sc(v), k)} [{num(sc(c[0]), k)}, {num(sc(c[1]), k)}]{flag}"


def vec(d, k=3):
    if d is None:
        return "-"
    return " / ".join(num(x, k, False) for x in d["value"])


def detection(name, J, L):
    L.append(f"\n## {name}: detection (M1)\n")
    L.append(f"proxy: {json.dumps({k: J['proxy'][k] for k in ('ego_key', 'frames', 'fit_failed_share', 'ego_quartiles', 'cap_rejected_share_of_candidate_blocks', 'box_flow_vs_gt_velocity_spearman_x', 'box_flow_vs_gt_velocity_spearman_y', 'between_seq_share_of_ego_variance', 'spearman_ego_vs_frame_density')})}\n")
    L.append(f"cuts: ego_t {J['cuts']['ego_t']}, size {J['cuts']['size_edges']}, ev_dens {J['cuts']['ev_dens']}, ev_contrast {J['cuts']['ev_contrast']}\n")
    for run, R in J["runs_out"].items():
        L.append(f"\n### {run}\n")
        L.append("| subset | n | miss | ego-unknown n (miss) | by size S/M/L | by ego T1/T2/T3 (pooled) | by ego (within) |")
        L.append("|---|---|---|---|---|---|---|")
        for sn, o in R.items():
            b, bw = o["blocks"]["dens|pooled"], o["blocks"]["dens|within"]
            eu = o["ego_unknown"]
            L.append(f"| {sn} | {o['n_boxes']} | {f(o['miss_overall'])} | {eu['n']} ({eu['miss']}) | {vec(b['by_size'])} | {vec(b['by_ego'])} | {vec(bw['by_ego'])} |")
        L.append("\nP1 small minus large (miss rate, standardised):\n")
        L.append("| subset | dens|pooled: |events,ego | @T1 | @T3 | DiD T3-T1 | contrast|within: |events,ego | DiD | hit_f | hit30 | hitc | hit IoU small-large |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for sn, o in R.items():
            c, cw = o["blocks"]["dens|pooled"]["contrasts"], o["blocks"]["contrast|within"]["contrasts"]
            h = o["hit_defs"]
            L.append(f"| {sn} | {f(c['small_minus_large|events,ego'])} | {f(c['small_minus_large|events@T1'])} | {f(c['small_minus_large|events@T3'])} | "
                     f"{f(c['small_minus_large_DiD_T3_vs_T1|events'])} | {f(cw['small_minus_large|events,ego'])} | {f(cw['small_minus_large_DiD_T3_vs_T1|events'])} | "
                     f"{f(h['hit_f']['contrasts']['small_minus_large|events,ego'])} | {f(h['hit30']['contrasts']['small_minus_large|events,ego'])} | "
                     f"{f(h['hitc']['contrasts']['small_minus_large|events,ego'])} | {f(o.get('hit_iou_small_minus_large|ego'))} |")
        L.append("\nP2 low minus high event tertile (miss rate, | size, ego) and its T3-T1 DiD, per event measure and ego cut:\n")
        L.append("| subset | measure | by events lo/mid/hi | low-high | @T1 | @T3 | DiD T3-T1 (pooled) | DiD T3-T1 (within) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for sn, o in R.items():
            for em in ("dens", "contrast", "excess"):
                c, cw = o["blocks"][f"{em}|pooled"], o["blocks"][f"{em}|within"]
                L.append(f"| {sn} | {em} | {vec(c['by_events'])} | {f(c['contrasts']['lowev_minus_highev|size,ego'])} | "
                         f"{f(c['contrasts']['lowev_minus_highev|size@T1'])} | {f(c['contrasts']['lowev_minus_highev|size@T3'])} | "
                         f"{f(c['contrasts']['lowev_minus_highev_DiD_T3_vs_T1|size'])} | {f(cw['contrasts']['lowev_minus_highev_DiD_T3_vs_T1|size'])} |")
        L.append("\nEgo effect on misses (T3 minus T1): total (| size) and direct (| size, events), and logistic AMEs:\n")
        L.append("| subset | total dens|pooled | total within | direct dens|pooled | direct dens|within | direct contrast|within | AME A (no FE) | AME A_fe | AME C_fe |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for sn, o in R.items():
            B = o["blocks"]
            lg = o.get("logit", {})
            g = lambda m: f(lg[m]["AME_egoT3_vs_T1"]) if m in lg else "-"  # noqa: E731
            L.append(f"| {sn} | {f(B['dens|pooled']['contrasts']['ego_T3_minus_T1|size'])} | {f(B['dens|within']['contrasts']['ego_T3_minus_T1|size'])} | "
                     f"{f(B['dens|pooled']['contrasts']['ego_T3_minus_T1|size,events'])} | {f(B['dens|within']['contrasts']['ego_T3_minus_T1|size,events'])} | "
                     f"{f(B['contrast|within']['contrasts']['ego_T3_minus_T1|size,events'])} | {g('A')} | {g('A_fe')} | {g('C_fe')} |")
        L.append("\nLogistic coefficients (FE models) and ego -> events:\n")
        L.append("| subset | C_fe z_log2_contrast | C_fe contrast:egoT3 | A_fe events:egoT3 | A_fe size:egoT3 | B_fe z_log_ego | B_fe z_log_vrel | B_fe z_log_vimg | log2 contrast by ego T1/T2/T3 (pooled) | contrast T3-T1 | size (within) | low-contrast share by ego |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for sn, o in R.items():
            lg = o.get("logit", {})
            if "C_fe" not in lg:
                continue
            cc = lambda m, k: f(lg[m]["coef"].get(k)) if m in lg and k in lg[m]["coef"] else "-"  # noqa: E731
            ev = o["ego_to_events"]
            L.append(f"| {sn} | {cc('C_fe', 'z_log2_contrast')} | {cc('C_fe', 'z_log2_contrast:egoT3')} | {cc('A_fe', 'z_log1p_events:egoT3')} | "
                     f"{cc('A_fe', 'z_log_size:egoT3')} | {cc('B_fe', 'z_log_ego')} | {cc('B_fe', 'z_log_vrel')} | {cc('B_fe', 'z_log_vimg')} | "
                     f"{vec(ev['mean_log2_contrast|pooled'], 2)} | {f(ev['mean_log2_contrast_T3_minus_T1|size|pooled'])} | "
                     f"{f(ev['mean_log2_contrast_T3_minus_T1|size|within'])} | {vec(ev['low_event_share_contrast|pooled'])} |")
        L.append("\nSpeed (pooled dens tensor) and ego deciles:\n")
        L.append("| subset | miss by vrel <.5/.5-2/>2 | by vimg | vrel slow-fast | size,events,ego | vimg slow-fast | size,events,ego | miss by ego decile |")
        L.append("|---|---|---|---|---|---|---|---|")
        for sn, o in R.items():
            if "speed_contrasts" not in o:
                continue
            s = o["speed_contrasts"]
            L.append(f"| {sn} | {vec(o['by_vrel'])} (n {o['by_vrel']['n']}) | {vec(o['by_vimg'])} | {f(s['vrel_slow_minus_fast|size,events,ego'])} | "
                     f"{f(s['vimg_slow_minus_fast|size,events,ego'])} | {vec(o['by_ego_decile'])} |")


def tracking(J, L):
    L.append("\n## DSEC tracking (P3)\n")
    for run, T in J["tracking"].items():
        L.append(f"\n### {run}\n")
        for sn, o in T.items():
            if sn == "note":
                continue
            L.append(f"\n#### subset {sn}\n")
            L.append("| quantity | base tracker | coasting-output tracker |")
            L.append("|---|---|---|")
            for k in ("idsw_with_gap", "loss_with_gap", "idsw_gap_low_event", "loss_gap_low_event", "idsw_gap_low_event_contrast",
                      "loss_gap_low_event_contrast", "idsw_gap_small", "loss_gap_small", "idsw_gap_egoT3", "loss_gap_egoT3"):
                a, b = o.get(k), o.get(k + "_coasttrk")
                L.append(f"| {k} | {f(a)} (n {a['n']}) | {f(b)} (n {b['n']}) |")
            for k in ("idsw_gap_len_quartiles", "loss_gap_len_quartiles"):
                L.append(f"| {k} | {o.get(k)} | {o.get(k + '_coasttrk')} |")
            L.append("")
            L.append("| gap-row quantity | value |")
            L.append("|---|---|")
            for k in ("gap_rows_low_event", "gap_rows_low_event_contrast", "gap_rows_low_event_excess"):
                L.append(f"| {k} (n {o[k]['n_rows']}) | {f(o[k])} ; detected-row ref {f(o[k + '_matched_rows_ref'])} ; by size S/M/L {f(o[k + '_by_size'])} |")
            for ek in ("", "_within"):
                L.append(f"| gap_row_rate_by_ego{ek} | {f(o['gap_row_rate_by_ego' + ek])} ; T3-T1 {f(o['gap_row_rate_T3_minus_T1' + ek])} |")
                L.append(f"| low-event share of gap rows by ego{ek} | {f(o['gap_rows_low_event_by_ego' + ek])} ; contrast {f(o['gap_rows_low_event_contrast_by_ego' + ek])} |")
                for fk in ("idsw_base", "loss_base", "idsw_coast", "loss_coast"):
                    L.append(f"| {fk} per eligible row by ego{ek} (x1000) | {f(o[f'rate_{fk}_per_row_by_ego{ek}'], 2, True).replace('+', '')} |")
            L.append(f"| gaps after detection | {o['gaps_after_detection']} |")
            if "coast" in o:
                L.append("\n| coast variant | rows | HOTA | dHOTA combined | dHOTA per-seq mean [CI] | per 1000 rows |")
                L.append("|---|---|---|---|---|---|")
                for v, c in o["coast"].items():
                    if v == "base":
                        L.append(f"| base | - | {100 * c['HOTA']:.2f} | - | - | - |")
                    elif "dHOTA_combined" in c:
                        L.append(f"| {v} | {c['rows']} | {100 * c['HOTA']:.2f} | {100 * c['dHOTA_combined']:+.2f} | "
                                 f"{100 * c['dHOTA_per_seq_mean']:+.2f} [{num(c['ci'][0] and 100 * c['ci'][0], 2)}, {num(c['ci'][1] and 100 * c['ci'][1], 2)}] | "
                                 f"{100 * c['dHOTA_combined_per_1000_rows']:+.1f} |")
                    else:
                        L.append(f"| {v} | - | - | ratio {num(c['value'], 2, False)} [{num(c['ci'][0], 2, False)}, {num(c['ci'][1], 2, False)}] | - | - |")


def flow(J, L):
    L.append("\n## DSEC-Flow proxy validation\n")
    L.append(f"frames {J['frames']}, GT stopped share {J['gt_stopped_share']:.4f}, GT median quartiles {J['gt_median_quartiles']}, "
             f"cap-rejected share {J['cap_rejected_share_of_candidate_blocks']:.5f}, best key {J['best_key']} (passes {J['best_key_passes']})\n")
    L.append("| key | rho vs GT median [CI] | within-seq median | vs GT bottom | vs GT at blocks | tercile agreement | extreme swap | AUC moving vs stopped | stopped in lowest tercile |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k, o in J["keys"].items():
        r = o["vs_gt_median"]
        L.append(f"| {k} | {r['rho']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['within_seq_median']:.3f} | {o['vs_gt_bottom_median']['rho']:.3f} | "
                 f"{o['vs_gt_blocks_median']['rho']:.3f} | {o.get('tercile_agreement', float('nan')):.3f} | {o.get('extreme_tercile_swap', float('nan')):.3f} | "
                 f"{o.get('auc_moving_vs_stopped', float('nan')):.3f} | {o.get('stopped_frames_in_lowest_tercile', float('nan')):.3f} |")
    fd = J["frame_density_vs_gt_median"]
    L.append(f"| frame density (naive) | {fd['rho']:.3f} [{fd['ci'][0]:.3f}, {fd['ci'][1]:.3f}] | {fd['within_seq_median']:.3f} | | | | | | |")
    L.append(f"\nblocks: {J.get('blocks')}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--flow-tag", default="full")
    a = ap.parse_args()
    L = [f"# claim_check report ({a.tag})\n", "CI = per-sequence bootstrap 95%; * = fewer than 95% finite replicates.\n"]
    p = os.path.join(OUT_DIR, f"dsecflow_{a.flow_tag}.json")
    if os.path.exists(p):
        flow(json.load(open(p)), L)
    for ds in ("dsec", "onempx"):
        p = os.path.join(OUT_DIR, f"{ds}_{a.tag}.json")
        if not os.path.exists(p):
            continue
        J = json.load(open(p))
        detection(ds, J, L)
        if "tracking" in J:
            tracking(J, L)
    s = "\n".join(L)
    open(os.path.join(OUT_DIR, f"report_{a.tag}.md"), "w").write(s)
    print(s)


if __name__ == "__main__":
    main()
