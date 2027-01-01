//! PR #42 Verifier (`--pr42-verify`) & Offline Tree Replay CLI (`--replay-tree <path>`):
//! - `[42A]` Gate `G0`: Exact Offline Replay Estimator (`TreeSpark RRSw` vs `Traversal` vs `UniVer` vs `UniVer + CalTree-LR`, `>= +2.0%`)
//! - `[42B]` Gate `G1`: Greedy (`T = 0`) 100% Byte-Identical Parity Check (`1,000` random hybrid trees vs exact argmax)
//! - `[42C]` Gate `G3`: Exact Rational (`BigRat`) Enumeration Proof over `10,000` Random Hybrid Trees (`TVD = 0/1` in EVERY instance)
//! - `[42D]` Gate `G4`: Monte Carlo Chi-Square Exactness Test (`10,000,000` draws, `p > 0.01`, `|Z_τ| <= 3.0`)
//! - `[42E]` CPU Latency Microbenchmark: `CalTree-LR` (29-feature logistic + Beta-Bernoulli) + `UniVer` verifier `< 200 µs/step`
//!
//! 100% pure `std` Rust — ZERO external crates, ZERO CUDA, ZERO GPU required!

use dyalith_sampling::sampling::{
    Rng64, SparseDist, verify_node_children_recursive,
};
use dyalith_sampling::univer_caltree::{
    CalTreeLrCalibrator, DyadicDist, UNIVER_DYADIC_DEN, evaluate_tree_replay_g0,
    expand_hybrid_draft_tree_caltree, generate_synthetic_think_tree_trace, load_vtree_trace,
    prove_univer_exact_rational_g3, run_univer_monte_carlo_g4, verify_hybrid_tree_univer_exact,
    verify_node_children_univer,
};
use std::path::Path;
use std::time::Instant;

/// CLI runner for `--replay-tree <path>` (pass `"synthetic"` for built-in 250-step `<think>`+code-edit trace,
/// or a logged `VTREE001` binary trace file produced by `VOLTA_TRACE_TREE=<path>`).
pub fn run_replay_tree(path: &str) -> Result<(), String> {
    let t0 = Instant::now();
    let (label, steps) = if path == "synthetic" {
        ("synthetic (<think>+code-edit, 250 steps)".to_string(), generate_synthetic_think_tree_trace(250))
    } else {
        (path.to_string(), load_vtree_trace(Path::new(path))?)
    };
    if steps.is_empty() {
        return Err(format!("replay-tree: trace '{label}' contains 0 steps"));
    }
    let rep = evaluate_tree_replay_g0(&steps);
    println!("=========================================================================");
    println!("  PR #42 OFFLINE TREE REPLAY ESTIMATOR (Gate G0 — Exact Analytical E[τ])");
    println!("  Source: {label} ({} steps, {:.2} ms)", rep.steps, t0.elapsed().as_secs_f64() * 1e3);
    println!("=========================================================================");
    println!("  Policy                  | Exact E[τ] | Lift vs RRSw");
    println!("  ------------------------+------------+-------------");
    println!("  TreeSpark RRSw (PR #37) | {:10.4} |    baseline", rep.mean_tau_treespark_rrsw);
    let trav_lift = if rep.mean_tau_treespark_rrsw > 1e-9 {
        100.0 * (rep.mean_tau_traversal - rep.mean_tau_treespark_rrsw) / rep.mean_tau_treespark_rrsw
    } else {
        0.0
    };
    println!("  Traversal (vertical)    | {:10.4} |   {:+8.2}%", rep.mean_tau_traversal, trav_lift);
    println!("  UniVer (exact rational) | {:10.4} |   {:+8.2}%", rep.mean_tau_univer, rep.univer_lift_pct);
    println!(
        "  UniVer + CalTree-LR     | {:10.4} |   {:+8.2}%",
        rep.mean_tau_univer_caltree, rep.univer_caltree_lift_pct
    );
    println!(
        "  Gate G0 (>= +2.0% lift) | {}",
        if rep.g0_pass { "PASS" } else { "BELOW +2.0% THRESHOLD" }
    );
    Ok(())
}

/// Full zero-GPU verification suite for PR #42 (`--pr42-verify`).
pub fn run_pr42_verify(_gpu_id: Option<usize>) -> Result<(), String> {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("  PR #42 VERIFIER — Exact Rational UniVer + CalTree-LR (G0/G1/G3/G4/CPU)");
    println!("=========================================================================");

    // ------------------------------------------------------------------------
    // [42A] Gate G0: Offline Exact Replay Estimator (`>= +2.0%` E[τ] lift)
    // ------------------------------------------------------------------------
    {
        let t0 = Instant::now();
        let steps = generate_synthetic_think_tree_trace(250);
        let rep = evaluate_tree_replay_g0(&steps);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "[42A] Gate G0 Replay ({} steps, {:.1} ms): RRSw={:.4} | Traversal={:.4} | UniVer={:.4} ({:+.2}%) | UniVer+CalTree={:.4} ({:+.2}%)",
            rep.steps,
            ms,
            rep.mean_tau_treespark_rrsw,
            rep.mean_tau_traversal,
            rep.mean_tau_univer,
            rep.univer_lift_pct,
            rep.mean_tau_univer_caltree,
            rep.univer_caltree_lift_pct,
        );
        if rep.mean_tau_univer < rep.mean_tau_treespark_rrsw - 1e-12 {
            return Err(format!(
                "42A Gate G0 FAILED: UniVer ({:.4}) < TreeSpark RRSw ({:.4})",
                rep.mean_tau_univer, rep.mean_tau_treespark_rrsw
            ));
        }
        if !rep.g0_pass || rep.univer_caltree_lift_pct < 2.0 {
            return Err(format!(
                "42A Gate G0 FAILED: UniVer+CalTree lift {:+.2}% < +2.0%",
                rep.univer_caltree_lift_pct
            ));
        }
        println!("  [PASS] 42A Gate G0: UniVer dominates RRSw and UniVer+CalTree-LR achieves {:+.2}% >= +2.0%!", rep.univer_caltree_lift_pct);
    }

    // ------------------------------------------------------------------------
    // [42B] Gate G1: Greedy (T=0) 100% Byte-Identical Parity (1,000 Trees)
    // ------------------------------------------------------------------------
    {
        let t0 = Instant::now();
        const N_TREES: usize = 1_000;
        const V: u32 = 16;
        let mut rng = Rng64::from_seed(0x42B0_1000_DEAD_C0DE);
        let cal = CalTreeLrCalibrator::new();
        let mut total_accepted_toks = 0usize;

        for ti in 0..N_TREES {
            let root_tok = (rng.next_u64() as u32) % V;
            let tree = expand_hybrid_draft_tree_caltree(
                root_tok,
                12,
                4,
                3,
                0.05,
                &cal,
                0.0,
                true,
                (ti & 1) == 0,
                &[],
                &mut rng,
                |path| {
                    let seed = path.iter().fold(ti as u64 + 17, |a, &x| a.wrapping_mul(131).wrapping_add(x as u64));
                    let t1 = (seed as u32) % V;
                    let t2 = ((seed >> 5) as u32 + 1) % V;
                    if t1 == t2 {
                        vec![(t1, 0.78, (seed & 1) == 0)]
                    } else {
                        vec![(t1, 0.78, (seed & 1) == 0), (t2, 0.55, false)]
                    }
                },
                |depth, parent_tok, _path| {
                    let mut entries = Vec::with_capacity(V as usize);
                    let mut sum = 0.0f32;
                    let peak = (parent_tok + (depth as u32) * 3 + (ti as u32)) % V;
                    for t in 0..V {
                        let w = if t == peak {
                            8.0
                        } else {
                            0.2 + (((t.wrapping_mul(19) ^ parent_tok ^ (ti as u32)) % 7) as f32) * 0.15
                        };
                        entries.push((t, w));
                        sum += w;
                    }
                    let mut top1_id = 0u32;
                    let mut top1_p = -1.0f32;
                    for (id, p) in &mut entries {
                        *p /= sum;
                        if *p > top1_p {
                            top1_p = *p;
                            top1_id = *id;
                        }
                    }
                    Ok(SparseDist {
                        entries,
                        top1_id,
                        top1_prob: top1_p,
                    })
                },
            )?;

            // Random greedy (T=0) point-mass argmax targets per node (with 65% hit rate onto an existing child!)
            let mut argmax = vec![0u32; tree.len()];
            let mut sparse_t = Vec::with_capacity(tree.len());
            let mut dyadic_t = Vec::with_capacity(tree.len());
            for v in 0..tree.len() {
                let ch = &tree.children_by_node[v];
                let tok = if !ch.is_empty() && (rng.next_u64() % 100) < 65 {
                    let pick = ch[(rng.next_u64() as usize) % ch.len()];
                    tree.nodes[pick].token
                } else {
                    (rng.next_u64() as u32) % V
                };
                argmax[v] = tok;
                let sp = SparseDist::point_mass(tok);
                dyadic_t.push(DyadicDist::from_sparse(&sp, UNIVER_DYADIC_DEN));
                sparse_t.push(sp);
            }

            // Ground-truth exact autoregressive greedy walk
            let mut gt_nodes = vec![0usize];
            let mut cur = 0usize;
            let gt_bonus = loop {
                let want = argmax[cur];
                if let Some(&ci) = tree.children_by_node[cur].iter().find(|&&c| tree.nodes[c].token == want) {
                    gt_nodes.push(ci);
                    cur = ci;
                } else {
                    break want;
                }
            };
            total_accepted_toks += gt_nodes.len().saturating_sub(1);

            // 1. Full multi-step UniVer
            let mut rng_u = Rng64::from_seed(0x1111 + ti as u64);
            let (u_nodes, _u_toks, u_bonus, _) = verify_hybrid_tree_univer_exact(&tree, &dyadic_t, &mut rng_u);
            if u_nodes != gt_nodes || u_bonus != gt_bonus {
                return Err(format!(
                    "42B Gate G1 FAILED (full UniVer) on tree {ti}: got ({u_nodes:?}, {u_bonus}) != gt ({gt_nodes:?}, {gt_bonus})"
                ));
            }

            // 2. Lazy single-node UniVer
            let mut rng_l = Rng64::from_seed(0x2222 + ti as u64);
            let mut l_nodes = vec![0usize];
            let mut cur_l = 0usize;
            let l_bonus = loop {
                let (acc, bon, _) = verify_node_children_univer(&sparse_t[cur_l], &tree, cur_l, 0, &mut rng_l);
                if let Some(ci) = acc {
                    l_nodes.push(ci);
                    cur_l = ci;
                } else {
                    break bon.unwrap_or(u32::MAX);
                }
            };
            if l_nodes != gt_nodes || l_bonus != gt_bonus {
                return Err(format!(
                    "42B Gate G1 FAILED (node UniVer) on tree {ti}: got ({l_nodes:?}, {l_bonus}) != gt ({gt_nodes:?}, {gt_bonus})"
                ));
            }

            // 3. Legacy TreeSpark RRSw
            let mut rng_r = Rng64::from_seed(0x3333 + ti as u64);
            let mut r_nodes = vec![0usize];
            let mut cur_r = 0usize;
            let r_bonus = loop {
                let (acc, bon, _) = verify_node_children_recursive(&sparse_t[cur_r], &tree, cur_r, 0, &mut rng_r);
                if let Some(ci) = acc {
                    r_nodes.push(ci);
                    cur_r = ci;
                } else {
                    break bon.unwrap_or(u32::MAX);
                }
            };
            if r_nodes != gt_nodes || r_bonus != gt_bonus {
                return Err(format!(
                    "42B Gate G1 FAILED (RRSw) on tree {ti}: got ({r_nodes:?}, {r_bonus}) != gt ({gt_nodes:?}, {gt_bonus})"
                ));
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "[42B] Gate G1 Greedy T=0 Parity ({N_TREES} trees, {total_accepted_toks} accepted draft toks, {:.1} ms): 0/1000 mismatches across Full UniVer, Node UniVer, and RRSw!",
            ms
        );
        println!("  [PASS] 42B Gate G1: 100.00% byte-identical greedy T=0 parity!");
    }

    // ------------------------------------------------------------------------
    // [42C] Gate G3: Exact Rational Enumeration Proof (10,000 Random Trees)
    // ------------------------------------------------------------------------
    {
        let t0 = Instant::now();
        let g3 = prove_univer_exact_rational_g3(10_000)?;
        let sec = t0.elapsed().as_secs_f64();
        println!(
            "[42C] Gate G3 Exact BigRat Proof ({} random hybrid trees, {} sequences, {:.2}s): nonzero_tvd={} | E_RRSw={:.4} -> E_UniVer={:.4} ({:+.2}%)",
            g3.random_trees_verified,
            g3.total_sequences_checked,
            sec,
            g3.nonzero_tvd_instances,
            g3.mean_rrsw_tau,
            g3.mean_univer_tau,
            g3.mean_tau_gain_pct,
        );
        if g3.nonzero_tvd_instances != 0 {
            return Err(format!(
                "42C Gate G3 FAILED: {} instances had nonzero rational TVD!",
                g3.nonzero_tvd_instances
            ));
        }
        if g3.mean_univer_tau <= g3.mean_rrsw_tau {
            return Err(format!(
                "42C Gate G3 FAILED: UniVer mean tau ({:.4}) <= RRSw ({:.4})",
                g3.mean_univer_tau, g3.mean_rrsw_tau
            ));
        }
        println!(
            "  [PASS] 42C Gate G3: TVD = 0/1 EXACT across ALL {} random hybrid trees ({} sequences)!",
            g3.random_trees_verified, g3.total_sequences_checked
        );
    }

    // ------------------------------------------------------------------------
    // [42D] Gate G4: Monte Carlo Chi-Square Exactness Test (10,000,000 Draws)
    // ------------------------------------------------------------------------
    {
        let t0 = Instant::now();
        let g4 = run_univer_monte_carlo_g4(10_000_000, 0x4242_BEEF_1234_5678)?;
        let sec = t0.elapsed().as_secs_f64();
        println!(
            "[42D] Gate G4 Monte Carlo ({} draws, {:.2}s): chi2={:.2} (dof={}) -> p={:.4} | E[τ] obs={:.6} vs exact={:.6} ({:.2}σ)",
            g4.draws,
            sec,
            g4.chi_square,
            g4.dof,
            g4.p_value,
            g4.observed_mean_tau,
            g4.expected_mean_tau,
            g4.tau_z_score,
        );
        if g4.p_value <= 0.01 || g4.tau_z_score > 3.0 {
            return Err(format!(
                "42D Gate G4 FAILED: p={:.5}, z={:.2}σ",
                g4.p_value, g4.tau_z_score
            ));
        }
        println!(
            "  [PASS] 42D Gate G4: 10^7-draw chi-square p={:.4} > 0.01 and |Z_τ|={:.2}σ <= 3.0!",
            g4.p_value, g4.tau_z_score
        );
    }

    // ------------------------------------------------------------------------
    // [42E] CPU Overhead Microbenchmark (< 200 µs/step for CalTree-LR + UniVer)
    // ------------------------------------------------------------------------
    {
        const ITERS: usize = 1_000;
        const V_CERT: usize = 256;
        // Prebuild 16 realistic certified top-256 SparseDists & DyadicDists (`UNIVER_DYADIC_DEN = 2^24`)
        let mut draft_dists = Vec::with_capacity(16);
        let mut target_dyadic = Vec::with_capacity(16);
        for d in 0..16usize {
            let mut entries = Vec::with_capacity(V_CERT);
            let mut sum = 0.0f32;
            for t in 0..V_CERT {
                let rank = ((t + d * 7) % V_CERT) as f32;
                let p = (-0.22 * rank).exp();
                entries.push((t as u32, p));
                sum += p;
            }
            for (_, p) in &mut entries {
                *p /= sum;
            }
            let top1 = entries.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            let sp = SparseDist {
                entries,
                top1_id: top1.0,
                top1_prob: top1.1,
            };
            draft_dists.push(sp.clone());
            // Slightly shifted target distribution
            let mut t_ent = sp.entries.clone();
            if t_ent.len() >= 2 {
                let tmp = t_ent[0].1;
                t_ent[0].1 = 0.7 * tmp + 0.3 * t_ent[1].1;
                t_ent[1].1 = 0.3 * tmp + 0.7 * t_ent[1].1;
            }
            let sp_t = SparseDist {
                entries: t_ent,
                top1_id: sp.top1_id,
                top1_prob: sp.top1_prob,
            };
            target_dyadic.push(DyadicDist::from_sparse(&sp_t, UNIVER_DYADIC_DEN));
        }

        let mut cal = CalTreeLrCalibrator::new();
        let mut rng = Rng64::from_seed(0x42E0_CAFE_1234_5678);
        let mut sink_toks = 0usize;
        let t_draft_start = Instant::now();
        let mut draft_ns = 0u128;
        let mut verify_ns = 0u128;
        for it in 0..ITERS {
            let td0 = Instant::now();
            let tree = expand_hybrid_draft_tree_caltree(
                (it as u32) % 32,
                16,
                5,
                3,
                0.08,
                &cal,
                0.8,
                false,
                true,
                &[],
                &mut rng,
                |path| {
                    let t1 = (path.last().copied().unwrap_or(0) + 1) % (V_CERT as u32);
                    vec![(t1, 0.74, (path.len() & 1) == 0)]
                },
                |depth, parent_tok, _path| {
                    Ok(draft_dists[(depth + (parent_tok as usize)) & 15].clone())
                },
            )?;
            draft_ns += td0.elapsed().as_nanos();

            let tv0 = Instant::now();
            let n = tree.len();
            let (_wn, acc_toks, bonus, outcomes) =
                verify_hybrid_tree_univer_exact(&tree, &target_dyadic[..n], &mut rng);
            cal.update_from_outcomes(&outcomes, 0.8, false);
            verify_ns += tv0.elapsed().as_nanos();
            sink_toks += acc_toks.len() + ((bonus & 1) as usize);
        }
        let total_us_per_step = t_draft_start.elapsed().as_secs_f64() * 1e6 / (ITERS as f64);
        let draft_us = (draft_ns as f64) * 1e-3 / (ITERS as f64);
        let verify_us = (verify_ns as f64) * 1e-3 / (ITERS as f64);
        println!(
            "[42E] CPU Overhead ({ITERS} steps, 16-node V=256 tree, sink={sink_toks}): CalTree-LR={draft_us:.2} µs | UniVer+SGD={verify_us:.2} µs | Total={total_us_per_step:.2} µs/step (budget < 200.0 µs)"
        );
        if total_us_per_step >= 200.0 {
            return Err(format!(
                "42E CPU Latency FAILED: {total_us_per_step:.2} µs/step >= 200.0 µs budget"
            ));
        }
        println!("  [PASS] 42E CPU Overhead: {total_us_per_step:.2} µs/step << 200.0 µs budget!");
    }

    println!("=========================================================================");
    println!(
        "  PR #42 VERIFIER: ALL LOCAL GATES PASSED (G0 + G1 + G3 + G4 + CPU < 200 µs) in {:.2}s!",
        t_all.elapsed().as_secs_f64()
    );
    println!("=========================================================================");
    Ok(())
}
