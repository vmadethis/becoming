//! 石堆 05：自己 = 例外最少的那条规律。规则见 lib.rs 和 stones/05-invariant-self/README.md。
//!
//!   cargo run -p selfinvariant --release -- check   设计自检（种子 101–120），按规则选出 λ
//!   cargo run -p selfinvariant --release            正式实验（种子 5001–5100），λ 用 LAMBDA 环境变量

use selfinvariant::*;

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("check") => check(),
        _ => formal(std::env::var("LAMBDA").ok().and_then(|v| v.parse().ok()).expect("先跑 check 选出 λ，再用 LAMBDA=… 跑正式实验")),
    }
}

fn check() {
    let seeds: Vec<u64> = (101..=120).collect();
    // 自检 1：学会率（M1、Mk 和 λ 无关），以及每个 λ 下 F 的边界
    for kind in [Kind::M1, Kind::Mk] {
        let n = seeds.iter().filter(|&&s| Car::new(kind, s, 0.0).learn().is_some()).count();
        println!("{kind:?} 初始学会 {n}/20");
    }
    let mut chosen = None;
    for &lambda in &LAMBDAS {
        let mut learned = 0;
        let mut ok = 0;
        for &s in &seeds {
            let mut c = Car::new(Kind::F, s, lambda);
            if c.learn().is_some() {
                learned += 1;
                ok += boundary_ok(&c) as usize;
                if s == 101 {
                    println!("  λ={lambda} 种子 101  共享 {}", fmt_aff(&c.g));
                    println!("                   W2 例外 {}", fmt_aff(&c.d[1]));
                    println!("                   W3 例外 {}", fmt_aff(&c.d[2]));
                }
            }
        }
        let pass = learned >= 14 && ok * 5 >= learned * 4;
        println!("λ={lambda}: F 初始学会 {learned}/20，边界对的 {ok}/{learned}  {}", if pass { "通过" } else { "不过" });
        if pass && chosen.is_none() {
            chosen = Some(lambda);
        }
    }
    println!("（正常身体 {}；W2 例外的转向偏置应约 +{CURRENT}；W3 例外的前进一行应约 [-0.25 -0.25]）", fmt_aff(&Aff::BODY));
    let Some(lambda) = chosen else {
        println!("没有 λ 通过自检 1，先修设计");
        return;
    };
    println!("\n按规则选定 λ = {lambda}");

    // 自检 2、3
    let body2 = true_body(false, true);
    let (mut n2, mut ok2, mut n3, mut ok3, mut m1_shift) = (0, 0, 0, 0, vec![]);
    for &s in &seeds {
        for kind in [Kind::F, Kind::M1] {
            let mut c = Car::new(kind, s, lambda);
            let Some((_, t)) = c.learn() else { continue };
            c.to_next_w1(t);
            if kind == Kind::F {
                let before = c.g;
                let mut b = c.clone();
                b.perturb(1);
                n2 += 1;
                let pass2 = effect_dist(&b.g, &body2) < 0.1 && effect_dist(&b.d[0], &Aff::default()) < 0.1;
                ok2 += pass2 as usize;
                let mut w = c.clone();
                w.perturb(2);
                n3 += 1;
                let mut w1_new = Aff::default();
                w1_new.b[0] = -CURRENT;
                let pass3 = effect_dist(&w.g, &before) < 0.03 && effect_dist(&w.d[0], &w1_new) < 0.05;
                ok3 += pass3 as usize;
                if s == 101 {
                    println!("种子 101 B2 后 F 共享 {}（真实 {}）", fmt_aff(&b.g), fmt_aff(&body2));
                    println!("             F W1 例外 {}", fmt_aff(&b.d[0]));
                    println!("种子 101 W 后  F 共享 {}，W1 例外 {}", fmt_aff(&w.g), fmt_aff(&w.d[0]));
                }
            } else {
                let mut w = c.clone();
                w.perturb(2);
                m1_shift.push(w.g.b[0] - c.g.b[0]);
            }
        }
    }
    println!("自检 2（身体变化进到'我'）：{ok2}/{n2}");
    println!("自检 3（世界变化留在世界）：{ok3}/{n3}；M1 的转向偏置平均被拉动 {:+.3}", mean(&m1_shift));
}

fn formal(lambda: f64) {
    let seeds: Vec<u64> = (5001..=5100).collect();
    let fail = CAP + 1;
    // 第 4 列 F0：F 但不做 L1 收缩（λ = 0），预先登记的对照，不参与判定。
    let groups = [(Kind::F, lambda), (Kind::M1, 0.0), (Kind::Mk, 0.0), (Kind::F, 0.0)];
    let res: Vec<Vec<SeedResult>> = groups.iter().map(|&(k, l)| seeds.iter().map(|&s| run(k, s, l)).collect()).collect();
    let col = |g: usize, i: usize| -> Vec<usize> { res[g].iter().map(|r| r.tests[i].and_then(|t| t.0).unwrap_or(fail)).collect() };
    let ok = |g: usize, i: usize| res[g].iter().filter(|r| r.tests[i].is_some_and(|t| t.0.is_some())).count();
    let med = |mut v: Vec<usize>| {
        v.sort();
        let m = v[v.len() / 2];
        if m > CAP { "未恢复".to_string() } else { m.to_string() }
    };
    let err = |g: usize, i: usize| mean(&res[g].iter().filter_map(|r| r.tests[i].map(|t| t.1)).collect::<Vec<_>>());
    println!("{} 个种子，λ = {lambda}。成功数（中位步数）[进入新世界后前 100 步的平均预测误差]", seeds.len());
    println!("{:<22} {:>24} {:>24} {:>24} {:>24}", "", "F 自己分", "M1 一个模型", "Mk 各存一套", "F0 不收缩(对照)");
    print!("{:<22}", "初始学会");
    for g in 0..4 {
        print!(" {:>24}", res[g].iter().filter(|r| r.learned.is_some()).count());
    }
    println!();
    for i in 0..3 {
        print!("{:<22}", TESTS[i]);
        for g in 0..4 {
            print!(" {:>8}（{:>6}）[{:.3}]", ok(g, i), med(col(g, i)), err(g, i));
        }
        println!();
    }
    let learned_f = res[0].iter().filter(|r| r.learned.is_some()).count();
    let bound = res[0].iter().filter(|r| r.boundary).count();
    let (f, m1, mk) = (0, 1, 2);
    let p_b = [perm_test(&col(f, 0), &col(mk, 0)), perm_test(&col(f, 1), &col(mk, 1))];
    let p_w = perm_test(&col(f, 2), &col(m1, 2));
    let p_d = [perm_test(&col(m1, 0), &col(f, 0)), perm_test(&col(m1, 1), &col(f, 1)), perm_test(&col(mk, 2), &col(f, 2))];
    println!("\nF 快于 Mk 的 p：B1 {:.4}  B2 {:.4}", p_b[0], p_b[1]);
    println!("F 快于 M1 的 p：W  {:.4}", p_w);
    println!("M1 快于 F 的 p：B1 {:.4}  B2 {:.4}；Mk 快于 F 的 p：W {:.4}", p_d[0], p_d[1], p_d[2]);
    let a = bound * 5 >= learned_f * 4;
    let b = p_b.iter().all(|&p| p < 0.05);
    let c = p_w < 0.05;
    let d = p_d.iter().all(|&p| p >= 0.05);
    println!("\n(a) 边界自己长出来（F 边界对的 {bound}/{learned_f}，需 ≥ 80%）：{a}");
    println!("(b) 身体知识跟着走（B1、B2 上 F 快于 Mk）：{b}");
    println!("(c) 世界知识留在原地（W 上 F 快于 M1）：{c}");
    println!("(d) 不输专长组：{d}");
    println!("论断：{}", if a && b && c && d { "站住" } else { "被推翻" });
    let learned_f0 = res[3].iter().filter(|r| r.learned.is_some()).count();
    let bound_f0 = res[3].iter().filter(|r| r.boundary).count();
    println!("\n对照 F0（不收缩，不参与判定）：边界对的 {bound_f0}/{learned_f0}");
    for i in 0..3 {
        println!("  {}  F 快于 F0 的 p {:.4}   F0 快于 F 的 p {:.4}", TESTS[i], perm_test(&col(0, i), &col(3, i)), perm_test(&col(3, i), &col(0, i)));
    }
}
