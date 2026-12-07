//! 诊断（不参与判定）：身体变化后继续轮换，变化会不会从各世界的例外挪进共享部分。
use selfinvariant::*;
fn main() {
    let body2 = true_body(false, true);
    for lambda in [0.0001, 0.0] {
        println!("λ={lambda}（共享部分离新身体的效果差；各世界例外的大小）");
        for s in [101u64, 102, 105] {
            let mut c = Car::new(Kind::F, s, lambda);
            let Some((_, t)) = c.learn() else { continue };
            c.to_next_w1(t);
            c.reverse_right = true;
            let mut line = format!("  种子 {s}:");
            for t in 0..15 * 3 * VISIT {
                c.here = (t / VISIT) % 3;
                c.step();
                if (t + 1) % (3 * 3 * VISIT) == 0 {
                    let ex: Vec<String> = (0..3).map(|k| format!("{:.2}", effect_dist(&c.d[k], &true_exception(k)))).collect();
                    line += &format!(" 第{}圈 共享差 {:.2} 例外[{}] |", (t + 1) / (3 * VISIT), effect_dist(&c.g, &body2), ex.join(" "));
                }
            }
            println!("{line}");
        }
    }
}
