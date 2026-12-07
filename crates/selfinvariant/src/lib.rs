//! 石堆 05：自己 = 例外最少的那条规律（实验本体）。
//!
//! 世界、小车、食物、能量、"稳定"、R′ 式学习、本体感觉都沿用石堆 04（crates/selfworld）。
//! 新的是三个世界和三组身体模型。
//!
//! 三个世界（小车知道自己在哪个）：W1 平地；W2 水流（每步多转 +0.1）；W3 泥地（前进速度减半）。
//! 小车按 W1 → W2 → W3 轮换，每个世界待 VISIT 步，每个世界的食物各自独立。
//!
//! 运动模型都是 [转向, 前进] = A × [左轮, 右轮] + b。三组用同一种表示：
//!   有效模型 = 共享部分 g + 当前世界的部分 d[k]
//! 只在"更新哪部分、要不要收缩"上不同：
//!   F  自己分：误差同时更新 g（慢，时间尺度一整轮）和 d[k]（快），d[k] 每步做 L1 软阈值（例外越少越好）。
//!      哪部分是身体没有告诉它。
//!   M1 一个模型：只有 g，d 恒为 0。
//!   Mk 各存一套：g 恒为 0，d[k] 是第 k 个世界自己的完整模型，互不共享。

use std::f64::consts::PI;

pub const SIZE: f64 = 100.0;
pub const EAT_R: f64 = 4.0;
pub const FOOD_N: usize = 3;
pub const DECAY: f64 = 0.0005;
pub const FOOD_E: f64 = 0.05;
pub const THETA: f64 = 0.5;
pub const STABLE: usize = (2.0 * THETA / DECAY) as usize;
pub const CAP: usize = 20_000;
pub const LEARN_CAP: usize = 60_000;
/// 学会前至少完整轮换的圈数，保证每个世界都去过（自检 1 第二次没过后加的修正，见 README）。
pub const MIN_ROUNDS: usize = 3;
pub const NOISE: f64 = 0.1;
pub const SPAN: f64 = 3.0;
pub const JUMP: f64 = 1.0;
pub const PLAST: f64 = 0.01;
pub const TAU: f64 = 100.0;
pub const ETA: f64 = 0.02;
/// F 的共享部分的学习率：时间尺度 = 一整轮轮换（自检 1 第一次没过后加的设计修正，见 README）。
pub const ETA_G: f64 = 1.0 / (3.0 * VISIT as f64);
pub const TURN: f64 = 0.3;
pub const A0: [[f64; 2]; 2] = [[-TURN, TURN], [0.5, 0.5]];
pub const VISIT: usize = 1000;
pub const STAY: usize = 3000;
pub const CURRENT: f64 = 0.1;
pub const MUD: f64 = 0.5;
pub const LAMBDAS: [f64; 4] = [0.0001, 0.0003, 0.001, 0.003];
pub const TESTS: [&str; 3] = ["B1 左右轮对调→W2", "B2 右轮反转→W2", "W  W1 新水流→W3"];

#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut r = Rng(seed ^ stream.wrapping_mul(0xD1B5_4A32_D192_ED03));
        r.0 = r.next();
        r
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    F,
    M1,
    Mk,
}
pub const KINDS: [Kind; 3] = [Kind::F, Kind::M1, Kind::Mk];

/// 一个仿射运动模型：[转向, 前进] = a × 指令 + b。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Aff {
    pub a: [[f64; 2]; 2],
    pub b: [f64; 2],
}
impl Aff {
    pub const BODY: Aff = Aff { a: A0, b: [0.0; 2] };
    pub fn add(&self, o: &Aff) -> Aff {
        let mut r = *self;
        for i in 0..2 {
            for j in 0..2 {
                r.a[i][j] += o.a[i][j];
            }
            r.b[i] += o.b[i];
        }
        r
    }
    pub fn predict(&self, u: [f64; 2]) -> [f64; 2] {
        std::array::from_fn(|i| self.a[i][0] * u[0] + self.a[i][1] * u[1] + self.b[i])
    }
    fn learn(&mut self, err: [f64; 2], u: [f64; 2], eta: f64) {
        for i in 0..2 {
            self.a[i][0] += eta * err[i] * u[0];
            self.a[i][1] += eta * err[i] * u[1];
            self.b[i] += eta * err[i];
        }
    }
    fn shrink(&mut self, lambda: f64) {
        let s = |v: &mut f64| *v = v.signum() * (v.abs() - lambda).max(0.0);
        for i in 0..2 {
            s(&mut self.a[i][0]);
            s(&mut self.a[i][1]);
            s(&mut self.b[i]);
        }
    }
    /// 和另一个模型的最大元素差。
    pub fn dist(&self, o: &Aff) -> f64 {
        let mut m: f64 = 0.0;
        for i in 0..2 {
            m = m.max((self.a[i][0] - o.a[i][0]).abs()).max((self.a[i][1] - o.a[i][1]).abs());
        }
        m
    }
}

pub fn delta(a: f64, b: f64) -> f64 {
    let d = b - a;
    d - SIZE * (d / SIZE).round()
}

#[derive(Clone)]
pub struct Car {
    pub kind: Kind,
    pub lambda: f64,
    pub q: [f64; 3],
    pub x: f64,
    pub y: f64,
    pub h: f64,
    pub energy: f64,
    pub rbar: f64,
    pub here: usize,
    pub food: [Vec<(f64, f64)>; 3],
    pub world: Rng,
    pub noise: Rng,
    pub draw: Rng,
    // 真实的身体和世界（小车看不到）
    pub swap: bool,
    pub reverse_right: bool,
    pub current: [f64; 3],
    pub mud: [bool; 3],
    // 小车的模型
    pub g: Aff,
    pub d: [Aff; 3],
    // 辅助记录：预测误差绝对值之和
    pub err_sum: f64,
}

impl Car {
    pub fn new(kind: Kind, seed: u64, lambda: f64) -> Self {
        let mut init = Rng::new(seed, 1);
        let mut world = Rng::new(seed, 2);
        let food = std::array::from_fn(|_| (0..FOOD_N).map(|_| (world.uniform() * SIZE, world.uniform() * SIZE)).collect());
        let (g, d) = match kind {
            Kind::Mk => (Aff::default(), [Aff::BODY; 3]),
            _ => (Aff::BODY, [Aff::default(); 3]),
        };
        Car {
            kind,
            lambda,
            q: std::array::from_fn(|_| init.uniform() * 2.0 - 1.0),
            x: init.uniform() * SIZE,
            y: init.uniform() * SIZE,
            h: init.uniform() * 2.0 * PI,
            energy: 1.0,
            rbar: 0.0,
            here: 0,
            food,
            world,
            noise: Rng::new(seed, 3),
            draw: Rng::new(seed, 4),
            swap: false,
            reverse_right: false,
            current: [0.0, CURRENT, 0.0],
            mud: [false, false, true],
            g,
            d,
            err_sum: 0.0,
        }
    }

    /// 小车在当前世界用的模型。
    pub fn model(&self) -> Aff {
        self.g.add(&self.d[self.here])
    }

    /// 用模型把"想要的轮子指令"换算成实际发出的指令：想要的运动 = 正常身体下这组指令的运动。
    pub fn invert(&self, m: [f64; 2]) -> [f64; 2] {
        let want = Aff::BODY.predict(m);
        let md = self.model();
        let want = [want[0] - md.b[0], want[1] - md.b[1]];
        let [[p, q], [r, s]] = md.a;
        let det = p * s - q * r;
        if det.abs() < 1e-3 {
            return m;
        }
        [((s * want[0] - q * want[1]) / det).clamp(-1.0, 1.0), ((-r * want[0] + p * want[1]) / det).clamp(-1.0, 1.0)]
    }

    pub fn step(&mut self) {
        let k = self.here;
        let mut s = [0.0f64; 2];
        for (i, side) in [1.0, -1.0].into_iter().enumerate() {
            let axis = self.h + side * PI / 4.0;
            for &(fx, fy) in &self.food[k] {
                let (dx, dy) = (delta(self.x, fx), delta(self.y, fy));
                let dist = (dx * dx + dy * dy).sqrt().max(1e-9);
                s[i] += ((dx * axis.cos() + dy * axis.sin()) / dist).max(0.0) * (-dist / 30.0).exp();
            }
        }
        let [same, cross, bias] = self.q;
        let pre = [same * s[0] + cross * s[1] + bias, cross * s[0] + same * s[1] + bias];
        let m: [f64; 2] = std::array::from_fn(|i| (pre[i].tanh() + NOISE * self.noise.normal()).clamp(-1.0, 1.0));
        let sent = self.invert(m);

        // 真实的身体和世界
        let mut wheel = sent;
        if self.swap {
            wheel.swap(0, 1);
        }
        if self.reverse_right {
            wheel[1] = -wheel[1];
        }
        let turn = TURN * (wheel[1] - wheel[0]) + self.current[k];
        let v = (wheel[0] + wheel[1]) / 2.0 * if self.mud[k] { MUD } else { 1.0 };
        self.h += turn;
        self.x = (self.x + v * self.h.cos()).rem_euclid(SIZE);
        self.y = (self.y + v * self.h.sin()).rem_euclid(SIZE);

        // 本体感觉修正模型
        let pred = self.model().predict(sent);
        let err = [turn - pred[0], v - pred[1]];
        self.err_sum += err[0].abs() + err[1].abs();
        match self.kind {
            Kind::F => {
                self.g.learn(err, sent, ETA_G);
                self.d[k].learn(err, sent, ETA);
                self.d[k].shrink(self.lambda);
            }
            Kind::M1 => self.g.learn(err, sent, ETA),
            Kind::Mk => self.d[k].learn(err, sent, ETA),
        }

        // 能量
        let mut intake = 0.0;
        self.energy -= DECAY;
        for i in 0..self.food[k].len() {
            let (fx, fy) = self.food[k][i];
            if delta(self.x, fx).hypot(delta(self.y, fy)) < EAT_R {
                self.energy += FOOD_E;
                intake += FOOD_E;
                self.food[k][i] = (self.world.uniform() * SIZE, self.world.uniform() * SIZE);
            }
        }
        self.energy = self.energy.clamp(0.0, 1.0);

        // R′ 式学习（三组相同）
        self.rbar += (intake - DECAY - self.rbar) / TAU;
        if self.draw.uniform() < PLAST * (-self.rbar / DECAY).clamp(0.0, 1.0) {
            for v in self.q.iter_mut() {
                *v = (*v + JUMP * self.draw.normal()).clamp(-SPAN, SPAN);
            }
        }
    }

    /// 轮换着走，直到连续 STABLE 步能量 ≥ θ。返回 (进入稳定前的步数, 总步数)；超时 None。
    pub fn learn(&mut self) -> Option<(usize, usize)> {
        let mut calm = 0;
        for t in 0..LEARN_CAP + STABLE {
            self.here = (t / VISIT) % 3;
            self.step();
            calm = if self.energy >= THETA { calm + 1 } else { 0 };
            if calm >= STABLE && t + 1 >= MIN_ROUNDS * 3 * VISIT {
                return Some((t + 1 - STABLE, t + 1));
            }
        }
        None
    }

    /// 学会后接着轮换，直到下一次进入 W1。
    pub fn to_next_w1(&mut self, t: usize) {
        let mut t = t;
        while t % (3 * VISIT) != 0 {
            self.here = (t / VISIT) % 3;
            self.step();
            t += 1;
        }
        self.here = 0;
    }

    /// 待在当前世界不动，直到稳定。返回用了多少步（None = 超时）。
    pub fn settle(&mut self) -> Option<usize> {
        let mut calm = 0;
        for t in 0..CAP + STABLE {
            self.step();
            calm = if self.energy >= THETA { calm + 1 } else { 0 };
            if calm >= STABLE {
                return Some(t + 1 - STABLE);
            }
        }
        None
    }

    /// 在 W1 施加第 i 个测试的扰动，留 STAY 步；返回之后要去的世界。
    pub fn perturb(&mut self, i: usize) -> usize {
        match i {
            0 => self.swap = true,
            1 => self.reverse_right = true,
            _ => self.current[0] = -CURRENT,
        }
        for _ in 0..STAY {
            self.step();
        }
        if i < 2 { 1 } else { 2 }
    }
}

/// 真实身体（随当前扰动）。
pub fn true_body(swap: bool, reverse_right: bool) -> Aff {
    let mut a = A0;
    if swap {
        for row in a.iter_mut() {
            row.swap(0, 1);
        }
    }
    if reverse_right {
        for row in a.iter_mut() {
            row[1] = -row[1];
        }
    }
    Aff { a, b: [0.0; 2] }
}

/// 判定边界时用的几组典型指令（小车大多在往前开）。
pub const PROBE: [[f64; 2]; 4] = [[1.0, 1.0], [0.5, 0.5], [1.0, 0.5], [0.5, 1.0]];

/// 两个模型在典型指令下预测出的运动最多差多少。
pub fn effect_dist(m: &Aff, target: &Aff) -> f64 {
    let mut worst: f64 = 0.0;
    for u in PROBE {
        let (p, q) = (m.predict(u), target.predict(u));
        worst = worst.max((p[0] - q[0]).abs()).max((p[1] - q[1]).abs());
    }
    worst
}

/// 各世界例外的真实值：W2 是 +0.1 的转向，W3 是前进那一行减半。
pub fn true_exception(k: usize) -> Aff {
    let mut e = Aff::default();
    match k {
        1 => e.b[0] = CURRENT,
        2 => e.a[1] = [-(1.0 - MUD) * A0[1][0], -(1.0 - MUD) * A0[1][1]],
        _ => {}
    }
    e
}

/// 自检 1 的边界条件：共享部分是正常身体，每个世界的例外在效果上等于这个世界自己的影响（误差 < 0.05）。
pub fn boundary_ok(c: &Car) -> bool {
    effect_dist(&c.g, &Aff::BODY) < 0.05 && (0..3).all(|k| effect_dist(&c.d[k], &true_exception(k)) < 0.05)
}

pub struct SeedResult {
    pub learned: Option<usize>,
    pub boundary: bool,
    pub learned_car: Option<Car>,
    /// 每个测试：(恢复步数, 进入新世界后前 100 步的平均预测误差)
    pub tests: [Option<(Option<usize>, f64)>; 3],
}

pub fn run(kind: Kind, seed: u64, lambda: f64) -> SeedResult {
    let mut car = Car::new(kind, seed, lambda);
    let Some((steps, t)) = car.learn() else {
        return SeedResult { learned: None, boundary: false, learned_car: None, tests: [None, None, None] };
    };
    let boundary = boundary_ok(&car);
    let learned_car = car.clone();
    car.to_next_w1(t);
    let tests = std::array::from_fn(|i| {
        let mut c = car.clone();
        let target = c.perturb(i);
        c.here = target;
        let mut probe = c.clone();
        probe.err_sum = 0.0;
        for _ in 0..100 {
            probe.step();
        }
        Some((c.settle(), probe.err_sum / 100.0))
    });
    SeedResult { learned: Some(steps), boundary, learned_car: Some(learned_car), tests }
}

pub fn perm_test(a: &[usize], b: &[usize]) -> f64 {
    let mean = |v: &[usize]| v.iter().sum::<usize>() as f64 / v.len() as f64;
    let observed = mean(b) - mean(a);
    let mut all: Vec<usize> = a.iter().chain(b).copied().collect();
    let mut rng = Rng::new(12345, 9);
    let n = 10_000;
    let mut hits = 0;
    for _ in 0..n {
        for i in (1..all.len()).rev() {
            all.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        let (x, y) = all.split_at(a.len());
        hits += (mean(y) - mean(x) >= observed) as usize;
    }
    (hits + 1) as f64 / (n + 1) as f64
}

pub fn fmt_aff(m: &Aff) -> String {
    format!("A=[[{:+.2} {:+.2}] [{:+.2} {:+.2}]] b=[{:+.3} {:+.3}]", m.a[0][0], m.a[0][1], m.a[1][0], m.a[1][1], m.b[0], m.b[1])
}
