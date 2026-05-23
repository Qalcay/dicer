// dicer
//
// compile as
// > "rustc -C opt-level=3 -C target-cpu=native -o dicer -dicer.rs"
//
//
// windows  : no unix deps, all timing is std::time
// wsl      : identical to native linux, auto-detect
// macos    : std::time::Instant wraps mach_absolute_time
//
// input mode
// (r) n-mode   : n dice, n faces, n rolls
// (d) xyz-mode : x dice, y faces, z rolls, or x=1, y=2, z=3...
// (t) timed    : max rolls in 't' seconds
// (b) bench    : single-core MIPS + fractional core table + asm breakdown
// (s) scale    : 'n' definitions for physics/lifetimes
// (q) quit
//
// output
// total_rolls <= 64        -> printed list (one line spaced)
// 64 < total_rolls <= 10m  -> file as format!
// total_rolls > 10m        -> abort (size check)

use std::io::{self, BufRead, BufWriter, Write};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::path::Path;
use std::thread;
use std::fs;

// .. const
const SET_SIZE_VALUE: u64 = 1024;
const SIZE_LIMIT: u64 = SET_SIZE_VALUE^2;
const T_OUT: u64 = 64;
//const T_FILE: u64 = SIZE_LIMIT*10;
const T_FILE: u64 = 1_001_024;
const FILEX: u64 = 1_000_000;
const N_BENCH: u64 = SET_SIZE_VALUE;
const DIR_PATH: &str = "out_puts";

fn time_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_nanos() as u64
}

// .. xoshiro256++ rng
#[derive(Clone)]
struct Prng { s: [u64; 4] }

// xoshiro256pp
impl Prng {
    fn seed_default(mut x: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            *slot = z ^ (z >> 31);
        }
        Self {s}
    }

    #[inline(always)]
    fn seed_next(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] ^= self.s[3].rotate_left(45);
        result
    }

    // lemiere debiased roll -> [1, faces] branch prob = 1/faces (rare?)
    #[inline(always)]
    fn seed_roll(&mut self, faces: u64) -> u64 {
        let mut x = self.seed_next();
        let mut m = (x as u128) * (faces as u128);
        let mut l = m as u64;
        if l < faces {
            let t = faces.wrapping_neg() % faces;
            while l < t {
                x = self.seed_next();
                m = (x as u128) * (faces as u128);
                l = m as u64;
            }
        }
        (m >> 64) as u64 + 1
    }

    fn seed_discard(&mut self, faces: u64, count: u64) -> u64 {
        let mut acc = 0u64;
        for _ in 0..count { acc ^= self.seed_roll(faces); }
        acc
    }
    fn seed_collect(&mut self, faces: u64, count: u64) -> Vec<u64> {
        let mut rep = Vec::with_capacity(count as usize);
        for _ in 0..count { rep.push(self.seed_roll(faces)); }
        rep
    }
}

// cpu helping
fn grade_cpu() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

// (used, total) pairs from 1/N up to N/N
fn set_fractions(total: usize) -> Vec<(usize, usize)> {
    (1..=total).map(|k| (k, total)).collect()
}

// parallelization help
fn funky_discard(faces: u64, total: u64, grade_threads: usize) -> Duration {
    let each = (total / grade_threads as u64).max(1);
    let seed = time_now();
    let t0 = Instant::now();
    let hs: Vec<_> = (0..grade_threads).map(|tid| {
        let s = seed ^ (tid as u64).wrapping_mul(0xFADEDCAB_DEAFBABE);
        let c = if tid == grade_threads - 1 { total - each*(grade_threads as u64 - 1) } else { each };
        thread::spawn(move || Prng::seed_default(s).seed_collect(faces, c))
    }).collect();
    for h in hs { let _ = h.join().unwrap(); }
    t0.elapsed()
}

fn funky_collect(faces: u64, total: u64, grade_threads: usize) -> Vec<u64> {
    let each = (total / grade_threads as u64).max(1);
    let seed = time_now();
    let hs: Vec<_> = (0..grade_threads).map(|tid| {
        let s = seed ^ (tid as u64).wrapping_mul(0xFADEDCAB_DEAFBABE);
        let c = if tid == grade_threads - 1 { total - each*(grade_threads as u64 - 1) } else { each };
        thread::spawn(move || Prng::seed_default(s).seed_collect(faces, c))
    }).collect();
    hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
}

// output routing
fn roll_out(faces: u64, total: u64, rolls: &[u64]) -> io::Result<()> {
    if total <= T_OUT {
        let sout = io::stdout();
        let mut w = BufWriter::with_capacity(1 << 16, sout.lock());
        for (i, &r) in rolls.iter().enumerate() {
            if i > 0 { w.write_all(b" ")?; }
            write!(w, "{r}")?;
        }
        writeln!(w)?;
        w.flush()?;
    } else {
        fs::create_dir_all(DIR_PATH)?;
        let fname = format!("{DIR_PATH}/t{faces}-d{total}-r{}.val", time_now());
        let f = fs::File::create(&fname)?;
        let mut w = BufWriter::with_capacity(1 << 23, f);
        for (i, &r) in rolls.iter().enumerate() {
            if i > 0 { w.write_all(b" ")?; }
            write!(w, "{r}")?;
        }
        writeln!(w)?;
        w.flush()?;
        let kb = fs::metadata(&fname)?.len() / SET_SIZE_VALUE;
        println!(" {fname} ({total} rolls are ~{kb}KB)");
    }
    Ok(())
}

// do a roll for x, y, z
fn roll_action(x: u64, y: u64, z: u64, grade_threads: usize) {
    let total = match x.checked_mul(z) {
        Some(t) => t,
        None    => { println!(" .. overflow of u64 size"); return; }
    };
    if total > T_FILE {
        let mb = total.saturating_mul(y.to_string().len() as u64) / FILEX;
        println!(" .. {x}*{z} = {total} bruh > {} - ~{mb}MB and was voided", T_FILE);
        return;
    }
    let t0 = Instant::now();
    let rolls = if grade_threads <= 1 {
        Prng::seed_default(time_now()).seed_collect(y, total)
    } else { funky_collect(y, total, grade_threads) };
    let dt = t0.elapsed();
    roll_out(y, total, &rolls).unwrap();
    println!(" {x} dice * {y} faces * {z} rolls = {total} as run @ {:.3}ms",
        dt.as_secs_f64()*1000.0);
}






fn benching_once() -> f64 {
    let mut make_rng = Prng::seed_default(time_now());
    let t0 = Instant::now();
    let _ = make_rng.seed_discard(N_BENCH, N_BENCH);
    t0.elapsed().as_secs_f64() * 1e6 // as microseconds
}

fn use_r(lines: &mut Lines) {
    match prompt_u64(lines, "n> ") {
        Some(n) if n >= 1 => roll_action(n, n, n, 1),
        _ => eprint!(" null 'n'"),
    }
}

fn use_xyz(lines: &mut Lines) {
    println!("x, y, z, x*z total values");
    let x = match prompt_u64(lines, "dice(s)") { Some(v) if v>=1 => v, _ => { eprintln!("null 'x'"); return; } };
    let y = match prompt_u64(lines, "face(s)") { Some(v) if v>=1 => v, _ => { eprintln!("null 'y'"); return; } };
    let z = match prompt_u64(lines, "roll(s)") { Some(v) if v>=1 => v, _ => { eprintln!("null 'z'"); return; } };
    roll_action(x, y, z, 1);
}

fn use_timed(lines: &mut Lines, tbase_us: f64) {
    let use_cpus = grade_cpu();
    println!("/t base time = {tbase_us:.1}us / {N_BENCH} rolls -> {:.2}ns/roll",
        tbase_us*1000.0/N_BENCH as f64);
    let faces = match prompt_u64(lines, "\t y=") { Some(v) if v>=1 => v, _ => { eprintln!(" "); return; } };

    let interval: &[(&str, f64)] = &[
        ("0.5s", 0.5),
        //("1s", 1.0),
        //("3s", 3.0),
        //("5s", 5.0),
        ("t_base*1024", tbase_us * N_BENCH as f64 / 1e6),
    ];
    println!("\n{faces}-total faces  |  {use_cpus} processes");
    println!("{:<14} {:>8} {:>8} {:>16} {:>14} {:>12}", "rep", "threads", "used/total", "rolls", "time_us", "Mrolls/s");
    println!("{}", "-".repeat(80));

    for &(iname, secs) in interval {
        for (used, total) in set_fractions(use_cpus) {
            let scale   = (secs*1e6) / tbase_us;
            let nroll   = ((scale * N_BENCH as f64 * used as f64) as u64).max(1);
            let dt      = funky_discard(faces, nroll, used);
            let us      = dt.as_secs_f64()*1e6;
            let mrs     = nroll as f64 / dt.as_secs_f64() / 1_000_000.0;
            println!("{iname:<14} {used:>8} {used:>4}/{total:<4} {nroll:>16} {us:>14.1} {mrs:>12.3}");
        }
        println!("done");
    }
}

fn use_bench(tbase_us: f64) {
    let use_cpus = grade_cpu();
    let r1s_1c = (1e6 / tbase_us * N_BENCH as f64) as u64;
    let ns_roll = tbase_us * 1000.0 / N_BENCH as f64;
    let mr_1c = r1s_1c as f64 / 1_000_000.0;
    let opr: f64 = 8.0;
}

fn use_scale() {

}

fn platform_str() -> String {
    if cfg!(target_os = "windows") {
        return "NT native".to_string();
    }
    if cfg!(target_os = "macos") {
        return "macOS".to_string();
    }
    let wsl = fs::read_to_string("/proc/version")
        .unwrap_or_default()
        .to_lowercase()
        .contains("microsoft");
    if wsl { "Linux / WSL".to_string() } else { "Linux (native)".to_string() }
}

type Lines = std::io::Lines<std::io::StdinLock<'static>>;

fn prompt_u64(lines: &mut Lines, prompt: &str) -> Option<u64> {
    print!("{prompt}");
    io::stdout().flush().ok();
    lines.next()?.ok()?.trim().parse().ok()
}

fn next_line(lines: &mut Lines) -> Option<String> {
    lines.next()?.ok()
}

fn parse_xyz(s: &str) -> Option<(u64, u64, u64)> {
    let (mut x, mut y, mut z) = (None, None, None);
    for toc in s.split_whitespace() {
        if let Some(v) = toc.strip_prefix("x=") { x = v.parse().ok(); }
        if let Some(v) = toc.strip_prefix("y=") { y = v.parse().ok(); }
        if let Some(v) = toc.strip_prefix("z=") { z = v.parse().ok(); }
    }
    Some((x?, y?, z?))
}


fn main() {
    let use_cpus = grade_cpu();

    println!(r"...");

    println!("platform: {}", platform_str());
    println!("cpus:     {}", {use_cpus});

    println!("benchmarking of one core");
    io::stdout().flush().unwrap();
    let tbase = benching_once();
    println!("t_base = {tbase:.1}us ({:.2}ns/roll)", tbase * 1000.0 / N_BENCH as f64);

    let stdin: &'static io::Stdin = Box::leak(Box::new(io::stdin()));
    let mut lines: Lines = stdin.lock().lines();

    loop {
        print!(" >> ");
        io::stdout().flush().unwrap();
        let cmd = match next_line(&mut lines) {
            Some(l) => l,
            None => break,
        };
        let cmd = cmd.trim();
        match cmd {
            "q" => break,
            "r" => use_r(&mut lines),
            "d" => use_xyz(&mut lines),
            "t" => use_timed(&mut lines, tbase),
            "b" => use_bench(tbase),
            "s" => use_scale(),
            other => {
                if let Some((x, y, z)) = parse_xyz(other) {
                    roll_action(x, y, z, 1);
                } else {
                    println!("");
                    println!("");
                }
            }
        }
    }
    println!("saiyonaru...");
}
