// Experiment: radar vs hand-edited virus-dodging variants.
// cargo run --release -p agarium-replay --example dodge -- games "a,b,c" "a,b,c" ...
use replay::train::Compare;
use std::thread;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let games: u64 = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(24);
    let variants: Vec<[f32; 3]> = args[2..].iter().map(|v| {
        let x: Vec<f32> = v.split(',').map(|t| t.parse().unwrap()).collect();
        [x[0], x[1], x[2]]
    }).collect();
    let mut labels = vec!["radar".to_string(), "radar-dodge".to_string()];
    for (k, _) in variants.iter().enumerate() { labels.push(format!("v{k}")); }
    let roster = format!("{}, 120", labels.iter().map(|l| format!("{l}:20")).collect::<Vec<_>>().join(", "));
    let threads = thread::available_parallelism().map_or(8, |n| n.get());
    let mut all: Vec<Vec<(String, f64, f64)>> = Vec::new();
    let mut next = 0u64;
    while next < games {
        let hs: Vec<_> = (next..(next + threads as u64).min(games)).map(|k| {
            let (variants, roster, labels) = (variants.clone(), roster.clone(), labels.clone());
            thread::spawn(move || {
                let base = bots::preset("radar").unwrap();
                let custom = variants.iter().enumerate().map(|(i, w)| {
                    let mut s = base.clone();
                    bots::radar::dodge_with(&mut s.genome, *w);
                    s.label = format!("v{i}");
                    s
                }).collect();
                bots::set_custom(custom);
                let c = Compare { seed: 5000 + k, ticks: 2 * 60 * 25, roster, once: labels };
                c.run().unwrap().into_iter().map(|(l, _, s, p)| (l, s.total([1.0, 1.0, 1.0]), p)).collect::<Vec<_>>()
            })
        }).collect();
        for h in hs { all.push(h.join().unwrap()); }
        next += threads as u64;
    }
    let n = all.len() as f64;
    let get = |g: &Vec<(String, f64, f64)>, l: &str| g.iter().find(|e| e.0 == l).map(|e| (e.1, e.2)).unwrap();
    println!("{} games", all.len());
    for l in labels.iter().chain(["hunter", "farmer", "coward", "neural", "radar-base", "random"].map(String::from).iter()) {
        let s: Vec<(f64, f64)> = all.iter().map(|g| get(g, l)).collect();
        let m = s.iter().map(|x| x.0).sum::<f64>() / n;
        let sd = (s.iter().map(|x| (x.0 - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let pops = s.iter().map(|x| x.1).sum::<f64>() / n;
        // Paired ratio against radar.
        let r: Vec<f64> = all.iter().map(|g| get(g, l).0 / get(g, "radar").0).collect();
        let rm = r.iter().sum::<f64>() / n;
        let rse = (r.iter().map(|x| (x - rm).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() / n.sqrt();
        println!("{l:12} score {m:.3} ± {:.3}   vs radar {rm:.3} ± {rse:.3}   pops/bot {pops:.2}", sd / n.sqrt());
    }
}
