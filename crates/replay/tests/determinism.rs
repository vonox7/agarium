//! A replay must re-simulate to the exact same state, tick for tick.

use replay::{Analyzer, Match, Recorder, ReplayData, ReplaySim};
use sim::Config;

#[test]
fn replay_resimulates_exactly() {
    let roster = bots::parse_roster("hunter:20,farmer:20,coward:10,neural:10,random:10").unwrap();
    let mut m = Match::with_bots(Config::default(), 42, &roster, Some("human"), 3);
    for t in 0..1500u32 {
        // Scripted "human" input including splits and ejects.
        let c = m.world.players[0].center;
        let mut a = sim::Action::toward(c + sim::V2::new(300.0, (t % 200) as f32 - 100.0)).with_split(t % 97 == 0).with_eject(t % 53 == 0);
        // The human respawns by hand: every 10 s ask (only does something when dead).
        a.respawn = t % 250 == 0;
        m.set_action(0, a);
        m.step();
    }
    let bytes = m.replay_bytes();
    let data = ReplayData::decode(&bytes).unwrap();
    assert_eq!(data.players.len(), 71);
    assert_eq!(data.players[1].genome, roster[0].genome);
    let mut sim = ReplaySim::new(&data);
    let mut an = Analyzer::new(&data.players, data.cfg.tick_rate);
    while !sim.done(&data) {
        sim.step(&data).unwrap();
        an.observe(&sim.world);
    }
    assert_eq!(sim.world.tick, m.world.tick);
    assert_eq!(sim.world.checksum(), m.world.checksum());
    an.finalize(&sim.world);
    assert!(an.json_report().starts_with('{'));
}

#[test]
fn roster_specs_parse() {
    let r = bots::parse_roster("hunter{prey=6;threat=2}:3, random:2").unwrap();
    assert_eq!(r.len(), 5);
    assert_eq!(r[0].label, "hunter{prey=6;threat=2}");
    assert_eq!(r[0].genome[1], 6.0);
    // A tuned built-in (presets/ folder) runs under its name, and its
    // hand-made original as "<name>-base"; both are in the default mix.
    if bots::is_tuned("radar") {
        let mix = bots::parse_roster("200").unwrap();
        let n = |l: &str| mix.iter().filter(|s| s.label == l).count();
        assert!(n("radar") > 0 && n("radar-base") > 0, "{} {}", n("radar"), n("radar-base"));
        assert_ne!(bots::preset("radar").unwrap().genome, bots::preset("radar-base").unwrap().genome);
        assert_eq!(bots::preset("radar-base").unwrap().genome, bots::radar::default_genome());
    }
    // A bare number in a list adds that many bots in the default mix.
    assert_eq!(bots::parse_roster("hunter:20, 120").unwrap().len(), 140);
    let text = r[0].to_text();
    let back = bots::Spec::from_text(&text).unwrap();
    assert_eq!(back.genome, r[0].genome);
    assert!(bots::parse_roster("nope:3").is_err());
}

#[test]
fn old_net_genomes_upgrade_without_changing_behaviour() {
    // Genomes of the first radar design (332 weights) start over from the default.
    let old_radar = vec![0.1f32; 332];
    assert_eq!(bots::upgrade_genome("radar", old_radar), bots::radar::default_genome());
    for kind in ["neural"] {
        let new = bots::preset(kind).unwrap().genome;
        let (ni, nh) = (bots::neural::NI, bots::neural::NH);
        // Drop the last input column to fake a genome saved before it existed.
        let mut old = Vec::new();
        for h in 0..nh {
            old.extend_from_slice(&new[h * ni..h * ni + ni - 1]);
        }
        old.extend_from_slice(&new[nh * ni..]);
        let up = bots::upgrade_genome(kind, old);
        assert_eq!(up.len(), new.len());
        for h in 0..nh {
            assert_eq!(up[h * ni + ni - 1], 0.0);
        }
    }
}

#[test]
fn bot_match_continues_live_and_still_replays() {
    let roster = bots::parse_roster("hunter:15,farmer:15,radar:10,random:10").unwrap();
    let mut m = Match::with_bots(Config::default(), 9, &roster, None, 3);
    for _ in 0..600 {
        m.step();
    }
    let data = ReplayData::decode(&m.replay_bytes()).unwrap();
    let mut sim = ReplaySim::new(&data);
    while !sim.done(&data) {
        sim.step(&data).unwrap();
    }
    // Continue live from the replay's end with a lives limit that starts now.
    let mut world = sim.world;
    world.start_lives(2);
    let agents = data
        .players
        .iter()
        .map(|p| bots::make_agent(&bots::Spec { kind: p.kind.clone(), label: p.strategy.clone(), genome: p.genome.clone() }, 5))
        .collect();
    let rec = Recorder::resume(&data, world.cfg.clone());
    let mut live = Match::resume(world, data.players.clone(), agents, data.think_interval, rec);
    for _ in 0..1500 {
        live.step();
    }
    // The combined file replays the old part and the live part exactly.
    let data2 = ReplayData::decode(&live.replay_bytes()).unwrap();
    assert_eq!(data2.entries.iter().filter(|e| e.tick < 600).count(), data.entries.len());
    assert_eq!((data2.cfg.max_lives, data2.cfg.lives_from_tick), (2, 600));
    let mut sim2 = ReplaySim::new(&data2);
    while !sim2.done(&data2) {
        sim2.step(&data2).unwrap();
    }
    assert_eq!(sim2.world.checksum(), live.world.checksum());
    let out = (0..live.world.players.len()).filter(|&i| live.world.out_of_lives(i)).count();
    assert!(out > 0, "with 2 lives someone should be out after a minute");
    assert!(live.world.players.iter().enumerate().all(|(i, p)| !live.world.out_of_lives(i) || !p.alive));
}

#[test]
fn old_net_genomes_without_eject_output_upgrade_silently() {
    for kind in ["neural"] {
        let new = bots::preset(kind).unwrap().genome;
        let (ni, nh, no) = (bots::neural::NI, bots::neural::NH, bots::neural::NO);
        // Drop the last output (its weight row and its bias) = a genome from before "eject".
        let w2 = nh * ni + nh;
        let mut old = new[..w2 + (no - 1) * nh].to_vec();
        old.extend_from_slice(&new[w2 + no * nh..w2 + no * nh + no - 1]);
        let up = bots::upgrade_genome(kind, old.clone());
        assert_eq!(up.len(), new.len());
        assert!(up[w2 + (no - 1) * nh..w2 + no * nh].iter().all(|&v| v == 0.0), "{kind}: new output row is zero");
        assert_eq!(up[up.len() - 1], 0.0, "{kind}: new output bias is zero");
        assert_eq!(&up[..w2 + (no - 1) * nh], &old[..w2 + (no - 1) * nh]);
        // And one that is missing both the last input and the eject output.
        let mut older = Vec::new();
        for h in 0..nh {
            older.extend_from_slice(&old[h * ni..h * ni + ni - 1]);
        }
        older.extend_from_slice(&old[nh * ni..]);
        let up2 = bots::upgrade_genome(kind, older);
        assert_eq!(up2.len(), new.len());
        for h in 0..nh {
            assert_eq!(up2[h * ni + ni - 1], 0.0);
        }
    }
}

#[test]
fn training_runs_generations_deterministically() {
    use replay::train::{Job, Settings, Trainer, scores_from_text, scores_to_text};
    let settings = "from = hunter\npairs = 3\ngames = 2\ncopies = 2\nminutes = 0.4\nopponents = farmer:10,random:5\nseed = 3\ngens = 2";
    let run = || {
        let mut t = Trainer::new(Settings::parse(settings).unwrap()).unwrap();
        while !t.done() {
            let g = t.generation;
            for k in 0..2 {
                // Through text, the way a worker gets and returns it.
                let job = Job::parse(&t.job(g, k).unwrap().to_text()).unwrap();
                let scores = scores_from_text(&scores_to_text(&job.run().unwrap())).unwrap();
                t.submit(k, scores).unwrap();
            }
        }
        t.json()
    };
    let a = run();
    assert_eq!(a, run(), "same settings, same training");
    assert!(a.contains("\"gen\":2"));
    // An older generation's game can be replayed and still verifies.
    let mut t = Trainer::new(Settings::parse(settings).unwrap()).unwrap();
    for k in 0..2 {
        let s = t.job(0, k).unwrap().run().unwrap();
        assert_eq!(s.len(), 8, "center + 3 pairs + start");
        t.submit(k, s).unwrap();
    }
    let bytes = t.job(0, 1).unwrap().record().unwrap();
    let data = replay::ReplayData::decode(&bytes).unwrap();
    assert!(data.players.iter().any(|p| p.strategy == "start"));
}

#[test]
fn training_resumes_exactly_after_save() {
    use replay::train::{Settings, Trainer};
    let settings = "from = coward\npairs = 2\ngames = 2\ncopies = 1\nminutes = 0.3\nopponents = farmer:6,random:3\nseed = 9\ngens = 3";
    let step = |t: &mut Trainer| {
        let g = t.generation;
        for k in 0..2 {
            let s = t.job(g, k).unwrap().run().unwrap();
            t.submit(k, s).unwrap();
        }
    };
    let mut a = Trainer::new(Settings::parse(settings).unwrap()).unwrap();
    for _ in 0..3 {
        step(&mut a);
    }
    let mut b = Trainer::new(Settings::parse(settings).unwrap()).unwrap();
    step(&mut b);
    let saved = b.save();
    let mut c = Trainer::load(&saved).unwrap();
    assert_eq!(c.save(), saved, "save -> load -> save round-trips");
    step(&mut c);
    step(&mut c);
    assert_eq!(a.json(), c.json(), "a resumed run continues exactly like an uninterrupted one");
    // Going back to an earlier generation's bot.
    let before = c.champion_spec().genome;
    c.revert_to(0).unwrap();
    let back = c.champion_spec().genome;
    assert_ne!(back, before);
    for (b, s) in back.iter().zip(&c.s.base.genome) {
        assert!((b - s).abs() < 1e-4, "generation 0's bot is the starting bot");
    }
    assert!(c.revert_to(99).is_err());
}

#[test]
fn compare_scores_each_strategy_and_custom_names_work() {
    use replay::train::Compare;
    let mut mine = bots::preset("hunter").unwrap();
    mine.label = "my-hunter".into();
    mine.genome[1] = 5.0;
    assert!(bots::valid_name("my-hunter") && !bots::valid_name("hunter") && !bots::valid_name("Bad Name"));
    bots::set_custom(vec![mine]);
    let c = Compare { seed: 4, ticks: 500, roster: "farmer:8, my-hunter:8, random:4".into(), once: vec![] };
    let r = Compare::parse(&c.to_text()).unwrap().run().unwrap();
    let names: Vec<&str> = r.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(names, ["farmer", "my-hunter", "random"]);
    assert_eq!(r[1].1, 8);
    // Relative scores average to 1 over all players.
    let mean_alive: f64 = r.iter().map(|e| e.2.rel[0] * e.1 as f64).sum::<f64>() / 20.0;
    assert!((mean_alive - 1.0).abs() < 1e-9);
    bots::set_custom(Vec::new());
}

/// Bots under test in training games have one life: once eaten they stay
/// out, their "alive" part drops below 1, and their replays re-simulate
/// exactly (the flag is stored in the replay).
#[test]
fn training_bots_have_one_life() {
    use replay::train::{Job, Settings, Trainer};
    let settings = "from = coward\npairs = 2\nminutes = 2\nseed = 5";
    let s = Settings::parse(settings).unwrap();
    // Bots under test are about a quarter of the game, the rest the default mix.
    let under_test = s.copies * (s.pop + 1);
    let opponents: usize = s.opponents.parse().unwrap();
    assert!(under_test * 4 <= under_test + opponents + 8, "{under_test} of {}", under_test + opponents);
    let t = Trainer::new(s).unwrap();
    let job: Job = t.job(0, 0).unwrap();
    let scores = job.run().unwrap();
    assert!(scores.iter().any(|x| x.raw[0] < 0.999), "someone under test died: {scores:?}");
    let bytes = job.record().unwrap();
    let data = ReplayData::decode(&bytes).unwrap();
    let first = data.players.iter().position(|p| p.once).unwrap();
    assert_eq!(first, opponents);
    assert!(data.players[first..].iter().all(|p| p.once));
    let mut sim = ReplaySim::new(&data);
    let mut died = vec![false; data.players.len()];
    while !sim.done(&data) {
        sim.step(&data).unwrap();
        for (i, p) in sim.world.players.iter().enumerate() {
            if data.players[i].once {
                assert!(!(died[i] && p.alive), "{} came back", data.players[i].name);
                died[i] |= !p.alive;
            }
        }
    }
    assert!(died.iter().any(|d| *d));
}

/// Nets train only their active hidden units; units are added and pruned
/// between generations, and all of it survives save/load and replays.
#[test]
fn training_only_changes_active_hidden_units() {
    use replay::train::{Probe, Settings, Trainer};
    let settings = "from = radar-base\npairs = 2\ngames = 1\ncopies = 1\nminutes = 0.3\nopponents = farmer:6,random:3\nseed = 4";
    let step = |t: &mut Trainer| {
        let g = t.generation;
        let s = t.job(g, 0).unwrap().run().unwrap();
        t.submit(0, s).unwrap();
    };
    let mut t = Trainer::new(Settings::parse(settings).unwrap()).unwrap();
    assert_eq!(t.active, [true, false, false, false, false, false]);
    let units = bots::units::of_genes("radar");
    let start = t.champion_spec().genome;
    step(&mut t);
    step(&mut t);
    let now = t.champion_spec().genome;
    for (i, u) in units.iter().enumerate() {
        if matches!(u, Some(j) if *j > 0) {
            assert_eq!(now[i], start[i], "gene {i} of an inactive unit changed");
        }
    }
    assert_ne!(now, start);
    let job0 = t.job(0, 0).unwrap().to_text();
    // Grow: unit 2 (index 1) gets incoming weights, nothing else changes.
    assert_eq!(t.add_unit().unwrap(), 1);
    let grown = t.champion_spec().genome;
    assert!(units.iter().enumerate().all(|(i, u)| *u == Some(1) || (grown[i] - now[i]).abs() < 1e-5));
    assert_eq!(grown[bots::radar::W2 + 1], 0.0, "feeds nothing yet");
    assert_eq!(t.job(0, 0).unwrap().to_text(), job0, "older generations replay as they were");
    step(&mut t);
    // Effects measured in play, then a prune.
    let probe = Probe::parse(&t.probe().unwrap().to_text()).unwrap();
    t.set_effects(&probe.run().unwrap()).unwrap();
    assert!(t.json().contains("\"effects\":{\"gen\":3"));
    let saved = t.save();
    let mut c = Trainer::load(&saved).unwrap();
    assert_eq!(c.active, t.active);
    c.prune_unit(1).unwrap();
    assert!(c.champion_spec().genome.iter().zip(&units).all(|(&v, u)| *u != Some(1) || v == 0.0));
    assert!(c.prune_unit(1).is_err());
    step(&mut c);
    let saved = c.save();
    assert_eq!(Trainer::load(&saved).unwrap().save(), saved);
}

/// Every generation records whether its two game halves agree on the
/// direction; with `auto_sigma` the trial size follows that, and old
/// generations still replay with the size they used.
#[test]
fn training_measures_agreement_and_adapts_trial_size() {
    use replay::train::{Settings, Trainer};
    let settings = "from = hunter\npairs = 2\ngames = 2\ncopies = 1\nminutes = 0.2\nopponents = farmer:6,random:3\nseed = 2\nauto_sigma = 1\nsigma = 0.01";
    let mut t = Trainer::new(Settings::parse(settings).unwrap()).unwrap();
    let job0 = t.job(0, 0).unwrap().to_text();
    for g in 0..10 {
        for k in 0..2 {
            let s = t.job(g, k).unwrap().run().unwrap();
            t.submit(k, s).unwrap();
        }
    }
    assert!(t.history.iter().all(|h| h.agree.is_finite() && (-1.0..=1.0).contains(&h.agree)));
    let sig: Vec<f32> = t.history.iter().map(|h| h.sigma).collect();
    assert!(sig[..5].iter().all(|&s| s == 0.01), "{sig:?}");
    assert!(sig.iter().all(|&s| (0.005..=0.08).contains(&s)));
    assert_eq!(t.job(0, 0).unwrap().to_text(), job0, "generation 0 replays with its own trial size");
    let saved = t.save();
    let c = Trainer::load(&saved).unwrap();
    assert_eq!(c.save(), saved);
    assert_eq!(c.json(), t.json());
}
