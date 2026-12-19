//! A replay must re-simulate to the exact same state, tick for tick.

use replay::{Analyzer, Match, ReplayData, ReplaySim};
use sim::Config;

#[test]
fn replay_resimulates_exactly() {
    let roster = bots::parse_roster("hunter:20,farmer:20,coward:10,neural:10,wanderer:5,random:5").unwrap();
    let mut m = Match::with_bots(Config::default(), 42, &roster, Some("human"), 3);
    for t in 0..1500u32 {
        // Scripted "human" input including splits and ejects.
        let c = m.world.players[0].center;
        let a = sim::Action::toward(c + sim::V2::new(300.0, (t % 200) as f32 - 100.0)).with_split(t % 97 == 0).with_eject(t % 53 == 0);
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
    let text = r[0].to_text();
    let back = bots::Spec::from_text(&text).unwrap();
    assert_eq!(back.genome, r[0].genome);
    assert!(bots::parse_roster("nope:3").is_err());
}

#[test]
fn old_net_genomes_upgrade_without_changing_behaviour() {
    for kind in ["neural", "radar"] {
        let new = bots::preset(kind).unwrap().genome;
        let (ni, nh) = if kind == "neural" { (bots::neural::NI, bots::neural::NH) } else { (bots::radar::NI, bots::radar::NH) };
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
