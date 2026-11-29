//! Enforce mtab playability constraints while following calibrated per-note string choices.
//!
//! Usage: solve_calibrated_tab INPUT.json OUTPUT.gp5 OUTPUT.ir.json TITLE CAPO MARGIN

use std::{env, fs, path::Path};

use mtab_core::NoteEvent;
use mtab_guitar::{
    assign_notes_partial_with_string_costs, Capo, FingeringOptions, GuitarTrack, TabDocument,
    TempoMap, TrackMeta, Tuning,
};
use serde_json::Value;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 7 {
        return Err(
            "usage: solve_calibrated_tab INPUT.json OUTPUT.gp5 OUTPUT.ir.json TITLE CAPO MARGIN"
                .into(),
        );
    }
    let root: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let rows = root
        .as_array()
        .ok_or("expected array of calibrated note rows")?;
    let capo: u8 = args[5].parse()?;
    let margin: f64 = args[6].parse()?;
    if !margin.is_finite() || margin < 0.0 {
        return Err("margin must be finite and nonnegative".into());
    }
    let tuning = Tuning::standard();
    let capo_value = Capo::new(capo)?;
    let mut notes = Vec::new();
    let mut preferred = Vec::new();
    for row in rows {
        let start = row["start"].as_f64().ok_or("missing start")?;
        let end = row["end"].as_f64().ok_or("missing end")?;
        let midi = row["midi"].as_u64().ok_or("missing midi")? as u8;
        let string = row["string"].as_u64().ok_or("missing string")? as usize;
        if string >= 6 || end <= start {
            return Err("invalid note string or duration".into());
        }
        notes.push(NoteEvent {
            start,
            end,
            midi,
            velocity: 100,
            instrument: 24,
        });
        let costs = (0..6)
            .map(|s| {
                let fret = i16::from(midi) - i16::from(tuning.strings[s]) - i16::from(capo);
                if !(0..=20).contains(&fret) {
                    100000.0
                } else if s == string {
                    0.0
                } else {
                    margin
                }
            })
            .collect::<Vec<_>>();
        preferred.push(costs);
    }
    let result = assign_notes_partial_with_string_costs(
        &notes,
        &tuning,
        capo_value,
        FingeringOptions::default(),
        &preferred,
    )?;
    let assigned = result.notes.into_iter().flatten().collect::<Vec<_>>();
    let doc = TabDocument {
        meta: TrackMeta {
            title: Some(args[4].clone()),
            tempo_map: TempoMap::constant(120.0),
            time_signatures: vec![(0, 4, 4)],
            frets: 22,
            source_hash: None,
        },
        tracks: vec![GuitarTrack {
            tuning,
            capo: capo_value,
            notes: assigned,
            instrument: Some("guitar".into()),
        }],
        chord_symbols: Vec::new(),
    };
    fs::write(&args[3], serde_json::to_vec_pretty(&doc)?)?;
    let seconds = mtab_export::gp5::write_gp5(&doc, Path::new(&args[2]))?;
    println!(
        "input notes: {}; assigned: {}; omitted: {}; capo: {}; export metric: {:.3}",
        rows.len(),
        doc.tracks[0].notes.len(),
        result.unassigned_indices.len(),
        capo,
        seconds
    );
    Ok(())
}
