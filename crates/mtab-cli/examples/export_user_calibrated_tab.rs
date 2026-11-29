//! Export a development-calibrated note/position JSON array as TabDocument IR and GP5.
//!
//! Usage: export_user_calibrated_tab INPUT.json OUTPUT.gp5 OUTPUT.ir.json TITLE CAPO

use std::{env, fs, path::Path};

use mtab_guitar::{Capo, GuitarTrack, TabDocument, TabNote, TempoMap, TrackMeta, Tuning};
use serde_json::Value;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 6 {
        return Err(
            "usage: export_user_calibrated_tab INPUT.json OUTPUT.gp5 OUTPUT.ir.json TITLE CAPO"
                .into(),
        );
    }
    let root: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let rows = root.as_array().ok_or("expected an array of note rows")?;
    let capo: u8 = args[5].parse()?;
    let mut notes = Vec::new();
    for item in rows {
        let start = item["start"].as_f64().ok_or("missing start")?;
        let end = item["end"].as_f64().ok_or("missing end")?;
        let midi = item["midi"].as_u64().ok_or("missing midi")? as u8;
        let string = item["string"].as_u64().ok_or("missing string")? as u8;
        let fret = item["fret"].as_u64().ok_or("missing fret")? as u8;
        if string >= 6 || end <= start {
            return Err("invalid string or duration".into());
        }
        // TabDocument fret numbers are relative to the capo.
        let relative_fret = fret.checked_sub(capo).ok_or("fret is below capo")?;
        notes.push(TabNote {
            start,
            end,
            midi,
            string,
            fret: relative_fret,
            velocity: 100,
            bend: None,
            technique: Vec::new(),
            tie_from_prev: false,
        });
    }
    // GP5 uses a 1/32-note grid. Make an export-safe copy of the development
    // events: keep every onset/string/fret where possible, shorten a note that
    // would overlap its next attack on the same string after quantization, and
    // retain only the first attack if two events quantize to the same string tick.
    // This does not change the separate calibrated JSON used for scoring.
    const GRID_SECONDS: f64 = 0.125; // 120 BPM, 1/32 note
    notes.sort_by(|a, b| {
        a.string
            .cmp(&b.string)
            .then(a.start.total_cmp(&b.start))
            .then(a.midi.cmp(&b.midi))
    });
    let mut export_notes = Vec::with_capacity(notes.len());
    let mut i = 0;
    while i < notes.len() {
        let start_tick = (notes[i].start / GRID_SECONDS).round() as i64;
        let mut j = i + 1;
        while j < notes.len()
            && notes[j].string == notes[i].string
            && (notes[j].start / GRID_SECONDS).round() as i64 == start_tick
        {
            j += 1;
        }
        let mut note = notes[i].clone();
        note.start = start_tick as f64 * GRID_SECONDS;
        note.end =
            ((note.end / GRID_SECONDS).round() as i64).max(start_tick + 1) as f64 * GRID_SECONDS;
        if j < notes.len() && notes[j].string == note.string {
            let next_tick = (notes[j].start / GRID_SECONDS).round() as i64;
            note.end = note.end.min(next_tick as f64 * GRID_SECONDS);
        }
        if note.end <= note.start {
            note.end = note.start + GRID_SECONDS;
        }
        export_notes.push(note);
        i = j;
    }
    notes = export_notes;
    notes.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then(a.end.total_cmp(&b.end))
            .then(a.midi.cmp(&b.midi))
            .then(a.string.cmp(&b.string))
    });
    let doc = TabDocument {
        meta: TrackMeta {
            title: Some(args[4].clone()),
            tempo_map: TempoMap::constant(120.0),
            time_signatures: vec![(0, 4, 4)],
            frets: 22,
            source_hash: None,
        },
        tracks: vec![GuitarTrack {
            tuning: Tuning::standard(),
            capo: Capo::new(capo)?,
            notes,
            instrument: Some("guitar".into()),
        }],
        chord_symbols: Vec::new(),
    };
    let ir = serde_json::to_vec_pretty(&doc)?;
    fs::write(&args[3], ir)?;
    let seconds = mtab_export::gp5::write_gp5(&doc, Path::new(&args[2]))?;
    println!(
        "notes: {}; capo: {}; GP5 duration: {:.2}s",
        rows.len(),
        capo,
        seconds
    );
    Ok(())
}
