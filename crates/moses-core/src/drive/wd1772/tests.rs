use super::*;

const REV: i64 = 400_000;
const MOTOR_ON: u8 = 0xFA;

/// The Write Track stream the 1581 DOS formats a track with: `cyl`, ID side `side`,
/// sector `r` filled with `fill(r)`.
fn format_stream(cyl: u8, side: u8, fill: impl Fn(u8) -> u8) -> Vec<u8> {
    let mut s = vec![0x4E; 32];
    for r in 1..=10u8 {
        s.extend([0; 12]);
        s.extend([0xF5; 3]);
        s.extend([0xFE, cyl, side, r, 2, 0xF7]);
        s.extend([0x4E; 22]);
        s.extend([0; 12]);
        s.extend([0xF5; 3]);
        s.push(0xFB);
        s.extend(std::iter::repeat_n(fill(r), 512));
        s.push(0xF7);
        s.extend([0x4E; 35]);
    }
    s
}

/// The track Write Track records from `stream`, `n` bytes.
fn stream_track(stream: &[u8], n: usize) -> MfmBytes {
    let (mut data, mut flags) = (Vec::new(), Vec::new());
    let mut c = 0xFFFF;
    for &v in stream {
        if v == 0xF7 {
            data.extend([(c >> 8) as u8, c as u8]);
            flags.extend([0, 0]);
            continue;
        }
        let (b, m) = match v {
            0xF5 => (0xA1, MARK),
            0xF6 => (0xC2, MARK),
            _ => (v, 0),
        };
        c = if v == 0xF5 { SYNC3 } else { crc(c, b as i64) };
        data.push(b);
        flags.push(m);
    }
    data.resize(n, 0x4E);
    flags.resize(n, 0);
    (data, flags)
}

fn disk(cylinders: u8) -> MfmDisk {
    let mut tracks = Vec::new();
    for cyl in 0..cylinders {
        for side in 0..2u8 {
            let st = format_stream(cyl, side, |r| r ^ cyl ^ side << 4);
            tracks.push(((cyl, 1 - side), stream_track(&st, 6250)));
        }
    }
    MfmDisk {
        tracks,
        ..MfmDisk::default()
    }
}

fn nyb() -> WdConfig {
    WdConfig {
        busy_min: 0,
        ra_tail: 0,
        ..WdConfig::default()
    }
}

fn wd(cylinder: i64, cfg: WdConfig) -> Wd {
    let mut w = Wd::new(cfg, Some(disk(12)), true).expect("a WD");
    w.w.cyl = cylinder;
    w.control(0, MOTOR_ON);
    w
}

/// Service a command written at `c0`: reads (or writes from `data`) at each DRQ polled
/// every `poll` cycles until BUSY clears; the bytes, the end cycle and the status.
fn command(w: &mut Wd, cmd: u8, c0: i64, data: Option<&[u8]>, poll: i64) -> (Vec<u8>, i64, u8) {
    w.write(0, cmd, c0, -1);
    let (mut out, mut c, mut k) = (Vec::new(), c0 + STATUS_VALID - poll, 0);
    loop {
        c += poll;
        assert!(c < c0 + 12 * REV, "still busy");
        let st = w.read(0, c, -1);
        if st as i64 & DRQ != 0 {
            match data {
                None => out.push(w.read(3, c, -1)),
                Some(d) => {
                    w.write(3, d.get(k).copied().unwrap_or(0x4E), c, -1);
                    k += 1;
                }
            }
        }
        if st as i64 & BUSY == 0 {
            return (out, c, st);
        }
    }
}

#[test]
fn mfm_words_and_crc() {
    assert_eq!(mfm_word(0xA1, 0, true), 0x4489);
    assert_eq!(mfm_word(0xC2, 0, true), 0x5224);
    assert_eq!(mfm_word(0xA1, 0, false), 0x44A9);
    assert_eq!(data_bits(0x4489), 0xA1);
    assert_eq!(SYNC3, 0xCDB4);
    let id = [0xFEi64, 0, 0, 1, 2];
    let c = id.iter().fold(SYNC3, |c, &v| crc(c, v));
    assert_eq!(crc(crc(c, c >> 8), c & 0xFF), 0);
}

#[test]
fn restore_seek_and_step_count_pulses_and_stops() {
    let mut w = wd(5, nyb());
    let (_, end, st) = command(&mut w, 0x09, 0, None, 16);
    assert_eq!((w.w.cyl, w.w.trk, w.w.pulses), (0, 0, 5));
    assert!(st as i64 & T0 != 0 && end > 5 * 6000);
    w.write(3, 7, end, -1);
    let (_, end, _) = command(&mut w, 0x19, end + 100, None, 16);
    assert_eq!((w.w.cyl, w.w.trk), (7, 7));
    let (_, end, _) = command(&mut w, 0x09, end + 100, None, 16);
    for k in 0..2 {
        let (_, e, _) = command(&mut w, 0x69, end + 100 + k * 50_000, None, 16);
        assert!(e > 0);
    }
    assert_eq!((w.w.cyl, w.w.bumps), (-1, 1));
    w.w.cyl = 83;
    command(&mut w, 0x49, end + 200_000, None, 16);
    assert_eq!((w.w.cyl, w.w.inner), (83, 1));
}

#[test]
fn read_address_and_sector_and_the_lost_byte() {
    let mut w = wd(3, nyb());
    w.w.trk = 3;
    let (id, end, st) = command(&mut w, 0xC8, 0, None, 16);
    assert_eq!(&id[..4], &[3, 0, id[2], 2]);
    assert_eq!((st as i64 & (CRCE | RNF), w.w.sec), (0, 3));
    w.write(2, 4, end + 100, -1);
    let (data, end, st) = command(&mut w, 0x88, end + 200, None, 16);
    assert_eq!(st as i64 & (CRCE | RNF | LD), 0);
    assert_eq!(data, vec![4 ^ 3; 512]);
    w.write(2, 4, end + 100, -1);
    let (_, _, st) = command(&mut w, 0x88, end + 200, None, 100);
    assert!(st as i64 & LD != 0);
    w.write(2, 11, end + REV, -1);
    let (_, done, st) = command(&mut w, 0x88, end + REV + 100, None, 16);
    assert!(st as i64 & RNF != 0 && done > end + 5 * REV);
}

#[test]
fn write_sector_and_track_then_read_back() {
    let mut w = wd(2, nyb());
    w.w.trk = 2;
    w.write(2, 5, 0, -1);
    let payload: Vec<u8> = (0..512).map(|i| (i * 7) as u8).collect();
    let (_, end, st) = command(&mut w, 0xA8, 100, Some(&payload), 16);
    assert_eq!(st as i64 & (LD | WPROT | RNF), 0);
    w.write(2, 5, end + 100, -1);
    let (data, end, _) = command(&mut w, 0x88, end + 200, None, 16);
    assert_eq!(data, payload);
    let stream = format_stream(2, 0, |_| 0x33);
    let (_, end, st) = command(&mut w, 0xF8, end + 100, Some(&stream), 16);
    assert_eq!(st as i64 & LD, 0);
    let t = &w.tracks[&(2 * 2 + 1)];
    let want = stream_track(&stream, 6250);
    assert_eq!(&t.data[..1000], &want.0[..1000]);
    w.write(2, 1, end + 100, -1);
    let (data, end, _) = command(&mut w, 0x88, end + 200, None, 16);
    assert_eq!(data, vec![0x33; 512]);
    let (track, _, _) = command(&mut w, 0xE8, end + 100, None, 16);
    assert!(track.len() > 6000 && track.len() < 6400);
    w.w.wp = 1;
    let (_, _, st) = command(&mut w, 0xA8, end + REV, None, 16);
    assert!(st as i64 & WPROT != 0);
}

#[test]
fn status_delays_force_interrupt_motor_and_disk_change() {
    let mut w = wd(0, nyb());
    w.write(0, 0x09, 1000, -1);
    assert_eq!(w.read(0, 1010, -1) as i64 & BUSY, 0);
    assert_eq!(w.w.early, 1);
    let mut d = wd(0, WdConfig::default());
    d.write(0, 0x09, 1000, -1);
    assert_eq!(d.read(0, 1000 + BUSY_VALID + 2, -1) as i64 & BUSY, BUSY);
    w.write(2, 1, 2000, -1);
    w.write(0, 0x88, 3000, -1);
    w.write(0, 0xD0, 3100, -1);
    assert_eq!(w.read(0, 3200, -1) as i64 & BUSY, 0);
    assert_eq!(w.read(0, 3200 + 20 * REV, -1) as i64 & MO, 0);
    assert_eq!(w.inputs(10, 0xFF) & (PA_RDY | PA_CHNG), 0);
    w.write(3, 1, 20 * REV, -1);
    command(&mut w, 0x19, 20 * REV + 10, None, 16);
    assert_eq!(w.inputs(30 * REV, 0xFF) & PA_CHNG, PA_CHNG);
    w.insert(None, 30 * REV, true).expect("eject");
    assert!(w.disk().is_none());
    assert_eq!(w.inputs(30 * REV, 0xFF) & (PA_RDY | PA_CHNG), PA_RDY);
    w.control(31 * REV, 0xFF);
    assert_eq!(w.w.motor, 0);
}

#[test]
fn weak_tracks_read_random_and_state_round_trips() {
    let mut w = wd(30, nyb());
    w.w.trk = 30;
    let (_, _, st) = command(&mut w, 0xC8, 0, None, 16);
    assert!(st as i64 & RNF != 0);
    let (track, _, _) = command(&mut w, 0xE8, 7 * REV, None, 16);
    assert!(track.iter().any(|&b| b != track[0]));
    let mut out = Vec::new();
    w.save(&mut out);
    w.save_tracks(&mut out);
    assert_eq!(
        out.len(),
        Wd::SAVE_LEN + 4 + w.tracks.len() * (16 + 2 * 6250)
    );
    let mut v = Wd::new(nyb(), None, false).expect("a WD");
    let mut r = &out[..];
    v.load(&mut r);
    v.tracks = Wd::load_tracks(&mut r).expect("tracks");
    assert!(r.is_empty());
    assert_eq!(v, w);
    assert_eq!(v.disk().expect("a disk").tracks.len(), 24);
    assert!(Wd::new(
        nyb(),
        Some(MfmDisk {
            rpm: 0.0,
            ..MfmDisk::default()
        }),
        true
    )
    .is_err());
}
