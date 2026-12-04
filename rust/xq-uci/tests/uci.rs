use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

/// Feed commands to the engine binary and collect its output lines.
fn session(cmds: &[&str]) -> Vec<String> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_xq-uci"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        for c in cmds {
            writeln!(stdin, "{c}").unwrap();
            if c.starts_with("go infinite") {
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        }
    }
    drop(child.stdin.take());
    let lines = BufReader::new(child.stdout.take().unwrap())
        .lines()
        .map(|l| l.unwrap())
        .collect();
    child.wait().unwrap();
    lines
}

fn bestmoves(lines: &[String]) -> Vec<String> {
    lines
        .iter()
        .filter_map(|l| l.strip_prefix("bestmove ").map(|s| s.to_string()))
        .collect()
}

#[test]
fn handshake_and_legal_bestmove() {
    let out = session(&[
        "uci",
        "isready",
        "position startpos moves h2e2 h9g7",
        "go nodes 50",
        "quit",
    ]);
    assert!(out.iter().any(|l| l == "uciok"));
    assert!(out.iter().any(|l| l == "readyok"));
    let bm = bestmoves(&out);
    assert_eq!(bm.len(), 1);
    let mut p = xq_core::Position::startpos(xq_core::RulesVersion::V2);
    for m in ["h2e2", "h9g7"] {
        let (f, t) = xq_core::iccs_to_move(m).unwrap();
        p.make_move(f, t);
    }
    let (f, t) = xq_core::iccs_to_move(&bm[0]).unwrap();
    assert!(p.is_legal(f, t), "{}", bm[0]);
    assert!(out
        .iter()
        .any(|l| l.starts_with("info depth") && l.contains(" pv ")));
}

#[test]
fn finds_mate_with_fen_and_movetime() {
    let out = session(&[
        "setoption name Evaluator value uniform",
        "position fen 4k4/R8/9/9/9/9/p8/9/9/3K4R w - - 0 1",
        "go movetime 100",
        "quit",
    ]);
    assert_eq!(bestmoves(&out), vec!["i0i9"]);
}

#[test]
fn infinite_search_stops_on_stop() {
    let out = session(&["position startpos", "go infinite", "stop", "quit"]);
    assert_eq!(bestmoves(&out).len(), 1);
}

#[test]
fn terminal_root_returns_none() {
    // Black is checkmated (the line from finds_mate_with_fen_and_movetime).
    let out = session(&[
        "position fen 4k4/R8/9/9/9/9/p8/9/9/3K4R w - - 0 1 moves i0i9",
        "go nodes 10",
        "quit",
    ]);
    assert_eq!(bestmoves(&out), vec!["(none)"]);
}
