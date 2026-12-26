import gzip
import json

from scripts.router_failures import report


def test_the_report_counts_failed_turns_and_the_time_out(tmp_path) -> None:
    run = tmp_path / "hang-after-0"
    run.mkdir()
    a, b = "http://localhost:8000", "http://localhost:8100"
    (run / "events.log").write_text("100.0 start\n140.0 fail\n200.0 resumed\n")
    lines = [(130, [a, b]), (141, [a, b]), (162, [b]), (250, [a, b])]
    (run / "health.log").write_text("99.0 \n" + "".join(f"{t}.0 {json.dumps({'up': up, 'total': 2})}\n" for t, up in lines))
    turns = [(5, 4, None), (38, 25, None), (60, 9, "ReadTimeout"), (155, 3, None)]
    with gzip.open(run / "turns.jsonl.gz", "wt") as fh:
        fh.writelines(json.dumps({"arrived_s": t, "seconds": s, "calls": [{"error": e}]}) + "\n" for t, s, e in turns)

    assert "| hang | after | 1 | 4 | 1 | 22 | 110 | 2 | inf | inf | 0 |" in report(tmp_path)


def test_a_router_that_does_not_name_its_replicas_is_not_called_blind(tmp_path) -> None:
    run = tmp_path / "engine-official-0"
    run.mkdir()
    (run / "events.log").write_text("100.0 start\n140.0 fail\n200.0 api server 000\n")
    (run / "health.log").write_text("99.0 \n130.0 OK\n162.0 OK\n")
    with gzip.open(run / "turns.jsonl.gz", "wt") as fh:
        fh.write(json.dumps({"arrived_s": 41, "seconds": 5, "calls": [{"error": None}]}) + "\n")

    assert "| engine | official | 1 | 1 | 0 | ? | ? | 1 |" in report(tmp_path)


def test_a_turn_that_fails_with_its_replica_is_hit(tmp_path) -> None:
    """The clock of the replay starts 2.5 s after "start", so it seems to end before the failure."""
    run = tmp_path / "kill-ours-0"
    run.mkdir()
    (run / "events.log").write_text("100.0 start\n140.0 fail\n")
    (run / "health.log").write_text("")
    with gzip.open(run / "turns.jsonl.gz", "wt") as fh:
        fh.write(json.dumps({"arrived_s": 35, "seconds": 2.5, "calls": [{"error": "RemoteProtocolError"}]}) + "\n")

    assert "| 1 | inf | inf | 0 |" in report(tmp_path)
