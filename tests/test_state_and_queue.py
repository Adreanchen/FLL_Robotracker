import json
import time
import pytest

from backend.models_schema import BrandingConfig
from backend.state import MatchStateManager


def test_atomic_persistence_and_teams_txt_sync(tmp_path):
	state_path = tmp_path / "data" / "state.json"
	teams_path = tmp_path / "teams.txt"

	sm = MatchStateManager(state_path=state_path, teams_path=teams_path)
	sm.set_team_list(["AlphaBots", "BetaBots", "GammaGears"])
	sm.set_teams("AlphaBots", "BetaBots")
	sm.set_branding(BrandingConfig(event_title="Vienna Regional", round_label="Semi 1", framing_mode="cover"))

	assert teams_path.read_text(encoding="utf-8").splitlines() == ["AlphaBots", "BetaBots", "GammaGears"]
	assert state_path.is_file()
	raw = json.loads(state_path.read_text(encoding="utf-8"))
	assert raw["red"] == "AlphaBots"
	assert raw["branding"]["event_title"] == "Vienna Regional"

	# Reload from disk into fresh manager
	sm2 = MatchStateManager(state_path=state_path, teams_path=teams_path)
	snap = sm2.get_snapshot()
	assert snap["teams"]["red"] == "AlphaBots"
	assert snap["teams"]["blue"] == "BetaBots"
	assert snap["branding"]["framing_mode"] == "cover"


def test_match_queue_crud_import_and_next_match(tmp_path):
	sm = MatchStateManager(state_path=tmp_path / "state.json", teams_path=tmp_path / "teams.txt")
	sm.import_matches_text("Red, Blue, Round\nTeam A, Team B, R1\nTeam C vs Team D\n", replace=True)
	snap = sm.get_snapshot()
	assert len(snap["matchQueue"]) == 2
	m1_id = snap["matchQueue"][0]["id"]
	m2_id = snap["matchQueue"][1]["id"]

	# Reorder
	snap = sm.reorder_matches([m2_id, m1_id])
	assert snap["matchQueue"][0]["id"] == m2_id

	# Next Match loads first then second
	snap = sm.next_match()
	assert snap["teams"]["red"] == "Team C"
	assert snap["teams"]["blue"] == "Team D"

	snap = sm.next_match()
	assert snap["teams"]["red"] == "Team A"
	assert snap["branding"]["round_label"] == "R1"

	sm.delete_match(m1_id)
	assert len(sm.get_snapshot()["matchQueue"]) == 1


def test_timer_start_pause_resume_adjust_and_expiry(tmp_path):
	sm = MatchStateManager(state_path=tmp_path / "state.json", teams_path=tmp_path / "teams.txt")
	ended = []
	sm.set_match_hooks(on_match_end=lambda s: ended.append(s["timer"]["status"]))

	sm.set_timer_settings(pre_count_enabled=False, duration=10, pre_count_duration=0)
	sm.start_timer(pre_count_enabled=False)
	time.sleep(0.05)

	paused = sm.pause_timer()
	assert paused["timer"]["status"] == "paused"
	paused_elapsed = paused["timer"]["elapsed"]
	time.sleep(0.06)
	# Elapsed must freeze while paused
	assert sm.get_snapshot()["timer"]["elapsed"] == pytest.approx(paused_elapsed, abs=0.005)

	resumed = sm.resume_timer()
	assert resumed["timer"]["status"] == "running"

	# Adjust -10s to force expiry
	sm.adjust_timer(-15)
	expired = sm.check_timer_expiry()
	assert expired is not None
	assert expired["timer"]["status"] == "finished"
	assert ended == ["finished"]

	sm.reset_timer()
	assert sm.get_snapshot()["timer"]["status"] == "idle"
