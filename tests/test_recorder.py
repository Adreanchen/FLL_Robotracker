import time
import numpy as np
import pytest

from backend.recorder import MultiStreamRecorder
from backend.state import MatchStateManager


def test_multistream_recorder_and_path_traversal_guard(tmp_path):
	rec_dir = tmp_path / "recordings"
	rec = MultiStreamRecorder(recordings_dir=rec_dir)

	st = rec.start(channels=("raw", "red"), label="Q1_Alpha_vs_Beta", match_synced=True)
	assert st["recording"] is True
	assert st["matchSynced"] is True

	frame_raw = np.full((120, 160, 3), (40, 80, 120), dtype=np.uint8)
	frame_red = np.full((120, 100, 3), (20, 20, 200), dtype=np.uint8)

	for i in range(15):
		rec.on_raw_frame(frame_raw)
		rec.on_red_frame(frame_red)
		time.sleep(0.03)

	stopped = rec.stop()
	assert stopped["recording"] is False
	assert stopped["channels"]["raw"]["frames_written"] >= 5
	assert stopped["channels"]["red"]["frames_written"] >= 5

	files = rec.list_recordings()
	assert len(files) == 2
	names = [f["filename"] for f in files]
	assert any("Q1_Alpha_vs_Beta_raw.mp4" in n for n in names)
	assert any("Q1_Alpha_vs_Beta_red.mp4" in n for n in names)

	# Path traversal must be rejected
	with pytest.raises(ValueError):
		rec.get_recording_path("../secret.mp4")

	# Download & delete valid file
	target_name = files[0]["filename"]
	assert rec.get_recording_path(target_name).is_file()
	rec.delete_recording(target_name)
	assert len(rec.list_recordings()) == 1


def test_match_synced_auto_record_hooks(tmp_path):
	rec = MultiStreamRecorder(recordings_dir=tmp_path / "recordings")
	sm = MatchStateManager(state_path=tmp_path / "state.json", teams_path=tmp_path / "teams.txt")

	cfg = sm.get_recording_config().model_copy(update={"auto_record_on_match": True, "record_raw": True})
	sm.set_recording_config(cfg)

	def on_start(snap):
		rcfg = sm.get_recording_config()
		if rcfg.auto_record_on_match:
			rec.start(["raw"], label=f"{snap['teams']['red']}_vs_{snap['teams']['blue']}", match_synced=True)

	def on_end(_snap):
		if rec.is_match_synced():
			rec.stop()

	sm.set_match_hooks(on_match_start=on_start, on_match_end=on_end)
	sm.start_timer(pre_count_enabled=False)
	assert rec.is_recording() is True
	rec.on_raw_frame(np.zeros((100, 120, 3), dtype=np.uint8))
	time.sleep(0.05)
	sm.reset_timer()
	assert rec.is_recording() is False
