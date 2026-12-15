export interface Point2D {
  x: number;
  y: number;
}

export interface ExclusionZone {
  id: string;
  label: string;
  points: Point2D[];
}

export interface PolygonZone {
  points: Point2D[];
  exclusions: ExclusionZone[];
}

export interface TableZoneConfig {
  red: PolygonZone;
  blue: PolygonZone;
  calibrated: boolean;
}

export interface TrackingSettings {
  conf_threshold: number;
  zoom_level: number;
  adaptive_zoom: boolean;
  smoothness: number;
  lead_sec: number;
  hold_sec: number;
  auto_enhance: boolean;
  detection_fps: number;
  active_model: string;
}

export type TableModeType = "auto" | "full" | "focus";

export interface TableControlMode {
  mode: TableModeType;
  focus_point?: Point2D | null;
}

export interface MatchQueueItem {
  id: string;
  red: string;
  blue: string;
  round_label: string;
  notes: string;
}

export type FramingMode = "ambient" | "fit" | "cover";

export interface BrandingConfig {
  event_title: string;
  round_label: string;
  logo_url: string | null;
  framing_mode: FramingMode;
}

export interface RecordingConfig {
  auto_record_on_match: boolean;
  record_raw: boolean;
  record_red: boolean;
  record_blue: boolean;
}

export interface TimerState {
  status: "idle" | "running" | "paused" | "finished";
  actionId: number;
  elapsed: number;
  preCountEnabled: boolean;
  preCountDuration: number;
  duration: number;
  totalDuration: number;
}

export interface RecordingChannelStatus {
  channel: string;
  recording: boolean;
  file: string | null;
  frames_written: number;
  dropped_frames: number;
  duration_seconds: number;
  fps: number | null;
  resolution: number[] | null;
  error: string | null;
}

export interface RecordingStatus {
  recording: boolean;
  matchSynced: boolean;
  label: string;
  activeChannels: string[];
  framesWritten: number;
  droppedFrames: number;
  durationSeconds: number;
  channels: Record<string, RecordingChannelStatus>;
}

export interface RecordingFileItem {
  filename: string;
  sizeMb: number;
  modifiedAt: string;
}

export interface MatchStateSnapshot {
  version: number;
  serverTime: number;
  teams: {
    red: string;
    blue: string;
  };
  teamList: string[];
  matchQueue: MatchQueueItem[];
  activeMatchId: string | null;
  branding: BrandingConfig;
  videoWallFraming: FramingMode;
  timer: TimerState;
  zones: TableZoneConfig;
  trackingSettings: TrackingSettings;
  tableModes: {
    red: TableControlMode;
    blue: TableControlMode;
  };
  recordingConfig: RecordingConfig;
  cameraConfig: {
    topology: "single" | "dual";
    primarySource: string;
    secondarySource: string;
  };
  recording?: RecordingStatus;
}

export interface TelemetrySnapshot {
  backend: string;
  device: string;
  model_name: string;
  batch_mode: string;
  capture_fps: number;
  inference_ms: number;
  render_fps: number;
  topology: string;
  red_status: string;
  blue_status: string;
  red_conf: number | null;
  blue_conf: number | null;
  red_mode: string;
  blue_mode: string;
  viewers: Record<string, number>;
  uptime_sec: number;
}

export interface AuthState {
  authenticated: boolean;
  authDisabled: boolean;
  csrfToken?: string;
}

export interface SourceItem {
  id: string;
  label: string;
  type?: string;
  path?: string;
  sizeMb?: number;
  index?: number | null;
  resolution?: string | null;
  active?: boolean;
}

export interface SourcesResponse {
  active: {
    topology: "single" | "dual";
    primary: { id: string; type: string; label: string; connected: boolean; resolution: number[] | null; error: string | null };
    secondary: { id: string; type: string; label: string; connected: boolean; resolution: number[] | null; error: string | null };
  };
  cameras: SourceItem[];
  videos: SourceItem[];
}

export interface ModelItem {
  name: string;
  format: string;
  sizeMb: number;
}
