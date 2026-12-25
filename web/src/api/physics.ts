import { api, unwrap } from './client'
import type { ApiResponse, TrajectoryFit } from '../types/api'

export interface TrajectoryPrimary {
  speed_ms: number | null
  speed_px_per_sec: number | null
  trajectory_model: string | null
  origin: { x_mm: number; y_mm: number; z_mm: number } | null
  landing: { x_mm: number; y_mm: number; z_mm: number } | null
}

export interface TrajectoryResponse {
  alert_id: string
  primary: TrajectoryPrimary | null
  trajectories: TrajectoryFit[]
  classification: { label: string; confidence: number } | null
}

export interface ActiveTrack {
  track_id: number
  centroid_x: number
  centroid_y: number
  consecutive_frames: number
  max_score: number
  area_px: number
  trajectory_length: number
}

export interface ActiveTracksResponse {
  camera_id: string
  tracks: ActiveTrack[]
}

export const getAlertTrajectory = (alertId: string): Promise<TrajectoryResponse> =>
  api
    .get<ApiResponse<TrajectoryResponse>>(`/physics/${encodeURIComponent(alertId)}/trajectory`)
    .then(unwrap)

export const getActiveTracks = (cameraId: string): Promise<ActiveTracksResponse> =>
  api
    .get<ApiResponse<ActiveTracksResponse>>(`/physics/${encodeURIComponent(cameraId)}/active-tracks`)
    .then(unwrap)
