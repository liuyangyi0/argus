import { api, unwrap } from './client'
import type { ApiResponse, StoryboardResponse } from '../types/api'
import type {
  ReplayClipListResponse,
  ReplayClipMutationResponse,
  ReplayMetadataResponse,
  ReplayPinFrameResponse,
  ReplaySignalsResponse,
} from '../types/generated-openapi'

export type ReplayMetadataPayload = Partial<ReplayMetadataResponse>

export type ReplaySignalsPayload = Omit<
  Partial<ReplaySignalsResponse>,
  'clips' | 'trajectory_points'
> & {
  clips?: Array<{
    start_index: number
    end_index: number
    label: string
    created_at?: string
  }>
  trajectory_points?: Record<string, Array<{
    frame_index: number
    x: number
    y: number
    t?: number
  }>>
}

export interface ReplayReferenceResponse {
  available: boolean
  frame_base64?: string | null
  source_date?: string
}

// ── Replay (FR-033) ──
export const getReplayMetadata = (alertId: string) =>
  api
    .get<ApiResponse<ReplayMetadataPayload>>(`/replay/${encodeURIComponent(alertId)}/metadata`)
    .then(unwrap)
export const getReplaySignals = (alertId: string) =>
  api
    .get<ApiResponse<ReplaySignalsPayload>>(`/replay/${encodeURIComponent(alertId)}/signals`)
    .then(unwrap)
export const getReplayVideoUrl = (alertId: string) =>
  `/api/replay/${encodeURIComponent(alertId)}/video`
export const getReplayFrameUrl = (alertId: string, index: number) =>
  `/api/replay/${encodeURIComponent(alertId)}/frame/${index}`
export const getReplayHeatmapUrl = (alertId: string, index: number) =>
  `/api/replay/${encodeURIComponent(alertId)}/heatmap/${index}`
export const getReplayReference = (
  alertId: string,
  params?: { date?: string; time?: string; frame_offset_seconds?: number },
) =>
  api
    .get<ApiResponse<ReplayReferenceResponse>>(`/replay/${encodeURIComponent(alertId)}/reference`, { params })
    .then(unwrap)
export const pinReplayFrame = (alertId: string, data: { index: number; label: string }) =>
  api
    .post<ApiResponse<ReplayPinFrameResponse>>(`/replay/${encodeURIComponent(alertId)}/pin-frame`, data)
    .then(unwrap)
export const addReplayClip = (
  alertId: string,
  data: { start_index: number; end_index: number; label?: string },
) => api
  .post<ApiResponse<ReplayClipMutationResponse>>(`/replay/${encodeURIComponent(alertId)}/clips`, data)
  .then(unwrap)
export const deleteReplayClip = (alertId: string, index: number) =>
  api
    .delete<ApiResponse<ReplayClipListResponse>>(`/replay/${encodeURIComponent(alertId)}/clips/${index}`)
    .then(unwrap)

// ── Multi-camera Storyboard ──
export const getStoryboard = (alertId: string): Promise<StoryboardResponse> =>
  api
    .get<ApiResponse<StoryboardResponse>>(`/replay/storyboard/${encodeURIComponent(alertId)}`)
    .then(unwrap)
