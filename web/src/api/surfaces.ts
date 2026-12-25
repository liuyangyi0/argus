import { api, unwrap } from './client'
import type { ApiResponse } from '../types/api'

export interface SurfaceRegion {
  id: string
  material: 'glass' | 'water'
  carried?: boolean
  polygon: [number, number][]
}

export interface CameraSurfaces {
  camera_id: string
  state: 'collecting' | 'candidate' | 'confirmed' | 'empty' | 'disabled' | 'unavailable'
  reference_size: [number, number] | null
  regions: SurfaceRegion[]
}

export function getCameraSurfaces(id: string, signal: AbortSignal) {
  return api.get<ApiResponse<CameraSurfaces>>(
    `/cameras/${encodeURIComponent(id)}/surfaces`,
    { signal },
  ).then(unwrap)
}
