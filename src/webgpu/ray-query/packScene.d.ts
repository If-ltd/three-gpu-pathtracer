import type { Camera, Scene } from 'three';

export class UnsupportedSceneError extends Error {}
export const PARAM_BYTES: number;
export const VERTEX_BYTES: number;
export function packScene( scene: Scene, camera: Camera, options: {
	width: number; height: number; samples?: number; bounces?: number; seed?: number; denoise?: boolean;
} ): { data: ArrayBuffer; params: Float32Array<ArrayBuffer>; vertices: Float32Array; texels: Float32Array };
export function updateView( scene: Scene, camera: Camera, params: Float32Array<ArrayBuffer>, samples: number ): void;
