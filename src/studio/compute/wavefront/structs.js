import { StructTypeNode } from 'three/webgpu';

// Persistent per-path-slot state. One slot per in-flight path, holding everything needed to resolve
// the previous frame's trace results and stage the next bounce.
export const rayDataStruct = new StructTypeNode( {

	diffuseThroughput: 'vec3f',
	diffuseResult: 'vec3f',
	diffuseScatter: 'vec3f',
	diffuseLight: 'vec3f',
	throughputColor: 'vec3f',
	currentBounce: 'uint',

	resultColor: 'vec4f',

	emission: 'vec3f',
	scatterPdf: 'float',

	scatterColor: 'vec3f',

	// the smallest scatter pdf seen along the path, for the glossy filter
	minPdf: 'float',

	origin: 'vec3f',

	// whether every scatter so far has been transmissive, for the background modes
	isFullyTransmissive: 'uint',

	direction: 'vec3f',
	side: 'float',

	normal: 'vec3f',
	objectIndex: 'int',

	barycoord: 'vec3f',
	pixelIndex: 'uint',

	indices: 'vec3u',
	seed: 'uint',

	lightDirection: 'vec3f',
	lightPdf: 'float',

	lightEmission: 'vec3f',
	lightDist: 'float',

	lightBsdf: 'vec3f',
	lightBsdfPdf: 'float',

	rayIntersectionIndex: 'int',
	shadowRayIntersectionIndex: 'int',
	lightType: 'int',

	// the traced segment length, for the transmission attenuation applied by MaterialKernel
	dist: 'float',

	// alpha test pass throughs, counted separately from the bounce count
	alphaDepth: 'uint',

	// the camera segment's maximum trace distance, carried across alpha pass throughs
	maxDist: 'float',

	// the path's hero wavelength, negative until its reconstruction weight is applied at the
	// first dispersive interaction
	dispersionWavelength: 'float',

}, 'RayData' );

// r187 binds storage as arrays. Reuse the alignment word of ray zero for
// the count so a reset still clears just the first u32. Writers touch only
// named ray fields and never overwrite the counter. Both layouts are 48 B.
const rayFields = {
	pixelIndex: 'uint',
	currentBounce: 'uint',
	seed: 'uint',
	origin: 'vec3f',
	alphaDepth: 'uint',
	direction: 'vec3f',
	maxDist: 'float',
};
export const rayQueueStruct = new StructTypeNode( {
	length: 'uint', ...rayFields,
}, 'TraceQueuedRay' );
export const rayQueueAtomicStruct = new StructTypeNode( {
	length: { type: 'uint', atomic: true }, ...rayFields,
}, 'AtomicQueuedRay' );

// Pixel queue words 0 and 1 hold the cursor and active count.
export const PIXEL_QUEUE_HEADER = 2;

// Compact trace result, written by the trace kernels at the ray's queue index and consumed by
// LogicKernel the following frame. objectIndex < 0 encodes a miss.
export const intersectionResultStruct = new StructTypeNode( {

	barycoord: 'vec3f',
	objectIndex: 'int',

	position: 'vec3f',
	dist: 'float',

	normal: 'vec3f',
	side: 'float',

	indices: 'vec3u',

}, 'TraceResult' );

// Shadow traversal uses distance locally. The next WaveFront step needs
// only visibility and the flag for a blocker along the BSDF path.
export const shadowIntersectionResultStruct = new StructTypeNode( {
	objectIndex: 'int',
	forwardBlocked: 'uint',
}, 'ShadowTraceResult' );
