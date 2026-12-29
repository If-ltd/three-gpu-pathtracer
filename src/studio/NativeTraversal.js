import { recordOidn } from './NativeOidn.js';
import { Matrix4, Vector3 } from 'three/webgpu';

// Read the same instance/cluster ranges as the Studio TLAS. In particular two
// coincident, oppositely printed surfaces are distinct object/triangle pairs.
export function packTraversalScene( data, validateOnly = false ) {

	const { nodes, transforms, traceTriangles } = data.storage;
	const tree = nodes.proxyNode.value.array;
	const placements = transforms.proxyNode.value.array;
	const vertices = traceTriangles.proxyNode.value.array;
	const positions = new Float32Array( vertices.buffer, vertices.byteOffset, vertices.length );
	const ranges = [];
	let count = 0;
	function walk( node, object ) {

		const y = tree[ node * 16 + 12 ], x = tree[ node * 16 + 13 ];
		if ( ( x >>> 16 ) === 0 ) {

			walk( node + 1, object );
			walk( node + y, object );

		} else if ( object === null ) {

			const slot = x & 0xffffff;
			if ( placements[ slot * data.structs.transform.getLength() + 32 ] ) walk( y, slot );

		} else {

			const length = x & 0xffff;
			ranges.push( { object, start: y, length } );
			count += length;

		}

	}
	walk( 0, null );
	if ( count === 0 ) return null;
	// Geometry is indexed by a u32 count and carried in a byte-addressed graph.
	if ( 4 + count * 48 > 0xffffffff ) throw new RangeError( 'Geometry exceeds the resident wire format' );
	if ( validateOnly ) return true;
	const packet = new Uint32Array( 1 + 12 * count );
	packet[ 0 ] = count;
	const output = new Float32Array( packet.buffer );
	const matrices = new Float32Array( placements.buffer, placements.byteOffset, placements.length );
	const matrix = new Matrix4(), point = new Vector3();
	let offset = 1, currentObject = null;
	for ( const { object, start, length } of ranges ) {

		if ( currentObject !== object ) {

			matrix.fromArray( matrices, object * data.structs.transform.getLength() );
			currentObject = object;

		}

		for ( let i = start; i < start + length; i ++ ) {

			for ( let j = 0; j < 12; j += 4 ) {

				point.fromArray( positions, i * 12 + j ).applyMatrix4( matrix );
				output[ offset + j ] = point.x;
				output[ offset + j + 1 ] = point.y;
				output[ offset + j + 2 ] = point.z;

			}

			packet[ offset + 3 ] = object;
			packet[ offset + 7 ] = i;
			offset += 12;

		}

	}

	return new Uint8Array( packet.buffer );

}

// Capture Three's resolved programs and binding order synchronously. Textures
// (including GPU-generated atlases) are copied once per version, never per ray.
const texelSizes = { r8unorm: 1, rg8unorm: 2, rgba8unorm: 4, 'rgba8unorm-srgb': 4,
	r16float: 2, rg16float: 4, rgba16float: 8, r32float: 4, rg32float: 8, rgba32float: 16, r32uint: 4 };

function textureUpload( device, texture, pages ) {

	const bytes = texelSizes[ texture.format ];
	if ( ! bytes ) throw new Error( 'Unsupported WaveFront texture ' + texture.format );
	const levels = [];
	let size = 0;
	for ( let mipLevel = 0; mipLevel < texture.mipLevelCount; mipLevel ++ ) {

		const width = Math.max( 1, texture.width >> mipLevel );
		const height = Math.max( 1, texture.height >> mipLevel );
		const layers = Math.max( 1, texture.depthOrArrayLayers >> ( texture.dimension === '3d' ? mipLevel : 0 ) );
		for ( const [ z, x, y, w, h ] of pages ?? [ [ 0, 0, 0, width, height ] ] ) {

			const count = pages ? 1 : layers;
			const bytesPerRow = Math.ceil( w * bytes / 256 ) * 256;
			levels.push( { mipLevel, width: w, height: h, layers: count, bytesPerRow, offset: size, origin: { x, y, z } } );
			size += bytesPerRow * h * count;

		}

	}

	return { length: size, device, texture, levels };

}

// All scene and guide textures belong to the renderer device. Submit their
// copies together and map once per staging buffer, respecting maxBufferSize.
async function copyTextures( uploads, packet, start ) {

	const textures = uploads.filter( entry => entry.data.texture );
	if ( ! textures.length ) return;
	const { device } = textures[ 0 ].data;
	const encoder = device.createCommandEncoder();
	const batches = [];
	let batch;
	for ( const { descriptor, data } of textures ) {

		if ( ! batch || batch.size + data.length > device.limits.maxBufferSize ) {

			batch = { size: 0, copies: [] };
			batches.push( batch );

		}

		batch.copies.push( { data, src: batch.size, dst: start + descriptor.offset } );
		batch.size += data.length;

	}

	try {

		for ( const item of batches ) {

			const buffer = device.createBuffer( { size: item.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ } );
			item.buffer = buffer;
			for ( const { data, src } of item.copies ) {

				for ( const { mipLevel, width, height, layers, bytesPerRow, offset, origin } of data.levels ) {

					encoder.copyTextureToBuffer( { texture: data.texture, mipLevel, origin },
						{ buffer, bytesPerRow, offset: src + offset, rowsPerImage: height }, [ width, height, layers ] );

				}

			}

		}

		device.queue.submit( [ encoder.finish() ] );
		await Promise.all( batches.map( async ( { buffer, copies } ) => {

			await buffer.mapAsync( GPUMapMode.READ );
			const mapped = buffer.getMappedRange();
			for ( const { data, src, dst } of copies ) packet.set( new Uint8Array( mapped, src, data.length ), dst );

		} ) );

	} finally {

		for ( const item of batches ) item.buffer?.destroy();

	}

}

// Keep the preview cadence independent of the larger continuation pool.
const PREVIEW_PATHS = 65536;

function record( tracer, cache, query, scene, lightingAt, growAfterPreview, patchAtlas ) {

	const backend = tracer.renderer.backend;
	const resources = [], programs = [], commands = [], stages = [], uploads = [], labels = [];
	const kernels = [ 'resetSlotsKernel', 'zeroDispatchKernel', 'zeroShadowDispatchKernel', 'populatePixelIndicesKernel',
		'logicKernel', 'clearMaterialQueueKernel', 'materialQueueKernel', 'materialKernel', 'rayDispatchConverter',
		'traceRayKernel', 'shadowDispatchConverter', 'traceShadowRayKernel', 'primeSampleCountersKernel',
		'tallySampleCountsKernel', 'clearAdaptiveQueueKernel', 'adaptiveSamplingKernel' ];
	// These buffers are initialized and updated on the GPU only. Do not
	// scan their zero-filled CPU shadows when recording a fresh view.
	const scratch = new Set( [ tracer.rayDataStorage, tracer.rayQueue, tracer.shadowRayQueue,
		tracer.rayIntersectionsStorage, tracer.shadowRayIntersectionsStorage, tracer.pixelQueue,
		tracer.adaptiveRisk, tracer.adaptiveTargets, tracer.materialWorkQueue, tracer.sampleCountersStorage ] );
	// Only scene attributes follow Three's version contract. Dispatch and
	// accumulation buffers must start empty even when their identity is stable.
	const attributes = new Set( Object.values( scene.storage ).map( node => node?.proxyNode?.value ) );
	const ids = new Map();
	const nextCache = new Map();
	// Record the actual packed uniform locations. The active queue can be
	// smaller than the pool after adaptive classification.
	const slotNodes = new Set( [ tracer.resetSlotsKernel.uniformNodes.end, tracer.logicKernel.uniformNodes.rayCount,
		tracer.materialKernel.uniformNodes.rayCount, tracer.materialQueueKernel.uniformNodes.rayCount ] );
	let slots = [];
	function add( descriptor, key, data ) {

		const id = resources.push( descriptor ) - 1;
		if ( key ) ids.set( key, id );
		if ( data ) uploads.push( { descriptor, data } );
		return id;

	}
	function bind( b ) {

		if ( b.isUniformBuffer ) {

			const a = b.buffer;
			for ( const u of b.uniforms ?? [] ) {

				if ( slotNodes.has( u.nodeUniform?.node ) ) slots.push( [ resources.length, u.offset * 4 ] );

			}
			return add( { kind: 'uniform', size: a.byteLength }, null,
				new Uint8Array( a.buffer ?? a, a.byteOffset, a.byteLength ).slice() );

		}
		if ( b.isStorageBuffer ) {

			const a = b.attribute;
			if ( ids.has( a ) ) return ids.get( a );
			if ( query && b.name === 'StorageBuffer_bvh_nodes' ) return add( { kind: 'mesh' }, a );
			const bytes = new Uint8Array( a.array.buffer, a.array.byteOffset, a.array.byteLength );
			const previous = cache.get( a );
			const reuse = previous?.version === a.version && previous?.array === a.array ? previous.id : null;
			const immutable = attributes.has( a ) && b.access === 'readOnly';
			const id = add( { kind: 'storage', size: bytes.length, reuse, immutable }, a, scratch.has( a ) || reuse !== null ? null : bytes );
			if ( attributes.has( a ) ) nextCache.set( a, { id, version: a.version, array: a.array } );
			return id;

		}
		const t = b.texture;
		if ( b.isSampledTexture ) {

			if ( ids.has( t ) ) return ids.get( t );
			const gpu = backend.get( t ).texture;
			const { format, width, height, depthOrArrayLayers: layers, mipLevelCount: levels, dimension } = gpu;
			const storage = b.store === true;
			const previous = cache.get( gpu );
			const isAtlas = t === scene.textureAtlas.texture;
			const atlas = isAtlas && patchAtlas && layers > 1 && levels === 1 && format === 'rgba8unorm';
			const revision = isAtlas ? scene.textureAtlas.hashes : t.version;
			const reuse = ! storage && previous && previous.revision === revision ? previous.id : null;
			const versions = atlas ? scene.textureAtlas.pageVersions : null;
			// Compare with the last acknowledged graph. Several edits may have
			// landed since it was submitted, including edits to different pages.
			if ( versions && previous?.versions && reuse === null ) {

				const pages = [];
				for ( let i = 0; i < layers; i ++ ) {

					const now = versions[ i ];
					const before = previous.versions[ i ];
					if ( now === before ) continue;
					// A cancelled frame may have skipped a revision of this same page.
					const rect = now.previous === before.id && now.rect ? now.rect : [ 0, 0, width, height ];
					pages.push( [ i, ...rect ] );

				}
				const id = add( { kind: 'atlas', reuse: previous.id, pages }, t, textureUpload( backend.device, gpu, pages ) );
				nextCache.set( gpu, { id, revision, versions } );
				return id;

			}
			const id = add( { kind: 'texture', format, width, height, layers, levels, dimension, atlas,
				array: t.isArrayTexture === true || t.isDataArrayTexture === true || ( dimension === '2d' && layers > 1 ), storage, reuse }, t,
				storage || reuse !== null ? null : textureUpload( backend.device, gpu ) );
			if ( ! storage ) nextCache.set( gpu, { id, revision, versions } );
			return id;

		}
		if ( ! b.isSampler ) throw new Error( 'Unsupported WaveFront binding ' + b.name );
		return add( { kind: 'sampler', wrap: [ t.wrapS, t.wrapT, t.wrapR ?? 1001 ], min: t.minFilter, mag: t.magFilter } );

	}
	const budget = tracer.frameBudget;
	const compute = backend.compute;
	const pipelines = tracer.renderer._pipelines;
	const getForCompute = pipelines.getForCompute;
	let loopStart = - 1;
	backend.compute = ( group, node, bindings, pipeline, size ) => {

		if ( node === tracer.logicKernel.kernel ) loopStart = commands.length;
		const code = pipeline.computeShader;
		let program = programs.indexOf( code );
		if ( program < 0 ) {

			program = programs.push( code ) - 1;
			labels.push( kernels.find( name => tracer[ name ]?.kernel === node ) ?? 'compute' );

		}
		const groups = bindings.map( group => group.bindings.map( bind ) );
		const dispatch = size ?? node.dispatchSize;
		const indirect = dispatch.isIndirectStorageBufferAttribute ? ids.get( dispatch ) : null;
		if ( indirect === undefined ) throw new Error( 'Unbound indirect dispatch' );
		commands.push( { program, groups, indirect, grid: indirect === null ? [ dispatch[ 0 ], dispatch[ 1 ] ?? 1, dispatch[ 2 ] ?? 1 ] : null } );

	};
	try {

		// Only during synchronous recording. Keep Three's node disposal
		// registration without compiling a second set of WebGPU pipelines.
		pipelines.getForCompute = node => {

			pipelines.get( node );
			return tracer.renderer._nodes.getForCompute( node );

		};
		if ( lightingAt && tracer.adaptiveSampling && ! query ) tracer.frameBudget = Math.min( budget, PREVIEW_PATHS );
		tracer.rayCount = 0;
		const task = tracer.createRenderTask();
		let begin = 0;
		let growing = false;
		for ( ;; ) {

			task.next();
			if ( loopStart < begin ) throw new Error( 'Missing WaveFront logic pass' );
			const tally = commands.length;
			tracer._tallySamples();
			const limit = tracer.adaptiveStage;
			if ( begin && slots.length < 3 ) throw new Error( 'Missing adaptive pool bindings' );
			stages.push( { begin, loopStart, tally, end: commands.length, limit, slots, capacity: tracer.rayCount,
				...( growing && { growAfterPreview: true } ) } );
			slots = [];
			if ( ! tracer.adaptiveSampling || limit >= tracer.maxSamples ) break;
			begin = commands.length;
			tracer.frameBudget = budget;
			const pixels = tracer.outputTarget.width * tracer.outputTarget.height;
			const requested = tracer._getRequestedSlotCount( pixels );
			// The existing pool must hold both schedules. ResetSlots takes only
			// the extra pixels off the queue without touching any live path.
			growing = stages.length === 1 && growAfterPreview && lightingAt && lightingAt < limit &&
				requested > tracer.rayCount && requested <= tracer.rayCapacity;
			if ( growing ) {

				tracer._applyBudget( pixels );
				continue;

			}
			tracer._queueAdaptivePixels();
			tracer.adaptiveStage = Math.min( tracer.maxSamples, limit * 2 );
			tracer.rayCount = 0;
			tracer._applyBudget( pixels );

		}

	} finally {

		tracer.frameBudget = budget;
		backend.compute = compute;
		pipelines.getForCompute = getForCompute;

	}
	const graph = { resources, programs, labels, commands, stages, counters: ids.get( tracer.sampleCountersStorage ),
		queue: ids.get( tracer.pixelQueue ), adaptive: tracer.adaptiveSampling, output: ids.get( tracer.outputTarget ),
		diffuse: tracer.captureDiffuse ? ids.get( tracer.diffuseTarget ) : null };
	return { graph, uploads, nextCache };

}

// Each record replaces at least one solid 256-byte block with three words
// and the literal prefix. Use the mapped texture row alignment as the stride.
function packUploads( packet, start ) {

	const words = new Uint32Array( packet.buffer, start );
	const block = 64;
	let write = 0, read = 0;
	for ( let i = 0; i + block <= words.length; i += block ) {

		const value = words[ i ];
		if ( words[ i + block - 1 ] !== value ) continue;
		let end = i + 1;
		while ( end < words.length && words[ end ] === value ) end ++;
		if ( end - i < block ) continue;

		words.copyWithin( write + 3, read, i );
		words[ write ++ ] = i - read;
		words[ write ++ ] = end - i;
		words[ write ++ ] = value;
		write += i - read;
		read = end;
		i = Math.ceil( end / block ) * block - block;

	}
	if ( ! write ) return packet;
	words.copyWithin( write, read );
	const length = start + ( write + words.length - read ) * 4;
	new Uint32Array( packet.buffer, 0, 1 )[ 0 ] = length - 16;
	return new Uint8Array( packet.buffer.transferToFixedLength( length ) );

}

async function encode( plan, target, present, geometry, compact ) {

	let size = 0;
	const uploads = plan?.uploads ?? [];
	for ( const { descriptor, data } of uploads ) {

		descriptor.offset = size;
		size += data.length;

	}
	if ( geometry ) {

		plan.graph.geometry = size;
		size += geometry.length;

	}
	// The worker must opt in before any resource offsets can reference
	// unpacked bytes. Keep small updates and shader warm-up packets unchanged.
	const pack = compact && size >= 1024 * 1024 && size % 4 === 0;
	if ( pack ) plan.graph.uploadBytes = size;
	const json = plan ? new TextEncoder().encode( JSON.stringify( plan.graph ) ) : new Uint8Array();
	const jsonSize = pack ? Math.ceil( json.length / 4 ) * 4 : json.length;
	if ( 16 + jsonSize + size > 0xffffffff ) throw new RangeError( 'WaveFront graph exceeds the resident wire format' );
	const packet = new Uint8Array( 16 + jsonSize + size );
	new Uint32Array( packet.buffer, 0, 4 ).set( [ packet.length - 16, jsonSize, target, Number( present ) ] );
	packet.set( json, 16 );
	const start = 16 + jsonSize;
	packet.fill( 32, 16 + json.length, start ); // JSON whitespace aligns the binary payload.
	const reads = copyTextures( uploads, packet, start );
	for ( const { descriptor, data } of uploads ) {

		if ( ! data.texture ) packet.set( data, start + descriptor.offset );

	}
	if ( geometry ) packet.set( geometry, start + plan.graph.geometry );
	await reads;
	return pack ? packUploads( packet, start ) : packet;

}

// The worker sends ascending literal byte ranges with 16-byte headers.
// Uint8Array initializes the omitted all-zero blocks in both RGBA16F planes.
function expandLighting( payload, bytes ) {

	const data = new DataView( payload.buffer, payload.byteOffset, payload.length );
	const output = new Uint8Array( bytes );
	let previousEnd = 0;
	for ( let i = 0; i < payload.length; ) {

		if ( i + 16 > payload.length ) throw new Error( 'Incomplete lighting range' );
		const offset = data.getUint32( i, true );
		const length = data.getUint32( i + 4, true );
		i += 16;
		if ( offset < previousEnd || ! length || offset + length > bytes || i + length > payload.length ) {

			throw new Error( 'Invalid lighting range' );

		}
		output.set( payload.subarray( i, i + length ), offset );
		i += length;
		previousEnd = offset + length;

	}
	return output;

}

export class NativeTraversal {

	constructor( worker, scene ) {

		this.worker = worker;
		this.scene = scene;
		this.programs = [];
		this.metalMatrix = false;
		this.compactUploads = false;
		this.patchAtlas = false;
		this.growAfterPreview = false;
		this.geometryDirty = false;
		this.cache = new Map();
		this.reset();

	}

	reset() {

		this.limit = null;
		this.pixels = null;
		this.filterMs = 0;
		this.timing = { api: 'other', packetMs: 0, warmupWaitMs: 0, roundTripMs: 0, planMs: 0, stepMs: 0,
			batches: 0, previewFilterMs: 0, finalFilterMs: 0, frameUploadMs: 0, lightingBytes: 0, expandMs: 0 };
		this.counts = { min: 0, max: 0, avg: 0 };

	}

	precompile( sources ) {

		if ( this.warmup || this.programs.length ) return;
		const packet = encode( { graph: sources, uploads: [] }, 0, 0xffffffff ).then( bytes => this.worker.render( bytes ) );
		// A cancelled capture can be disposed before step. Retain the outcome
		// so that a live capture observes the original compilation failure.
		this.warmup = Promise.allSettled( [ packet ] );

	}

	async finishWarmup() {

		const start = performance.now();
		const [ result ] = await this.warmup;
		this.warmup = null;
		this.timing.warmupWaitMs += performance.now() - start;
		if ( result.status === 'rejected' ) throw result.reason;
		if ( result.value.length !== 32 ) throw new Error( 'Invalid Metal warm-up response' );
		this.metalMatrix = result.value[ 0 ] === 1;
		this.compactUploads = result.value[ 1 ] === 1;
		this.growAfterPreview = result.value[ 2 ] === 1;
		this.patchAtlas = result.value[ 3 ] === 2;

	}

	updateGeometry( scene ) {

		this.scene = scene;
		this.geometryDirty = this.worker.backend === 'ray-query';
		this.reset();

	}

	async prepareOidn( device, textures, createNetwork, preview, samples ) {

		this.reset();
		// The first network can prepare its weights during MRT compilation.
		// A resident network only needs new guides unless the image layout changed.
		if ( this.network ) textures = await textures;
		if ( ! this.network || textures[ 0 ].width !== this.filterWidth ||
			textures[ 0 ].height !== this.filterHeight || this.network.graph.packed !== preview ) {

			this.network = await recordOidn( device, textures, async ( recorder, register ) => {

				if ( this.warmup ) await this.finishWarmup();

				return createNetwork( recorder, register, this.metalMatrix );

			}, preview, device.adapterInfo?.vendor === 'apple'
				? sources => { if ( ! this.metalMatrix ) this.precompile( sources ); } : undefined );
			textures = await textures;

		}
		const { width, height } = textures[ 0 ];
		this.filterWidth = width;
		this.filterHeight = height;
		const guides = textures.map( t => ( { kind: 'texture', format: t.format, width, height, layers: 1,
			levels: 1, dimension: '2d', array: false, storage: false } ) );
		this.filter = {
			graph: { guides, samples },
			uploads: guides.map( ( descriptor, i ) => ( {
				descriptor, data: textureUpload( device, textures[ i ] ),
			} ) ),
		};

	}

	async step( tracer, target, present, lightingAt, motionLighting = false ) {

		if ( motionLighting ) {

			if ( ! tracer.captureDiffuse || lightingAt !== undefined ) throw new Error( 'Expected a two-plane motion capture' );
			// The next still must upload the network again after a raw motion plan.
			this.filter = null;

		}

		const generation = tracer._adaptiveGeneration;
		const timing = this.timing;
		const started = performance.now();
		const plan = this.limit === tracer.maxSamples ? null : record( tracer, this.cache, this.worker.backend === 'ray-query', this.scene, lightingAt, this.growAfterPreview, this.patchAtlas );
		// A paused denoiser can consume the already uploaded final planes.
		if ( ! plan && target > 0 && ( this.counts.convergedMin ?? this.counts.min ) >= target ) return true;
		const programs = plan?.graph.programs;
		if ( programs && programs.length === this.programs.length && programs.every( ( code, i ) => this.programs[ i ] === code ) ) {

			delete plan.graph.programs;

		}
		const geometry = this.geometryDirty ? packTraversalScene( this.scene ) : null;
		if ( this.geometryDirty && ! geometry ) throw new Error( 'Invalid updated Ray Query geometry' );
		if ( plan && this.filter ) {

			if ( this.network === this.uploadedNetwork ) {

				plan.graph.oidnUpdate = this.filter.graph;

			} else {

				plan.graph.oidn = { ...this.network.graph, ...this.filter.graph };
				plan.uploads.push( ...this.network.uploads );

			}
			plan.uploads.push( ...this.filter.uploads );

		}
		const request = motionLighting ? 0 : lightingAt ?? ( ! this.filter && present );
		if ( plan ) {

			plan.graph.timing = true;
			if ( motionLighting ) plan.graph.motionLighting = true;
			if ( this.growAfterPreview && this.filter && lightingAt ) plan.graph.sparseLighting = true;

		}
		// Continuations have no uploads. Submit them before returning control to
		// the renderer so it can composite an independent preview concurrently.
		const packet = plan ? await encode( plan, target, request, geometry, this.compactUploads ) :
			new Uint8Array( new Uint32Array( [ 0, 0, target, Number( request ) ] ).buffer );
		const encoded = performance.now();
		timing.packetMs += encoded - started;
		if ( this.warmup ) await this.finishWarmup();

		const submitted = performance.now();
		const response = await this.worker.render( packet );
		timing.roundTripMs += performance.now() - submitted;
		timing.batches ++;
		let frame = response.subarray( 0, - 16 );
		const trailer = new DataView( response.buffer, response.byteOffset + frame.length, 16 );
		if ( frame.length < 32 || trailer.getUint32( 0 ) !== 0x54494d45 ) throw new Error( 'Missing WaveFront TIME trailer' );
		const api = trailer.getUint32( 4, true );
		timing.api = api === 1 ? 'metal' : api === 2 ? 'vulkan' : 'other';
		timing.planMs += trailer.getFloat32( 8, true );
		timing.stepMs += trailer.getFloat32( 12, true );
		if ( plan ) {

			this.cache = plan.nextCache;
			this.programs = programs;
			this.uploadedNetwork = this.filter ? this.network : null;

		}
		if ( generation !== tracer._adaptiveGeneration ) return false;
		this.geometryDirty = false;
		this.limit = tracer.maxSamples;
		const [ min, max, lo, hi, pixels, convergedMin, adaptiveStage, activePixels ] = new Uint32Array( frame.buffer, frame.byteOffset, 8 );
		this.counts = { min, max, avg: pixels ? ( hi * 4294967296 + lo ) / pixels : 0,
			...( tracer.adaptiveSampling ? { convergedMin, adaptiveStage, activePixels } : {} ) };
		if ( frame.length === 32 ) return false;
		const backend = tracer.renderer.backend;
		const { width, height } = tracer.outputTarget;
		const planes = tracer.captureDiffuse ? [ tracer.outputTarget, tracer.diffuseTarget ] : [ tracer.outputTarget ];
		const bytes = width * height * 16;
		const compact = lightingAt !== undefined && tracer.captureDiffuse && frame.length < 32 + 2 * bytes;
		let offset = 32;
		let packed = false;
		if ( this.filter && ( compact || ! tracer.captureDiffuse || target === this.filter.graph.samples ) ) {

			const header = new DataView( frame.buffer, frame.byteOffset, frame.length );
			const tag = header.getUint32( offset );
			const sparse = tag === 0x4f495a48 || tag === 0x4f495a4e; // OIZH, OIZN
			packed = tag === 0x4f494448 || tag === 0x4f495a48; // final half-float planes
			if ( ! packed && ! sparse && tag !== 0x4f49444e ) throw new Error( 'Missing native OIDN output' );
			const filterMs = header.getFloat32( offset + 4, true );
			this.filterMs += filterMs;
			if ( compact && ! packed ) timing.previewFilterMs += filterMs;
			else timing.finalFilterMs += filterMs;
			if ( header.getUint32( offset + 8, true ) !== width || header.getUint32( offset + 12, true ) !== height ) {

				throw new Error( 'Invalid native OIDN dimensions' );

			}
			offset += 16;
			if ( compact || packed ) timing.lightingBytes += frame.length - offset;
			if ( sparse ) {

				if ( ! tracer.captureDiffuse || ! ( compact || packed ) ) throw new Error( 'Unexpected sparse lighting' );
				const start = performance.now();
				frame = expandLighting( frame.subarray( offset ), bytes );
				offset = 0;
				timing.expandMs += performance.now() - start;

			}

		}
		if ( packed ) {

			if ( ! tracer.captureDiffuse || frame.length !== offset + bytes || target !== this.filter.graph.samples ) {

				throw new Error( 'Invalid packed OIDN frame' );

			}
			// The network already rounds the final result to binary16. Expand once
			// for the renderer and reuse these exact values for the lighting cache.
			const uploadStart = performance.now();
			const pixels = new Float32Array( new Float16Array( frame.buffer, frame.byteOffset + offset, bytes / 2 ) );
			const half = new Uint16Array( frame.buffer, frame.byteOffset + offset, bytes / 2 );
			this.pixels = {
				base: pixels.subarray( 0, bytes / 4 ), irradiance: pixels.subarray( bytes / 4 ),
				packed: { base: half.subarray( 0, bytes / 4 ), irradiance: half.subarray( bytes / 4 ) },
			};
			for ( const [ i, plane ] of planes.entries() ) {

				backend.device.queue.writeTexture( { texture: backend.get( plane ).texture }, pixels,
					{ offset: i * bytes, bytesPerRow: width * 16 }, [ width, height ] );

			}
			timing.frameUploadMs += performance.now() - uploadStart;
			return true;

		}
		if ( ( motionLighting || lightingAt !== undefined ) && tracer.captureDiffuse && frame.length === offset + bytes ) {

			if ( motionLighting ) timing.lightingBytes += bytes;

			const base = new Uint16Array( frame.buffer, frame.byteOffset + offset, width * height * 4 );
			const irradiance = new Uint16Array( frame.buffer, base.byteOffset + base.byteLength, base.length );
			return { base, irradiance };

		}
		if ( frame.length !== offset + planes.length * bytes ) throw new Error( 'Invalid WaveFront frame' );
		if ( motionLighting ) {

			// Consume the resident renderer's linear output directly. Avoid a
			// WebGPU upload followed by a second readback for the compositor.
			const floats = new Float32Array( frame.buffer, frame.byteOffset + offset, 2 * bytes / 4 );
			const half = new Uint16Array( new Float16Array( floats ).buffer );
			timing.lightingBytes += 2 * bytes;
			return { base: half.subarray( 0, bytes / 4 ), irradiance: half.subarray( bytes / 4 ) };

		}
		for ( const [ i, plane ] of planes.entries() ) {

			backend.device.queue.writeTexture( { texture: backend.get( plane ).texture }, frame,
				{ offset: offset + i * bytes, bytesPerRow: width * 16 }, [ width, height ] );

		}
		return true;

	}

	dispose() {

		this.cache.clear();
		this.worker.close();

	}

}
