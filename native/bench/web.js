import * as T from 'three';
import { RenderTarget, MeshBasicNodeMaterial, QuadMesh } from 'three/webgpu';
import { texture } from 'three/tsl';
import { fixture, settings, repeats } from '@bench/scene.js';
import { createProductWebGpuSession } from '@sdk/viewer/webgpu/product-webgpu-session';
import { installStudioAlgorithmKernel, createStudioAlgorithmKernel } from '@sdk/algorithms';
import wasm from '@sdk/studio-algorithms/assets/studio-worker.wasm';
import worker from '@inputs/worker.txt';
import code from '@kernels/path-trace.wgsl';
import traversal from '@kernels/software-bvh.wgsl';
import paramsA from '@inputs/simple-params.bin';
import meshA from '@inputs/simple-mesh.bin';
import mapsA from '@inputs/simple-texels.bin';
import treeA from '@inputs/simple-nodes.bin';
import paramsB from '@inputs/product-params.bin';
import meshB from '@inputs/product-mesh.bin';
import mapsB from '@inputs/product-texels.bin';
import treeB from '@inputs/product-nodes.bin';

const { width, height, samples } = settings;
const workerUrl = URL.createObjectURL( new Blob( [ worker ], { type: 'text/javascript' } ) );
installStudioAlgorithmKernel( createStudioAlgorithmKernel( new WebAssembly.Instance( new WebAssembly.Module( wasm ), {} ), { reportFailure: false } ) );

async function studio( name ) {

	const { scene, camera } = fixture( T, name );
	const session = await createProductWebGpuSession( {
		scene, camera, canvas: document.createElement( 'canvas' ), width, height,
		toneMapping: 'neutral', exposure: 1, fixedPathBudget: 65536,
		platform: { createBvhThread: () => new Worker( workerUrl ), loadStudioWorkerWasmBytes: async () => wasm },
	} );
	if ( session.pipeline.nativeBackend ) throw new Error( 'Studio must use software traversal.' );
	const target = new RenderTarget( width, height, { type: T.FloatType, depthBuffer: false } );
	const material = new MeshBasicNodeMaterial();
	material.toneMapped = false;
	const quad = new QuadMesh( material );
	const { renderer } = session;
	const steps = [];
	return {
		steps,
		async capture( index, requested = samples ) {

			if ( index ) session.updateCamera( camera );
			const snapshot = await session.renderBudgetedSnapshot( { samples: requested } );
			steps.push( { batches: snapshot.metrics.batches, min: snapshot.samples.min, max: snapshot.samples.max } );
			if ( snapshot.samples.min !== requested || snapshot.samples.max !== requested ) throw new Error( JSON.stringify( snapshot.samples ) );
			material.fragmentNode = texture( snapshot.target );
			material.needsUpdate = true;
			renderer.setRenderTarget( target );
			quad.render( renderer );
			renderer.setRenderTarget( null );
			const data = await renderer.readRenderTargetPixelsAsync( target, 0, 0, width, height );
			if ( data.length !== width * height * 4 || ! ( data instanceof Float32Array ) ) throw new Error( 'Unexpected readback format.' );
			return data.slice();

		},
		async dispose() { target.dispose(); material.dispose(); await session.dispose(); },
	};

}

async function webgpu( name ) {

	const adapter = await navigator.gpu.requestAdapter( { powerPreference: 'high-performance' } );
	const device = await adapter.requestDevice();
	device.pushErrorScope( 'validation' );
	const module = device.createShaderModule( { code: code + '\n' + traversal } );
	const pipeline = await device.createComputePipelineAsync( { layout: 'auto', compute: { module, entryPoint: 'main' } } );
	const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
	const size = width * height * 16;
	const frame = device.createBuffer( { size, usage: STORAGE | COPY_DST | COPY_SRC } );
	const staging = device.createBuffer( { size, usage: MAP_READ | COPY_DST } );
	const arrays = name === 'simple' ? [ treeA, paramsA, meshA, null, mapsA ] : [ treeB, paramsB, meshB, null, mapsB ];
	const entries = arrays.map( ( array, binding ) => {

		let buffer = frame;
		if ( array ) {

			buffer = device.createBuffer( { size: array.byteLength, usage: binding === 1 ? UNIFORM : STORAGE, mappedAtCreation: true } );
			new Uint8Array( buffer.getMappedRange() ).set( array );
			buffer.unmap();

		}
		return { binding, resource: { buffer } };

	} );
	const group = device.createBindGroup( { layout: pipeline.getBindGroupLayout( 0 ), entries } );
	const error = await device.popErrorScope();
	if ( error ) throw new Error( error.message );
	return {
		async capture() {

			const encoder = device.createCommandEncoder();
			encoder.clearBuffer( frame );
			for ( let i = 0; i < samples; i += 4 ) {

				const pass = encoder.beginComputePass();
				pass.setPipeline( pipeline );
				pass.setBindGroup( 0, group );
				pass.dispatchWorkgroups( Math.ceil( width / 8 ), Math.ceil( height / 8 ) );
				pass.end();

			}
			encoder.copyBufferToBuffer( frame, 0, staging, 0, size );
			device.queue.submit( [ encoder.finish() ] );
			await staging.mapAsync( GPUMapMode.READ );
			const data = new Float32Array( staging.getMappedRange().slice( 0 ) );
			staging.unmap();
			return data;

		},
		dispose: () => device.destroy(),
	};

}

window.benchmark = async ( name, backend ) => {

	try {

		const start = performance.now();
		const renderer = await ( backend === 'studio' ? studio( name ) : webgpu( name ) );
		const setup = performance.now() - start;
		const times = [];
		let pixels;
		try {

			for ( let i = 0; i <= repeats; i ++ ) {

				const t = performance.now();
				pixels = await renderer.capture( i );
				times.push( performance.now() - t );
				if ( ! pixels.every( Number.isFinite ) || ! pixels.some( value => value > 0 ) ) throw new Error( 'Invalid rendering' );

			}

			const steps = renderer.steps?.slice();
			const reference = backend === 'studio' ? await renderer.capture( 1, 256 ) : null;
			return { name, backend, setup, cold: times.shift(), times, settings, steps, pixels: pixels.buffer, reference: reference?.buffer };

		} finally {

			await renderer.dispose();

		}

	} catch ( error ) {

		return { error: error.message + '\n' + error.stack };

	}

};
