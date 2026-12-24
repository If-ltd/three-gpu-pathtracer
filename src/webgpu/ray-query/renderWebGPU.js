/* global GPUBufferUsage, GPUMapMode */
import { packScene, VERTEX_BYTES } from './packScene.js';

export const RAY_QUERY_FEATURE = 'chromium-experimental-ray-query';

// Requires willwaltz/webgpu-ray-tracing. The caller owns the device.
export async function renderWebGPU( device, scene, camera, options ) {

	if ( ! device.features.has( RAY_QUERY_FEATURE ) ) {

		throw new Error( 'The device must be created with ' + RAY_QUERY_FEATURE + '.' );

	}

	if ( options.denoise ) throw new Error( 'The guided filter is native only.' );
	const { params, vertices, texels } = packScene( scene, camera, options );
	const { width, height } = options;
	const response = await fetch( new URL( './path-trace.wgsl', import.meta.url ) );
	if ( ! response.ok ) throw new Error( 'Failed to load path-trace.wgsl: ' + response.status );

	const traversal = await fetch( new URL( './ray-query.wgsl', import.meta.url ) );
	if ( ! traversal.ok ) throw new Error( 'Failed to load ray-query.wgsl: ' + traversal.status );
	const code = 'enable chromium_experimental_ray_query;\n' + await response.text() + '\n' + await traversal.text();
	const module = device.createShaderModule( { code } );
	const pipeline = await device.createComputePipelineAsync( { layout: 'auto', compute: { module, entryPoint: 'main' } } );

	const resources = [];
	function keep( resource ) {

		resources.push( resource );
		return resource;

	}

	function upload( array, usage ) {

		const buffer = keep( device.createBuffer( { size: array.byteLength, usage, mappedAtCreation: true } ) );
		new Uint8Array( buffer.getMappedRange() ).set( new Uint8Array( array.buffer, array.byteOffset, array.byteLength ) );
		buffer.unmap();
		return buffer;

	}

	function submit() {

		const { STORAGE, UNIFORM, ACCELERATION_STRUCTURE_INPUT, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
		const uniform = upload( params, UNIFORM );
		const maps = upload( texels, STORAGE );
		const mesh = upload( vertices, STORAGE | ACCELERATION_STRUCTURE_INPUT );
		const size = width * height * 16;
		const frame = keep( device.createBuffer( { size, usage: STORAGE | COPY_SRC } ) );
		const readback = keep( device.createBuffer( { size, usage: COPY_DST | MAP_READ } ) );

		const vertexCount = vertices.byteLength / VERTEX_BYTES;
		const primitiveCount = vertexCount / 3;
		const opaque = 1;
		const blas = keep( device.createAccelerationStructure( {
			type: 'bottom-level',
			geometries: [ {
				type: 'triangles', flags: opaque, vertexFormat: 'float32x3',
				maxVertexCount: vertexCount, maxPrimitiveCount: primitiveCount,
			} ],
		} ) );
		const tlas = keep( device.createAccelerationStructure( { type: 'top-level', maxInstanceCount: 1 } ) );

		// Row-major identity 3x4, BLAS index 0, full visibility mask, no instance flags.
		const instance = new Float32Array( 16 );
		instance[ 0 ] = instance[ 5 ] = instance[ 10 ] = 1;
		new Uint32Array( instance.buffer )[ 13 ] = 0xff000000;
		device.queue.writeAccelerationStructureInstances( tlas, 0, [ blas ], instance );

		const group = device.createBindGroup( {
			layout: pipeline.getBindGroupLayout( 0 ),
			entries: [
				{ binding: 0, resource: tlas },
				{ binding: 1, resource: { buffer: uniform } },
				{ binding: 2, resource: { buffer: mesh } },
				{ binding: 3, resource: { buffer: frame } },
				{ binding: 4, resource: { buffer: maps } },
			],
		} );

		const encoder = device.createCommandEncoder();
		encoder.buildAccelerationStructure( {
			destination: blas,
			geometries: [ { vertexBuffer: mesh, vertexStride: VERTEX_BYTES, vertexCount, primitiveCount } ],
		} );
		encoder.buildAccelerationStructure( { destination: tlas, instanceCount: 1 } );
		for ( let i = 0; i < ( options.samples ?? 8 ); i += 4 ) {

			const pass = encoder.beginComputePass();
			pass.setPipeline( pipeline );
			pass.setBindGroup( 0, group );
			pass.dispatchWorkgroups( Math.ceil( width / 8 ), Math.ceil( height / 8 ) );
			pass.end();

		}

		encoder.copyBufferToBuffer( frame, 0, readback, 0, size );
		device.queue.submit( [ encoder.finish() ] );

		return readback;

	}

	try {

		// A rejected submission can otherwise look like a successfully mapped black frame.
		device.pushErrorScope( 'validation' );
		let readback, validation;
		try {

			readback = submit();

		} finally {

			validation = device.popErrorScope();

		}

		const error = await validation;
		if ( error ) throw new Error( error.message );
		await readback.mapAsync( GPUMapMode.READ );
		return new Float32Array( readback.getMappedRange().slice( 0 ) );

	} finally {

		for ( const resource of resources.reverse() ) resource.destroy();

	}

}
