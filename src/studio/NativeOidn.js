// Record oidn-web's actual FP32 dispatches, including Rust-selected shaders,
// packed weights, tile uniforms and activation aliases. No inference is submitted
// on the renderer device. The worker binds each HDR plane at slot zero.
const reduce = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba32float, write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= textureDimensions(dst))) { return; }
    let p = 2u * id.xy;
    let q = min(p + 1u, textureDimensions(src) - 1u);
    textureStore(dst,id.xy,0.25 * (textureLoad(src,p,0) + textureLoad(src,q,0)
        + textureLoad(src,vec2u(p.x,q.y),0) + textureLoad(src,vec2u(q.x,p.y),0)));
}`;

function outputShader( preview, packed ) {

	// Match OIDNDenoiser's rgba16float output. Only the transient preview
	// resamples RGB; its silhouette uses the full resolution path alpha.
	return /* wgsl */`
@group(0) @binding(0) var raw: texture_2d<f32>;
@group(0) @binding(1) var<storage,read> image: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> dst: array<${ packed ? 'vec2u' : 'vec4f' }>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(raw);
    if (any(id.xy >= size)) { return; }
    let i = id.y * size.x + id.x;
    ${ preview ? `
    let dims = (size + 1u) / 2u;
    let uv = clamp(vec2f(id.xy) * 0.5 - 0.25, vec2f(0.0), vec2f(dims - 1u));
    let f = fract(uv);
    let p = vec2u(uv);
    let q = min(p + 1u, dims - 1u);
    let a = mix(image[p.y*dims.x+p.x], image[p.y*dims.x+q.x], f.x);
    let b = mix(image[q.y*dims.x+p.x], image[q.y*dims.x+q.x], f.x);
    let color = vec4f(mix(a,b,f.y).rgb,textureLoad(raw,id.xy,0).a);
    ` : `
    let color = image[i];` }
    ${ packed ? `dst[i] = vec2u(pack2x16float(color.xy),pack2x16float(color.zw));` : `
    dst[i] = vec4f(unpack2x16float(pack2x16float(color.xy)),unpack2x16float(pack2x16float(color.zw)));` }
}`;

}

// The preview completes before the final pass starts. They have separate
// tile uniforms but may share scratch buffers. Keep each pass's internal
// aliases intact and never alias an input, weight, uniform or frame output.
function shareScratch( resources, commands, uploads, early, final ) {

	const scratch = range => {

		const ids = new Set();
		for ( const cmd of commands.slice( range.start, range.end ) ) {

			for ( const id of cmd.groups.flat() ) if ( id >= 3 ) ids.add( id );

		}
		return ids;

	};
	const initialized = new Set( uploads.map( entry => entry.descriptor ) );
	const small = scratch( early ), full = scratch( final );
	const size = id => resources[ id - 3 ].size;
	const candidates = ids => [ ...ids ].filter( id => {

		const resource = resources[ id - 3 ];
		return resource.kind === 'storage' && ! initialized.has( resource ) && id !== early.output && id !== final.output &&
			! ( small.has( id ) && full.has( id ) );

	} ).sort( ( a, b ) => size( b ) - size( a ) );
	const available = candidates( full );
	const aliases = new Map();
	for ( const id of candidates( small ) ) {

		const match = available.findLastIndex( other => size( other ) >= size( id ) );
		if ( match !== - 1 ) aliases.set( id, available.splice( match, 1 )[ 0 ] );

	}
	const ids = new Map();
	const packed = resources.filter( ( entry, i ) => ! aliases.has( i + 3 ) );
	let next = 3;
	for ( let i = 3; i < resources.length + 3; i ++ ) if ( ! aliases.has( i ) ) ids.set( i, next ++ );
	const remap = id => id < 3 ? id : ids.get( aliases.get( id ) ?? id );
	for ( const cmd of commands ) cmd.groups = cmd.groups.map( group => group.map( remap ) );
	early.output = remap( early.output );
	final.output = remap( final.output );
	return packed;

}

export async function recordOidn( device, textures, createNetwork, preview ) {

	const resources = [], programs = [], commands = [], uploads = [];
	const add = ( descriptor, data ) => {

		if ( data ) uploads.push( { descriptor, data } );
		return resources.push( descriptor ) + 2; // 0 = HDR, 1 = albedo, 2 = normals

	};
	const program = code => {

		const index = programs.indexOf( code );
		return index === - 1 ? programs.push( code ) - 1 : index;

	};
	const grid = ( w, h ) => [ Math.ceil( w / 8 ), Math.ceil( h / 8 ), 1 ];
	const spatial = new Map();
	const pipeline = ( { compute } ) => ( { id: program( compute.module.code ), spatial: spatial.get( compute.module.code ), getBindGroupLayout: i => i } );
	const encoder = {
		beginComputePass() {

			let current;
			const groups = [];
			return {
				setPipeline( p ) { current = p; },
				setBindGroup( index, bindings ) { groups[ index ] = bindings; },
				dispatchWorkgroups( x, y, z = 1 ) {

					// Studio's spatial kernel assigns four pixels and one output
					// block group per lane. Apple groups two blocks per lane.
					if ( current.spatial ) {

						const [ width, height ] = groups[ 0 ].at( - 1 ).dimensions();
						// One Metal SIMD group covers 16 pixels and 32 channels.
						const { blocks, lanes, matrixGroups } = current.spatial;
						x = matrixGroups ? Math.ceil( width / 16 ) : Math.ceil( Math.ceil( width / 4 ) * blocks / lanes );
						y = height;
						z = matrixGroups ?? 1;

					}
					commands.push( { program: current.id, grid: [ x, y, z ],
						groups: groups.map( group => group.map( b => b.id() ) ) } );

				},
				end() {},
			};

		},
		finish() {},
	};
	const recorder = {
		adapterInfo: device.adapterInfo, limits: device.limits, features: device.features,
		queue: {
			submit() {},
			async onSubmittedWorkDone() {},
			writeBuffer( buffer, offset, bytes ) {

				if ( offset !== 0 || bytes.byteLength !== buffer.size ) throw new Error( 'Partial OIDN uniform write' );
				buffer.write( new Uint8Array( bytes.buffer, bytes.byteOffset, bytes.byteLength ).slice() );

			},
		},
		createBuffer( { size, usage, mappedAtCreation } ) {

			const kind = usage & GPUBufferUsage.UNIFORM ? 'uniform' : 'storage';
			const mapped = mappedAtCreation ? new ArrayBuffer( size ) : null;
			let id, data;
			return {
				size, usage, getMappedRange: () => mapped,
				unmap() { data = new Uint8Array( mapped ); },
				// Each dispatch must see its own immutable tile parameters.
				write( bytes ) { data = bytes; id = undefined; },
				dimensions() { return new Uint32Array( data.buffer, data.byteOffset, 2 ); },
				id() { return id ??= add( { kind, size }, data ); },
				destroy() {},
			};

		},
		createBindGroup( { entries } ) {

			const group = [];
			for ( const { binding, resource } of entries ) group[ binding ] = resource.buffer ?? resource;
			return group;

		},
		createCommandEncoder: () => encoder,
		createShaderModule: descriptor => descriptor,
		createComputePipeline: pipeline,
		createComputePipelineAsync: async descriptor => pipeline( descriptor ),
	};
	// Both preparations have to retire before the owner can release its renderer.
	const [ inputs, model ] = await Promise.allSettled( [
		textures, createNetwork( recorder, ( code, blocks, lanes, matrixGroups ) => spatial.set( code, { blocks, lanes, matrixGroups } ) ),
	] );
	if ( model.status === 'rejected' ) throw model.reason;
	const network = model.value;
	if ( inputs.status === 'rejected' ) {

		network.dispose();
		throw inputs.reason;

	}
	const guide = inputs.value[ 0 ];
	const { width, height } = guide;
	async function record( small ) {

		const w = small ? Math.ceil( width / 2 ) : width;
		const h = small ? Math.ceil( height / 2 ) : height;
		const start = commands.length;
		function input( id ) {

			if ( small ) {

				const dst = add( { kind: 'texture', format: 'rgba32float', width: w, height: h, layers: 1,
					levels: 1, dimension: '2d', array: false, storage: true } );
				commands.push( { program: program( reduce ), groups: [ [ id, dst ] ], grid: grid( w, h ) } );
				id = dst;

			}
			// oidn-web selects its texture pipeline via instanceof GPUTexture.
			const data = new Proxy( guide, { get( target, key ) {

				if ( key === 'createView' ) return () => ( { id: () => id } );
				return Reflect.get( target, key, target );

			} } );
			return { data, width: w, height: h };

		}
		const result = await new Promise( ( resolve, reject ) => network.tileExecute( {
			color: input( 0 ), albedo: input( 1 ), normal: input( 2 ), hdr: true,
			denoiseAlpha: false, wholeImage: false, scheduling: 'event-loop',
			done: resolve, error: reject,
		} ) );
		const output = add( { kind: 'storage', size: width * height * ( preview ? 8 : 16 ) } );
		commands.push( { program: program( outputShader( small, preview ) ), groups: [ [ 0, result.data.id(), output ] ], grid: grid( width, height ) } );
		return { start, end: commands.length, output };

	}
	try {

		const early = preview ? await record( true ) : undefined;
		const final = await record( false );
		const packed = early ? shareScratch( resources, commands, uploads, early, final ) : resources;
		return { graph: { packed: preview, resources: packed, programs, commands, early, final }, uploads };

	} finally {

		network.dispose();

	}

}
