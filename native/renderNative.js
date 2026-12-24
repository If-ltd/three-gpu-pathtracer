import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { packScene, PARAM_BYTES } from '../src/webgpu/ray-query/packScene.js';

export const binary = fileURLToPath( new URL( './target/release/three-ray-query' + ( process.platform === 'win32' ? '.exe' : '' ), import.meta.url ) );

function selectBackend( { backend = 'auto' } ) {

	if ( ! [ 'auto', 'ray-query', 'bvh' ].includes( backend ) ) throw new Error( 'Unknown native backend.' );
	return backend;

}

// Single image convenience API for offline Node tools.
export function renderNative( scene, camera, options ) {

	const { data } = packScene( scene, camera, options );
	const size = options.width * options.height * 16;
	const { status, error, stdout, stderr } = spawnSync( binary, [ selectBackend( options ) ], {
		input: new Uint8Array( data ),
		maxBuffer: size + 65536,
	} );
	if ( error ) throw error;
	if ( status !== 0 ) throw new Error( stderr.toString() );
	if ( stdout.length !== size ) throw new Error( 'Incomplete native frame.' );
	return new Float32Array( stdout.buffer, stdout.byteOffset, size / 4 );

}

// One immutable scene and resolution. Only camera uniforms cross the pipe per view.
export async function openNativeRenderer( scene, camera, options ) {

	const { data, params } = packScene( scene, camera, options );
	const size = options.width * options.height * 16;
	const child = spawn( binary, [ selectBackend( options ), '--session' ], { windowsHide: true } );
	const chunks = child.stdout[ Symbol.asyncIterator ]();
	let busy = false;
	let closed = false;
	let diagnostic = '';
	child.stderr.on( 'data', chunk => diagnostic = ( diagnostic + chunk ).slice( - 4096 ) );
	child.on( 'error', error => child.stdout.destroy( error ) );
	child.stdin.on( 'error', error => child.stdout.destroy( error ) );

	function close() {

		if ( closed ) return;
		closed = true;
		child.stdin.destroy();
		child.kill();

	}

	async function exchange( input, length ) {

		const out = new Uint8Array( length );
		child.stdin.write( input );
		for ( let n = 0; n < length; ) {

			const { value, done } = await chunks.next();
			if ( done ) throw new Error( diagnostic || 'Native renderer stopped.' );
			out.set( value, n );
			n += value.length;

		}

		return out;

	}

	try {

		const [ code ] = await exchange( new Uint8Array( data ), 1 );
		if ( code !== 1 && code !== 2 ) throw new Error( 'Unknown renderer.' );
		const uniforms = params.slice();
		const words = new Uint32Array( uniforms.buffer );

		return {
			backend: code === 1 ? 'bvh' : 'ray-query',
			get adapter() { return diagnostic.trim(); },
			close,
			async render( { view = camera, samples = options.samples ?? 8, seed = options.seed ?? 0 } = {} ) {

				if ( busy || closed ) throw new Error( 'Renderer busy or closed.' );
				if ( ! view.isPerspectiveCamera || view.bokehSize > 0 ) throw new Error( 'Expected pinhole perspective camera.' );
				if ( ! Number.isInteger( seed ) || seed < 0 || seed > 0xffffffff ) throw new RangeError( 'Invalid seed.' );
				if ( ! Number.isInteger( samples ) || samples < 1 || samples > 4096 ) throw new RangeError( 'Invalid samples.' );
				view.updateWorldMatrix( true, false );
				view.matrixWorld.toArray( uniforms, 4 );
				view.projectionMatrixInverse.toArray( uniforms, 20 );
				words[ 2 ] = samples;
				words[ 62 ] = seed;
				busy = true;
				try {

					const result = await exchange( new Uint8Array( uniforms.buffer, 0, PARAM_BYTES ), size );
					return new Float32Array( result.buffer );

				} catch ( error ) {

					close();
					throw error;

				} finally {

					busy = false;

				}

			},
		};

	} catch ( error ) {

		close();
		throw error;

	}

}
