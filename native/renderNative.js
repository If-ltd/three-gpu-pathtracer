import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { packScene } from '../src/webgpu/ray-query/packScene.js';

const binary = fileURLToPath( new URL( './target/debug/three-ray-query' + ( process.platform === 'win32' ? '.exe' : '' ), import.meta.url ) );

// One offline frame. Keep the binary and the packed scene layout on the same revision.
export function renderNative( scene, camera, options ) {

	const { data } = packScene( scene, camera, options );
	const size = options.width * options.height * 16;
	const { status, error, stdout, stderr } = spawnSync( binary, [], {
		input: new Uint8Array( data ),
		maxBuffer: size + 65536, // spawnSync counts diagnostics towards the same limit.
	} );
	if ( error ) throw error;
	if ( status !== 0 ) throw new Error( stderr.toString() );
	if ( stdout.length !== size ) throw new Error( 'Incomplete Ray Query frame.' );

	return new Float32Array( stdout.buffer, stdout.byteOffset, size / 4 );

}
