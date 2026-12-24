import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import { binary } from './renderNative.js';

for ( const backend of [ 'bvh', 'auto' ] ) {

	test( backend + ' returns all layers and respects both finite and unbounded rays', () => {

		const scene = new Float32Array( 1 + 12 * 9 );
		const words = new Uint32Array( scene.buffer );
		words[ 0 ] = 9;
		for ( let i = 0; i < 9; i ++ ) {

			const z = i - 4;
			scene.set( [ - 1, - 1, z, 0, 1, - 1, z, 0, 0, 1, z, 0 ], 1 + i * 12 );
			words[ 4 + i * 12 ] = i;
			words[ 8 + i * 12 ] = i + 20;

		}
		const batch = new Float32Array( 4 + 3 * 8 );
		new Uint32Array( batch.buffer )[ 0 ] = 3;
		batch.set( [ 0, 0, 5, 0, 0, 0, - 1, 0 ], 4 );
		batch.set( [ 0, 0, 5, 0, 0, 0, - 1, 1.5 ], 12 );
		batch.set( [ 2, 0, 5, 0, 0, 0, - 1, 10 ], 20 );
		const input = Buffer.concat( [ scene, batch, batch ].map( array => Buffer.from( array.buffer ) ) );
		const { stdout, stderr, status } = spawnSync( binary, [ backend, '--candidates' ], { input } );
		assert.equal( status, 0, stderr.toString() );
		assert.ok( stdout[ 0 ] === 1 || ( backend === 'auto' && stdout[ 0 ] === 2 ) );
		let offset = 1;
		for ( let n = 0; n < 2; n ++ ) {

			const read = i => stdout.readUInt32LE( offset + 4 * i );
			assert.equal( read( 0 ), 30 );
			const list = i => {

				const ids = [];
				for ( let link = read( i + 2 ); link; link = read( link + 2 ) ) {

					assert.ok( ids.length < 9 );
					const id = read( link + 3 );
					assert.equal( read( link + 4 ), id + 20 );
					ids.push( id );

				}
				return ids.sort();

			};
			assert.deepEqual( list( 0 ), [ 0, 1, 2, 3, 4, 5, 6, 7, 8 ] );
			assert.deepEqual( list( 1 ), [ 8 ] );
			assert.deepEqual( list( 2 ), [] );
			offset += 4 * ( 5 + read( 0 ) );

		}
		assert.equal( offset, stdout.length );

	} );

}
