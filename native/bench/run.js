import { mkdirSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { join } from 'node:path';
import * as T from 'three';
import { packScene } from '../../src/webgpu/ray-query/packScene.js';
import { binary, openNativeRenderer } from '../renderNative.js';
import { fixture, settings, repeats } from './scene.js';

const dir = process.argv[ 2 ] ?? 'native/target/bench';
mkdirSync( dir, { recursive: true } );
for ( const name of [ 'simple', 'product' ] ) {

	const { scene, camera } = fixture( T, name );
	const { data, params, vertices, texels } = packScene( scene, camera, settings );
	const prebuilt = spawnSync( binary, [ 'pack-bvh' ], { input: new Uint8Array( data ), maxBuffer: data.byteLength * 2 } );
	if ( prebuilt.status !== 0 ) throw new Error( prebuilt.stderr.toString() );
	for ( const [ key, bytes ] of Object.entries( { params, texels, mesh: prebuilt.stdout.subarray( 0, vertices.byteLength ), nodes: prebuilt.stdout.subarray( vertices.byteLength ) } ) ) {

		writeFileSync( join( dir, name + '-' + key + '.bin' ), bytes );

	}

	const variants = [ { suffix: '', samples: settings.samples }, { suffix: '-96', samples: 96 }, { suffix: '-filtered', samples: settings.samples, denoise: true } ];
	for ( const { suffix, samples, denoise = false } of variants ) {

		for ( const backend of [ 'bvh', 'ray-query' ] ) {

			const id = name + '-' + backend + suffix;
			const config = { ...settings, samples, denoise };
			const start = performance.now();
			const renderer = await openNativeRenderer( scene, camera, { ...config, backend } );
			try {

				const setup = performance.now() - start;
				const times = [];
				for ( let i = 0; i <= repeats; i ++ ) {

					const t = performance.now();
					const pixels = await renderer.render();
					times.push( performance.now() - t );
					if ( ! pixels.every( Number.isFinite ) ) throw new Error( 'Invalid pixels' );
					if ( i === repeats ) writeFileSync( join( dir, id + '.f32' ), pixels );

				}

				const result = { name, backend: renderer.backend, adapter: renderer.adapter, settings: config, setup, cold: times.shift(), times };
				console.log( id, times );
				writeFileSync( join( dir, id + '.json' ), JSON.stringify( result ) );
				if ( backend === 'bvh' && ! suffix ) {

					// Independent high-sample reference, disjoint seeds.
					const reference = await renderer.render( { samples: 256, seed: 10000 } );
					writeFileSync( join( dir, name + '-reference.f32' ), reference );

				}

			} finally {

				renderer.close();

			}

		}

	}

}
