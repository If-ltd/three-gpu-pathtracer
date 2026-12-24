// Optional control against a sibling Moda Studio checkout. Build offline
// fixtures with Studio's exact Three.js, WASM worker and path tracer.
const fs = require( 'node:fs' );
const path = require( 'node:path' );
const studio = path.resolve( process.argv[ 2 ] || '../moda-studio' );
const dir = path.resolve( process.argv[ 3 ] || 'native/target/bench' );
const esbuild = require( path.join( studio, 'node_modules/esbuild' ) );
const sdk = path.join( studio, 'packages/sdk/src' );
const common = {
	bundle: true, platform: 'browser', logLevel: 'error',
	loader: { '.wasm': 'binary', '.wgsl': 'text', '.bin': 'binary', '.txt': 'text' },
	absWorkingDir: studio,
	alias: { '@sdk': sdk, '@inputs': dir },
};
esbuild.buildSync( { ...common, entryPoints: [ path.join( sdk, 'viewer/webgpu/product-bvh.worker.ts' ) ], outfile: path.join( dir, 'worker.txt' ) } );
esbuild.buildSync( { ...common,
	stdin: { contents: fs.readFileSync( path.join( __dirname, 'web.js' ), 'utf8' ), resolveDir: studio, loader: 'js' },
	alias: { ...common.alias, '@bench': __dirname, '@kernels': path.resolve( __dirname, '../../src/webgpu/ray-query' ) },
	outfile: path.join( dir, 'renderer.js' ),
} );
fs.writeFileSync( path.join( dir, 'index.html' ), '<!doctype html><meta charset="utf-8"><script defer src="renderer.js"></script>' );
