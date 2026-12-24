import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { PNG } from 'pngjs';
import { settings } from './scene.js';

const dir = process.argv[ 2 ] ?? 'native/target/bench';
const { width, height } = settings;
const n = width * height * 3;
function read( name ) {

	const bytes = readFileSync( join( dir, name + '.f32' ) );
	const data = new Float32Array( bytes.buffer, bytes.byteOffset, bytes.byteLength / 4 );
	if ( data.length !== width * height * 4 || ! data.every( Number.isFinite ) ) throw new Error( 'Invalid frame ' + name );
	const rgb = new Float32Array( n );
	const image = new PNG( { width, height } );
	for ( let i = 0; i < width * height; i ++ ) {

		for ( let c = 0; c < 3; c ++ ) {

			const v = Math.max( 0, data[ 4 * i + c ] );
			const t = v / ( 1 + v );
			const display = t <= .0031308 ? 12.92 * t : 1.055 * Math.pow( t, 1 / 2.4 ) - .055;
			rgb[ i * 3 + c ] = display;
			image.data[ i * 4 + c ] = Math.round( 255 * display );

		}
		image.data[ i * 4 + 3 ] = 255;

	}
	writeFileSync( join( dir, name + '.png' ), PNG.sync.write( image ) );
	return rgb;

}

function compare( a, b ) {

	let absolute = 0, square = 0;
	for ( let i = 0; i < n; i ++ ) {

		const d = a[ i ] - b[ i ];
		absolute += Math.abs( d );
		square += d * d;

	}
	return { mae255: absolute / n * 255, psnr: square === 0 ? 'identical' : - 10 * Math.log10( square / n ) };

}

const results = [];
for ( const name of [ 'simple', 'product' ] ) {

	const reference = read( name + '-reference' );
	const studio = read( name + '-studio-reference' );
	const bvh = read( name + '-bvh' );
	for ( const backend of [ 'studio', 'webgpu', 'bvh', 'ray-query', 'bvh-96', 'ray-query-96', 'bvh-filtered', 'ray-query-filtered' ] ) {

		const id = name + '-' + backend;
		const metrics = JSON.parse( readFileSync( join( dir, id + '.json' ) ) );
		const frame = read( id );
		const sorted = [ ...metrics.times ].sort( ( a, b ) => a - b );
		const median = sorted[ Math.floor( sorted.length / 2 ) ];
		const item = { ...metrics, id, median, studioReference: compare( frame, studio ), reference: compare( frame, reference ), nativeBvh: compare( frame, bvh ) };
		results.push( item );
		console.log( id, median.toFixed( 2 ), item.reference, item.nativeBvh );

	}
}
writeFileSync( join( dir, 'results.json' ), JSON.stringify( results, null, 2 ) );
