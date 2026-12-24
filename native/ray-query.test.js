import assert from 'node:assert/strict';
import test from 'node:test';
import { BoxGeometry, Color, Mesh, MeshStandardMaterial, PerspectiveCamera, PlaneGeometry, RectAreaLight, Scene } from 'three';
import { renderWebGPU } from '../src/webgpu/ray-query/renderWebGPU.js';
import { renderNative } from './renderNative.js';

const camera = new PerspectiveCamera( 24, 1, 0.01, 100 );
camera.position.z = 4;
const options = { width: 17, height: 17, samples: 32, bounces: 1 };

function center( scene, bounces = 1 ) {

	const rgba = renderNative( scene, camera, { ...options, bounces } );
	assert.ok( rgba.every( Number.isFinite ) );
	assert.equal( rgba.at( - 1 ), 1 ); // partial workgroup at bottom right
	const offset = ( options.width * options.height - 1 ) * 2;
	return rgba.slice( offset, offset + 3 );

}

test( 'only geometry between the surface and the light casts a shadow', () => {

	const scene = new Scene();
	const surface = new Mesh( new PlaneGeometry( 5, 5 ), new MeshStandardMaterial() );
	const light = new RectAreaLight( 0xffffff, 40, 0.5, 0.5 );
	light.position.set( 2, 0, 2 );
	light.lookAt( 0, 0, 0 );
	const blocker = new Mesh( new BoxGeometry( 0.7, 0.7, 0.7 ), new MeshStandardMaterial() );
	blocker.position.set( 3, 0, 3 );
	scene.add( surface, light, blocker );
	assert.ok( center( scene )[ 0 ] > 0.1 );

	blocker.position.set( 1, 0, 1 );
	assert.equal( center( scene )[ 0 ], 0 );

} );

test( 'the second bounce sees an off-camera emitter reflected in a tilted metal plane', () => {

	const scene = new Scene();
	const mirror = new Mesh( new PlaneGeometry( 4, 4 ), new MeshStandardMaterial( { metalness: 1, roughness: 0.08 } ) );
	mirror.rotation.y = Math.PI / 4;
	const emitter = new Mesh( new PlaneGeometry( 2, 2 ).toNonIndexed(), new MeshStandardMaterial( {
		emissive: new Color( 2, 0, 0 ),
	} ) );
	emitter.position.x = 2;
	emitter.rotation.y = - Math.PI / 2;
	scene.add( mirror, emitter );
	assert.equal( center( scene, 1 )[ 0 ], 0 );
	const [ red, green, blue ] = center( scene, 2 );
	assert.ok( red > 1.8 && green === 0 && blue === 0 );

} );

test( 'a device without the Chromium extension fails before touching GPU resources', async () => {

	await assert.rejects( renderWebGPU( { features: new Set() } ), /chromium-experimental-ray-query/ );

} );

test( 'resident software renderer resets accumulation and retains the scene between camera changes', async () => {

	const { openNativeRenderer } = await import( './renderNative.js' );
	const scene = new Scene();
	scene.background = new Color( .1, .3, .5 );
	scene.add( new Mesh( new BoxGeometry(), new MeshStandardMaterial( { emissive: new Color( 1, 0, 0 ) } ) ) );
	const renderer = await openNativeRenderer( scene, camera, { ...options, backend: 'bvh', samples: 5 } );
	try {

		assert.equal( renderer.backend, 'bvh' );
		const a = await renderer.render();
		const view = camera.clone();
		view.position.x = 5;
		const b = await renderer.render( { view } );
		assert.ok( a[ 576 ] >= 1 );
		assert.ok( Math.abs( b[ 576 ] - .1 ) < 1e-5 );
		assert.deepEqual( await renderer.render(), a );
		await assert.rejects( renderer.render( { samples: 0 } ), /Invalid samples/ );

	} finally {

		renderer.close();

	}
	await assert.rejects( renderer.render(), /closed/ );

} );

test( 'opaque texture, HDR, multi-dispatch remainder and guide filter agree on supported backends', async t => {

	const { fixture } = await import( './bench/scene.js' );
	const { openNativeRenderer } = await import( './renderNative.js' );
	const { scene, camera: view } = fixture( await import( 'three' ), 'product' );
	const config = { width: 47, height: 47, samples: 7, bounces: 5 };
	const renderer = await openNativeRenderer( scene, view, config );
	try {

		const actual = await renderer.render();
		const reference = renderNative( scene, view, { ...config, backend: 'bvh' } );
		assert.ok( actual.every( Number.isFinite ) && reference.every( Number.isFinite ) );
		const error = actual.reduce( ( sum, value, i ) => sum + Math.abs( reference[ i ] - value ), 0 );
		assert.ok( error / actual.length < .01 );
		assert.ok( reference.every( ( v, i ) => i % 4 !== 3 || v === 1 ) );
		const filtered = renderNative( scene, view, { ...config, backend: 'bvh', denoise: true } );
		assert.ok( filtered.every( Number.isFinite ) );
		assert.notDeepEqual( filtered, reference );
		t.diagnostic( 'Automatic selection: ' + renderer.backend );

	} finally {

		renderer.close();

	}

} );

test( 'transparent backgrounds retain coverage across dispatches and filtering', () => {

	const scene = new Scene();
	scene.add( new Mesh( new BoxGeometry(), new MeshStandardMaterial() ) );
	for ( const denoise of [ false, true ] ) {

		const rgba = renderNative( scene, camera, { ...options, samples: 9, denoise } );
		assert.equal( rgba[ 3 ], 0 );
		assert.equal( rgba[ 4 * 144 + 3 ], 1 );
		assert.ok( rgba.some( ( value, i ) => i % 4 === 3 && value > 0 && value < 1 ) );

	}

} );
