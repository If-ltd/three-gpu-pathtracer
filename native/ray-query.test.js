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
