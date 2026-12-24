import { writeFileSync } from 'node:fs';
import { BoxGeometry, Color, Mesh, MeshStandardMaterial, PerspectiveCamera, RectAreaLight, Scene, SphereGeometry, SRGBColorSpace } from 'three';
import { PNG } from 'pngjs';
import { renderNative } from './renderNative.js';

const width = 640;
const height = 480;
const scene = new Scene();
const camera = new PerspectiveCamera( 38, width / height, 0.01, 100 );
camera.position.set( 0, 1.7, 5.7 );
camera.lookAt( 0, 1.22, 0 );
scene.background = new Color( 0.12, 0.14, 0.2 );

function add( geometry, x, y, z, color, metalness = 0, roughness = 0.8 ) {

	const mesh = new Mesh( geometry, new MeshStandardMaterial( { color, metalness, roughness } ) );
	mesh.position.set( x, y, z );
	scene.add( mesh );

}

const white = 0xe0dfdb;
add( new BoxGeometry( 5, 0.1, 6 ), 0, - 0.05, 0, white );
add( new BoxGeometry( 5, 4, 0.1 ), 0, 2, - 2.3, white );
add( new BoxGeometry( 0.1, 4, 6 ), - 2.5, 2, 0, 0xca4932 );
add( new BoxGeometry( 0.1, 4, 6 ), 2.5, 2, 0, 0x278785 );
add( new BoxGeometry( 5, 0.1, 6 ), 0, 4, 0, white );
add( new SphereGeometry( 0.92, 96, 48 ), - 1, 0.92, - 0.45, 0xf3f6ff, 1, 0.16 );
add( new SphereGeometry( 0.78, 96, 48 ), 0.97, 0.78, - 0.6, white );
add( new SphereGeometry( 0.46, 64, 32 ), 0.24, 0.46, 0.92, 0xf09a65, 1, 0.35 );

const light = new RectAreaLight( 0xfff9ef, 10, 2.4, 1.65 );
light.position.set( - 0.45, 3.85, 0.55 );
light.lookAt( - 0.45, 0, 0.55 );
scene.add( light );

const pixels = renderNative( scene, camera, { width, height, samples: 128, bounces: 4 } );
const png = new PNG( { width, height } );
const color = new Color();
for ( let i = 0; i < pixels.length; i += 4 ) {

	color.fromArray( pixels, i );
	const hex = color.getHex( SRGBColorSpace );
	png.data.writeUInt32BE( hex * 256 + 255, i );

}

writeFileSync( 'ray-query.png', PNG.sync.write( png ) );
