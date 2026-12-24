// The host supplies its own Three.js namespace so Studio keeps its pinned version.
export function fixture( T, detail ) {

	const scene = new T.Scene();
	const camera = new T.PerspectiveCamera( 32, 1, .01, 50 );
	camera.position.set( 2.35, 2.62, 5.65 );
	camera.lookAt( 0, .78, 0 );
	scene.background = new T.Color( .26, .33, .43 );
	const env = new Float32Array( 128 * 64 * 4 );
	for ( let y = 0; y < 64; y ++ ) {

		for ( let x = 0; x < 128; x ++ ) {

			const fill = .16 + .19 * y / 64 + 1.8 * Math.exp( - ( ( x - 75 ) ** 2 + ( y - 45 ) ** 2 ) / 50 );
			env.set( [ fill * .82, fill * .93, fill, 1 ], ( y * 128 + x ) * 4 );

		}

	}
	scene.environment = new T.DataTexture( env, 128, 64, T.RGBAFormat, T.FloatType );
	scene.environment.mapping = T.EquirectangularReflectionMapping;
	scene.environment.needsUpdate = true;
	const lamp = new T.RectAreaLight( 0xfff4e6, 7, 3, 2 );
	lamp.position.set( - 2.3, 4.1, 2.3 );
	lamp.lookAt( 0, .65, 0 );
	scene.add( lamp );
	function mesh( geometry, x, y, z, color, roughness, metalness = 0, map = null ) {

		const item = new T.Mesh( geometry, new T.MeshStandardMaterial( { color, roughness, metalness, map, side: T.DoubleSide } ) );
		item.position.set( x, y, z );
		scene.add( item );
		return item;

	}
	mesh( new T.BoxGeometry( 24, .2, 24 ), 0, - .1, 0, 0xc3c9cd, .58 );
	mesh( new T.BoxGeometry( 24, 12, .25 ), 0, 5.9, - 3, 0x99b1be, .85 );
	const n = detail === 'product' ? 128 : 32;
	if ( detail === 'product' ) {

		// A glazed cup with a printed landscape, a recessed interior and curved handle.
		const rgb = new Uint8Array( 512 * 256 * 4 );
		for ( let y = 0; y < 256; y ++ ) {

			for ( let x = 0; x < 512; x ++ ) {

				const u = x / 512, v = y / 256;
				let color = 0xffefd6;
				if ( ( u - .93 ) ** 2 * 9 + ( v - .32 ) ** 2 < .0045 ) color = 0xe3683f;
				if ( v < .26 + .043 * Math.sin( u * 6 * Math.PI + .8 ) ) color = 0xe6ac64;
				if ( v < .22 + .035 * Math.cos( u * 10 * Math.PI ) ) color = 0x488889;
				if ( v < .17 + .026 * Math.sin( u * 12 * Math.PI + 1 ) ) color = 0x114658;
				if ( v < .105 || ( v > .435 && v < .47 ) ) color = 0x0a3545;
				if ( v > .47 ) color = 0xffefd6;
				rgb.set( [ color >> 16, color >> 8 & 255, color & 255, 255 ], ( y * 512 + x ) * 4 );

			}

		}
		const map = new T.DataTexture( rgb, 512, 256 );
		map.colorSpace = T.SRGBColorSpace;
		map.minFilter = map.magFilter = T.LinearFilter;
		map.needsUpdate = true;
		const profile = [ [ 0, 0 ], [ .57, 0 ], [ .64, .03 ], [ .68, .08 ], [ .7, .17 ], [ .72, .45 ], [ .74, .75 ], [ .76, 1.12 ], [ .78, 1.49 ], [ .78, 1.54 ], [ .77, 1.56 ], [ .74, 1.57 ], [ .71, 1.56 ], [ .7, 1.52 ], [ .67, 1.1 ], [ .65, .75 ], [ .62, .45 ], [ .59, .23 ], [ .55, .19 ], [ .45, .16 ], [ 0, .16 ] ];
		const cup = mesh( new T.LatheGeometry( profile.map( p => new T.Vector2( ...p ) ), n ), - .35, 0, 0, 0xffffff, .27, 0, map );
		cup.rotation.y = .85;
		const handle = mesh( new T.TorusGeometry( .43, .092, 32, n ), .43, .85, 0, 0xffefd6, .27 );
		handle.scale.y = 1.14;
		mesh( new T.SphereGeometry( .39, n, n / 2 ), .98, .39, .75, 0xf0a364, .21, .94 );
		const ring = mesh( new T.TorusKnotGeometry( .43, .135, 480, 64 ), - 1.72, .66, - .85, 0x478682, .37, .45 );
		ring.rotation.z = .6;

	} else {

		mesh( new T.BoxGeometry( 1.25, 1.6, 1.15 ), - .52, .8, 0, 0x2c7583, .41 ).rotation.y = -.2;
		mesh( new T.SphereGeometry( .62, n, n / 2 ), .72, .62, .2, 0xf0a364, .21, .94 );

	}
	return { scene, camera };

}

export const settings = { width: 256, height: 256, samples: 16, bounces: 15, seed: 17 };
export const repeats = 5;
