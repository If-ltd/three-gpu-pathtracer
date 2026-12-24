import { BackSide, ClampToEdgeWrapping, RGBAFormat, FloatType, HalfFloatType, DataUtils, SRGBColorSpace, UnsignedByteType, Vector2, Vector3 } from 'three';
import { convertToStaticGeometry } from '../../core/utils/convertToStaticGeometry.js';

export const VERTEX_BYTES = 80;
export const PARAM_BYTES = 256;

export class UnsupportedSceneError extends Error {}

function writeLight( params, light ) {

	if ( light?.visible ) {

		new Vector3().setFromMatrixPosition( light.matrixWorld ).toArray( params, 40 );
		new Vector3().setFromMatrixColumn( light.matrixWorld, 0 ).normalize().multiplyScalar( light.width ).toArray( params, 44 );
		new Vector3().setFromMatrixColumn( light.matrixWorld, 1 ).normalize().multiplyScalar( light.height ).toArray( params, 48 );
		light.color.clone().multiplyScalar( light.intensity ).toArray( params, 52 );

	} else {

		params.fill( 0, 40, 56 );

	}

}

// Refresh only the uniform block when the camera or its attached light moves.
export function updateView( scene, camera, params, samples ) {

	if ( ! camera.isPerspectiveCamera || camera.bokehSize > 0 ) throw new UnsupportedSceneError( 'Expected a pinhole camera.' );
	camera.updateWorldMatrix( true, false );
	camera.matrixWorld.toArray( params, 4 );
	camera.projectionMatrixInverse.toArray( params, 20 );
	new Uint32Array( params.buffer, params.byteOffset, 4 )[ 2 ] = samples;
	let light = null;
	scene.traverseVisible( object => {

		if ( ! object.isLight || ! object.layers.test( camera.layers ) ) return;
		if ( ! object.isRectAreaLight || light ) throw new UnsupportedSceneError( 'Unsupported light change.' );
		light = object;
		object.updateWorldMatrix( true, false );

	} );
	writeLight( params, light );

}

export function packScene( scene, camera, { width, height, samples = 8, bounces = 3, seed = 0, denoise = false } ) {

	if ( ! camera.isPerspectiveCamera || camera.bokehSize > 0 ) {

		throw new UnsupportedSceneError( 'Ray Query requires a pinhole PerspectiveCamera.' );

	}

	for ( const value of [ width, height, samples, bounces ] ) {

		if ( ! Number.isInteger( value ) || value <= 0 || value > 0xffffffff ) {

			throw new RangeError( 'Dimensions, samples and bounces must be positive uint32 values.' );

		}

	}

	if ( samples > 4096 || bounces > 32 || width > 4096 || height > 4096 || ! Number.isInteger( seed ) || seed < 0 || seed > 0xffffffff ) {

		throw new RangeError( 'Invalid native frame limits or seed.' );

	}

	const rotated = rotation => rotation.x || rotation.y || rotation.z;
	if ( ( scene.environment && rotated( scene.environmentRotation ) ) ||
		( scene.background?.isTexture && ( rotated( scene.backgroundRotation ) || scene.backgroundBlurriness ) ) ) {

		throw new UnsupportedSceneError( 'Rotated or blurred environments require Studio traversal.' );

	}

	const solid = scene.background;
	const hdrColor = solid?.isDataTexture && solid.type === FloatType && solid.image.width === 1 && solid.image.height === 1;
	if ( ! hdrColor && scene.background && ! scene.background.isColor && scene.background !== scene.environment ) {

		throw new UnsupportedSceneError( 'Expected a background color or the environment map.' );

	}

	scene.updateMatrixWorld();
	camera.updateWorldMatrix( true, false );
	// All filtering and lighting use linear RGB. Offset zero is a white fallback.
	const images = new Map();
	let pixelCount = 1;
	function register( map ) {

		if ( ! map ) return 0;
		if ( images.has( map ) ) return images.get( map );
		const { data, width, height } = map.image ?? {};
		if ( ! map.isDataTexture || map.format !== RGBAFormat || width > 65535 || height > 65535 ||
			( map !== scene.environment && ( map.wrapS !== ClampToEdgeWrapping || map.wrapT !== ClampToEdgeWrapping ) ) ||
			 ! [ FloatType, HalfFloatType, UnsignedByteType ].includes( map.type ) ||
			! width || ! height || data?.length !== width * height * 4 || map.channel !== 0 ) {

			throw new UnsupportedSceneError( 'Expected an RGBA DataTexture on UV0 with clamp wrapping.' );

		}

		const offset = pixelCount;
		images.set( map, offset );
		pixelCount += width * height;
		if ( map.matrixAutoUpdate ) map.updateMatrix();
		return offset;

	}

	register( scene.environment );
	const meshes = [];
	let vertexCount = 0;
	let light = null;
	scene.traverseVisible( object => {

		if ( ! object.layers.test( camera.layers ) ) return;

		if ( object.isLight ) {

			if ( ! object.isRectAreaLight || light ) {

				throw new UnsupportedSceneError( 'Ray Query supports at most one RectAreaLight and no other lights.' );

			}

			light = object;

		} else if ( object.isMesh ) {

			const { material, geometry } = object;
			if ( object.isInstancedMesh || object.isBatchedMesh || Array.isArray( material ) ||
				geometry.drawRange.start !== 0 || geometry.drawRange.count !== Infinity ) {

				throw new UnsupportedSceneError( 'Ray Query requires complete single-material meshes without instancing.' );

			}

			if ( ! material.visible ) return;
			if ( material.side === BackSide || object.visibleToShadowRays === false || material.castShadow === false || material.matte ||
				material.iridescence || material.anisotropy || material.dispersion || material.alphaHash || material.flatShading ||
				! material.isMeshStandardMaterial || material.transparent || material.vertexColors ||
				material.alphaTest || material.transmission || material.clearcoat || material.sheen ||
				Object.entries( material ).some( ( [ key, value ] ) => key !== 'map' && value?.isTexture ) ) {

				throw new UnsupportedSceneError( 'Ray Query requires opaque standard PBR materials with optional base-color maps.' );

			}

			register( material.map );
			if ( material.map && ! geometry.attributes.uv ) throw new UnsupportedSceneError( 'Missing base-color UVs.' );
			const count = geometry.index?.count ?? geometry.attributes.position.count;
			if ( count % 3 !== 0 ) throw new UnsupportedSceneError( 'Expected complete triangles.' );
			vertexCount += count;
			meshes.push( object );

		}

	} );

	if ( vertexCount === 0 ) throw new UnsupportedSceneError( 'Ray Query requires a visible mesh.' );

	if ( vertexCount > 1600000 || pixelCount > 8388608 ) throw new UnsupportedSceneError( 'Scene exceeds storage limits.' );
	const data = new ArrayBuffer( PARAM_BYTES + vertexCount * VERTEX_BYTES + pixelCount * 16 );
	const texels = new Float32Array( data, PARAM_BYTES + vertexCount * VERTEX_BYTES );
	texels.fill( 1, 0, 4 );
	for ( const [ map, offset ] of images ) {

		const { data: source, width, height } = map.image;
		for ( let y = 0; y < height; y ++ ) {

			const row = map.flipY ? height - y - 1 : y;
			for ( let x = 0; x < width * 4; x ++ ) {

				const raw = source[ row * width * 4 + x ];
				let c = map.type === FloatType ? raw : map.type === HalfFloatType ? DataUtils.fromHalfFloat( raw ) : raw / 255;
				if ( map.colorSpace === SRGBColorSpace && x % 4 !== 3 ) c = c <= .04045 ? c / 12.92 : ( ( c + .055 ) / 1.055 ) ** 2.4;
				texels[ ( offset + y * width ) * 4 + x ] = c;

			}

		}

	}

	new Uint32Array( data, 0, 4 ).set( [ width, height, samples, bounces ] );
	const params = new Float32Array( data, 0, PARAM_BYTES / 4 );
	camera.matrixWorld.toArray( params, 4 );
	camera.projectionMatrixInverse.toArray( params, 20 );
	if ( solid?.isColor ) solid.toArray( params, 36 );
	if ( hdrColor ) params.set( solid.image.data.subarray( 0, 3 ), 36 );
	params[ 39 ] = ! solid ? - 1 : solid === scene.environment ? 1 : 0;
	const env = scene.environment?.image;
	new Uint32Array( data, 224, 4 ).set( [ vertexCount, pixelCount, env?.width ?? 0, env?.height ?? 0 ] );
	params[ 60 ] = scene.environmentIntensity;
	params[ 61 ] = scene.backgroundIntensity;
	new Uint32Array( data, 248, 2 ).set( [ seed, denoise ? 1 : 0 ] );

	writeLight( params, light );

	const vertices = new Float32Array( data, PARAM_BYTES, vertexCount * VERTEX_BYTES / 4 );
	const words = new Uint32Array( data, PARAM_BYTES, vertices.length );
	const uv = new Vector2();
	const vector = new Vector3();
	let offset = 0;
	for ( const mesh of meshes ) {

		if ( mesh.isSkinnedMesh ) mesh.skeleton.update();
		const geometry = convertToStaticGeometry( mesh, { attributes: [ 'position', 'normal', 'uv' ] } );
		if ( ! geometry.attributes.normal ) geometry.computeVertexNormals();

		const { position, normal } = geometry.attributes;
		const { index } = geometry;
		const { material } = mesh;
		const emission = material.emissive.clone().multiplyScalar( material.emissiveIntensity );
		const count = index ? index.count : position.count;
		for ( let i = 0; i < count; i ++ ) {

			const vertex = index ? index.getX( i ) : i;
			vector.fromBufferAttribute( position, vertex ).toArray( vertices, offset );
			vertices[ offset + 3 ] = material.roughness;
			vector.fromBufferAttribute( normal, vertex ).toArray( vertices, offset + 4 );
			vertices[ offset + 7 ] = material.metalness;
			material.color.toArray( vertices, offset + 8 );
			emission.toArray( vertices, offset + 12 );
			if ( material.map ) {

				const map = material.map;
				uv.fromBufferAttribute( geometry.attributes.uv, vertex ).applyMatrix3( map.matrix ).toArray( vertices, offset + 16 );
				words[ offset + 18 ] = images.get( map );
				words[ offset + 19 ] = map.image.width | ( map.image.height << 16 );

			}

			offset += VERTEX_BYTES / 4;

		}

	}

	return { data, params, vertices, texels };

}
