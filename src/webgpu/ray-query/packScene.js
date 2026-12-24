import { Vector3 } from 'three';
import { convertToStaticGeometry } from '../../core/utils/convertToStaticGeometry.js';

export const VERTEX_BYTES = 64;
const PARAM_BYTES = 224;

export function packScene( scene, camera, { width, height, samples = 8, bounces = 3 } ) {

	if ( ! camera.isPerspectiveCamera || camera.bokehSize > 0 ) {

		throw new Error( 'Ray Query requires a pinhole PerspectiveCamera.' );

	}

	for ( const value of [ width, height, samples, bounces ] ) {

		if ( ! Number.isInteger( value ) || value <= 0 || value > 0xffffffff ) {

			throw new RangeError( 'Dimensions, samples and bounces must be positive uint32 values.' );

		}

	}

	if ( scene.environment || ( scene.background && ! scene.background.isColor ) ) {

		throw new Error( 'Ray Query only supports constant background lighting.' );

	}

	scene.updateMatrixWorld();
	camera.updateWorldMatrix( true, false );
	const meshes = [];
	let vertexCount = 0;
	let light = null;
	scene.traverseVisible( object => {

		if ( ! object.layers.test( camera.layers ) ) return;

		if ( object.isLight ) {

			if ( ! object.isRectAreaLight || light ) {

				throw new Error( 'Ray Query supports at most one RectAreaLight and no other lights.' );

			}

			light = object;

		} else if ( object.isMesh ) {

			const { material, geometry } = object;
			if ( object.isInstancedMesh || object.isBatchedMesh || Array.isArray( material ) ||
				geometry.drawRange.start !== 0 || geometry.drawRange.count !== Infinity ) {

				throw new Error( 'Ray Query requires complete single-material meshes without instancing.' );

			}

			if ( ! material.visible ) return;
			if ( ! material.isMeshStandardMaterial || material.transparent || material.vertexColors ||
				material.transmission || material.clearcoat || material.sheen || Object.values( material ).some( v => v?.isTexture ) ) {

				throw new Error( 'Ray Query requires opaque, untextured standard PBR materials.' );

			}

			const count = geometry.index?.count ?? geometry.attributes.position.count;
			if ( count % 3 !== 0 ) throw new Error( 'Expected complete triangles.' );
			vertexCount += count;
			meshes.push( object );

		}

	} );

	if ( vertexCount === 0 ) throw new Error( 'Ray Query requires a visible mesh.' );

	const data = new ArrayBuffer( PARAM_BYTES + vertexCount * VERTEX_BYTES );
	new Uint32Array( data, 0, 4 ).set( [ width, height, samples, bounces ] );
	const params = new Float32Array( data, 0, PARAM_BYTES / 4 );
	camera.matrixWorld.toArray( params, 4 );
	camera.projectionMatrixInverse.toArray( params, 20 );
	scene.background?.toArray( params, 36 );

	if ( light ) {

		new Vector3().setFromMatrixPosition( light.matrixWorld ).toArray( params, 40 );
		new Vector3().setFromMatrixColumn( light.matrixWorld, 0 ).normalize().multiplyScalar( light.width ).toArray( params, 44 );
		new Vector3().setFromMatrixColumn( light.matrixWorld, 1 ).normalize().multiplyScalar( light.height ).toArray( params, 48 );
		light.color.clone().multiplyScalar( light.intensity ).toArray( params, 52 );

	}

	const vertices = new Float32Array( data, PARAM_BYTES );
	const vector = new Vector3();
	let offset = 0;
	for ( const mesh of meshes ) {

		if ( mesh.isSkinnedMesh ) mesh.skeleton.update();
		const geometry = convertToStaticGeometry( mesh, { attributes: [ 'position', 'normal' ] } );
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
			offset += VERTEX_BYTES / 4;

		}

	}

	return { data, params, vertices };

}
