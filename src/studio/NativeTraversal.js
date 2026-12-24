import { Matrix4, StorageBufferAttribute, Vector3 } from 'three/webgpu';
import { storage } from 'three/tsl';
import { rayStruct, wgslTagFn } from 'three-mesh-bvh/webgpu';

// Read the same instance/cluster ranges as the Studio TLAS. In particular two
// coincident, oppositely printed surfaces are distinct object/triangle pairs.
export function packTraversalScene( data ) {

	const { nodes, transforms, traceTriangles } = data.storage;
	const tree = nodes.proxyNode.value.array;
	const placements = transforms.proxyNode.value.array;
	const vertices = traceTriangles.proxyNode.value.array;
	const positions = new Float32Array( vertices.buffer, vertices.byteOffset, vertices.length );
	const ranges = [];
	let count = 0;
	function walk( node, object ) {

		const y = tree[ node * 16 + 12 ], x = tree[ node * 16 + 13 ];
		if ( ( x >>> 16 ) === 0 ) {

			walk( node + 1, object );
			walk( node + y, object );

		} else if ( object === null ) {

			const slot = x & 0xffffff;
			if ( placements[ slot * data.structs.transform.getLength() + 32 ] ) walk( y, slot );

		} else {

			const length = x & 0xffff;
			ranges.push( { object, start: y, length } );
			count += length;

		}

	}
	walk( 0, null );
	if ( count === 0 || count > 2000000 ) return null;
	const packet = new Uint32Array( 1 + 12 * count );
	packet[ 0 ] = count;
	const output = new Float32Array( packet.buffer );
	const matrices = new Float32Array( placements.buffer, placements.byteOffset, placements.length );
	const matrix = new Matrix4(), point = new Vector3();
	let offset = 1;
	for ( const { object, start, length } of ranges ) {

		matrix.fromArray( matrices, object * data.structs.transform.getLength() );
		for ( let i = start; i < start + length; i ++ ) {

			for ( let j = 0; j < 12; j += 4 ) {

				point.fromArray( positions, i * 12 + j ).applyMatrix4( matrix ).toArray( output, offset + j );

			}
			packet[ offset + 3 ] = object;
			packet[ offset + 7 ] = i;
			offset += 12;

		}

	}
	return new Uint8Array( packet.buffer );

}

// The worker produces linked candidate lists, not shaded pixels. A candidate
// must still pass the exact same local triangle, side, alpha and visibility
// checks as an ordinary Studio BVH leaf. No nearest-only shortcut for shadows.
export function candidateRaycast( options, hits, shadow, opacity, shadowFlag ) {

	const { resultStruct, transformShapeFn, intersectRangeFn, transformResultFn, resetShapeFn } = options;
	const fn = wgslTagFn`
		fn filterCandidates( ray: ${ rayStruct }, result: ptr<function, ${ resultStruct }>, index: u32 ) -> bool {
			${ shadowFlag } = ${ String( shadow ) };
			let words = &${ hits };
			var link = words[ 2u + index + select( 0u, words[ 1 ], ${ String( shadow ) } ) ];
			while ( link != 0u ) {
				let object = words[ link + 3u ];
				let triangle = words[ link + 4u ];
				link = words[ link + 2u ];
				var local = ray;
				${ transformShapeFn }( &local, object );
				if ( ${ opacity } != 0.0 && ${ intersectRangeFn }( local, triangle, 1u, result ) ) {
					${ transformResultFn }( result, object );
					if ( ${ String( shadow ) } ) { return true; }
				}
				${ resetShapeFn }( object );
			}
			return result.didHit;
		}
	`;
	fn.outputType = resultStruct;
	return fn;

}

export class NativeTraversal {

	constructor( worker ) {

		this.worker = worker;
		// Two queues of 65536 slots and a shared pool of eight 3-word nodes per slot.
		this.attribute = new StorageBufferAttribute( new Uint32Array( 2 + 2 * 65536 * 25 ), 1 );
		this.hits = storage( this.attribute, 'uint' ).toReadOnly();

	}

	async trace( renderer, primary, shadow, count ) {

		const read = async queue => new Uint32Array( await renderer.getArrayBufferAsync( queue, null, 0, count * 48 ) );
		const [ a, b ] = await Promise.all( [ read( primary ), read( shadow ) ] );
		const total = a[ 0 ] + b[ 0 ];
		if ( total === 0 ) return;
		if ( a[ 0 ] > count || b[ 0 ] > count ) throw new Error( 'Studio ray queue overflow' );
		const packet = new Uint32Array( 4 + total * 8 );
		packet[ 0 ] = total;
		let offset = 4;
		for ( const queue of [ a, b ] ) {

			for ( let i = 0; i < queue[ 0 ]; i ++ ) {

				packet.set( queue.subarray( i * 12 + 4, i * 12 + 12 ), offset );
				offset += 8;

			}

		}
		const bytes = await this.worker.trace( new Uint8Array( packet.buffer ) );
		const words = new Uint32Array( bytes.buffer, bytes.byteOffset, bytes.byteLength / 4 );
		words[ 1 ] = a[ 0 ];
		this.attribute.array.set( words );
		this.attribute.addUpdateRange( 0, words.length );
		this.attribute.needsUpdate = true;

	}

	dispose() {

		this.worker.close();
		this.attribute.dispose();

	}

}
