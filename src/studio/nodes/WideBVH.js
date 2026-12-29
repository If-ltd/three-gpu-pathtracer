import { StorageBufferAttribute, StructTypeNode } from 'three/webgpu';
import { storage } from 'three/tsl';
import { pipelineWgslTagFn } from 'three-mesh-bvh/webgpu';

const nodeStruct = new StructTypeNode( {
	lx: 'vec4f', ly: 'vec4f', lz: 'vec4f',
	hx: 'vec4f', hy: 'vec4f', hz: 'vec4f',
	refs: 'vec4u',
}, 'WideNode' );

// Six full precision bounds vectors plus four references (112 bytes).
// Each reference carries two axis bits, a leaf tag, seven count bits
// and a 22-bit offset. The input binary tree still has 24-bit slots.
const NODE_WORDS = 28;
// Write candidate references before advancing the pointer. Both binary
// sides have at least one real lane, so the first three writes always fit.
// The final slot may be full when the last lane is empty.
const STACK_DEPTH = 60;
const LEAF = 0x20000000;
const OFFSET_MASK = 0x3fffff;

// Collapse two binary levels without reordering the children. Each wide node
// carries the three split axes so either ray direction visits ties in exactly
// the original order. Zero references are empty lanes (only the root is 0).
export function packWideNodes( tree ) {

	const words = new Uint32Array( tree.length );
	const refit = [];
	let next = 0;

	function lane( base, index, source, child, top, depth ) {

		const target = base + index;
		for ( let j = 0; j < 6; j ++ ) words[ target + j * 4 ] = tree[ source + j ];
		if ( top ) refit.push( target, source );
		const ref = visit( child, top, depth );
		if ( ref === null ) return false;
		words[ target + 24 ] = ref;
		return true;

	}

	function visit( node, top, depth ) {

		if ( depth > STACK_DEPTH ) return null;
		const p = node * 16;
		const x = tree[ p + 13 ], y = tree[ p + 12 ];
		if ( x >>> 16 ) {

			// A TLAS leaf stores a transform slot and an internal cluster root.
			// A BLAS leaf stores a triangle count and first triangle instead.
			const count = top ? x & 0xffffff : x & 0xffff;
			const offset = top ? visit( y, false, depth ) : y;
			if ( offset === null || offset > OFFSET_MASK || count > 127 ) return null;
			return ( LEAF | count << 22 | offset ) >>> 0;

		}

		const base = next;
		next += NODE_WORDS;
		if ( next > words.length ) return null;
		const left = node + 1, right = node + y;
		const axes = [ tree[ left * 16 + 13 ], tree[ right * 16 + 13 ] ];
		const pending = 1 + Number( ! ( axes[ 0 ] >>> 16 ) ) + Number( ! ( axes[ 1 ] >>> 16 ) );
		for ( let side = 0; side < 2; side ++ ) {

			const child = side ? right : left;
			const axis = axes[ side ];
			if ( axis >>> 16 ) {

				if ( ! lane( base, side * 2, p + side * 6, child, top, depth + pending ) ) return null;

			} else {

				const q = child * 16;
				if ( ! lane( base, side * 2, q, child + 1, top, depth + pending ) ||
					! lane( base, side * 2 + 1, q + 6, child + tree[ q + 12 ], top, depth + pending ) ) return null;

			}

		}
		words[ base + 24 ] |= x << 30;
		for ( let side = 0; side < 2; side ++ ) {

			if ( ! ( axes[ side ] >>> 16 ) ) words[ base + 25 + side ] |= axes[ side ] << 30;

		}
		return base / NODE_WORDS;

	}

	// The binary path also handles a leaf root, single-leaf clusters and
	// trees whose combined pending siblings exceed the fixed shader stack.
	if ( visit( 0, true, 1 ) !== 0 ) return null;
	return { words: words.subarray( 0, next ), refit };

}

export function enableWideNodes( data ) {

	if ( 'wideNodes' in data.storage ) return false;
	const packed = packWideNodes( data.storage.nodes.proxyNode.value.array );
	if ( ! packed ) return false;
	data.wideRefit = packed.refit;
	data.storage.wideNodes = storage( new StorageBufferAttribute( packed.words, 1 ), nodeStruct ).toReadOnly().setName( 'bvh_wideNodes' );
	data.useTransparencyRaycastFn();
	return true;

}

export function refitWideNodes( data ) {

	const src = data.storage.nodes.proxyNode.value.array;
	const dst = data.storage.wideNodes.proxyNode.value;
	for ( let i = 0; i < data.wideRefit.length; i += 2 ) {

		const target = data.wideRefit[ i ], source = data.wideRefit[ i + 1 ];
		for ( let j = 0; j < 6; j ++ ) dst.array[ target + j * 4 ] = src[ source + j ];

	}
	dst.needsUpdate = true;

}

export function wideRaycast( buffers, scalar, opacity, options ) {

	const { name, shapeStruct, resultStruct, prefixFn, intersectRangeFn, transformShapeFn, transformResultFn, resetShapeFn, terminateOnHit } = options;
	const cast = pipelineWgslTagFn(242)`
		fn ${ name }( shape: ${ shapeStruct }, result: ptr<function, ${ resultStruct }> ) -> bool {
			${ prefixFn }();
			var stack: array<u32, ${ STACK_DEPTH }>;
			stack[0] = 0u;
			var pointer = 0;
			var resume = -2;
			var objectIndex = 0u;
			var ray = shape;
			var hit = false;
			var clusterHit = false;
			loop {
				if (pointer == resume) {
					if (clusterHit) {
						${ transformResultFn }(result, objectIndex);
						hit = true;
					}
					${ resetShapeFn }(objectIndex);
					ray = shape;
					resume = -2;
				}
				if (pointer < 0) { break; }
				let id = stack[pointer];
				pointer--;
				if ((id & 0x20000000u) != 0u) {
					let count = (id >> 22u) & 127u;
					let offset = id & 0x003fffffu;
					if (resume == -2) {
						objectIndex = count;
						if (${ buffers.transforms }[objectIndex].visible != 0u) {
							resume = pointer;
							clusterHit = false;
							${ transformShapeFn }(&ray, objectIndex);
							pointer++;
							stack[pointer] = offset;
						}
					} else {
						let accepted = u32(${ intersectRangeFn }(ray, offset, count, result));
						clusterHit = clusterHit || accepted != 0u;
						if (accepted == 3u || (${ String( Boolean( terminateOnHit ) ) } && clusterHit)) {
							${ transformResultFn }(result, objectIndex);
							${ resetShapeFn }(objectIndex);
							return true;
						}
					}
				} else {
					let n = ${ buffers.wideNodes }[id];
					let d = 1.0 / ray.direction;
					let ax = (n.lx - ray.origin.x) * d.x;
					let bx = (n.hx - ray.origin.x) * d.x;
					let ay = (n.ly - ray.origin.y) * d.y;
					let by = (n.hy - ray.origin.y) * d.y;
					let az = (n.lz - ray.origin.z) * d.z;
					let bz = (n.hz - ray.origin.z) * d.z;
					let dist = max(max(max(min(ax,bx),min(ay,by)),min(az,bz)),vec4f(0));
					let far = min(min(max(ax,bx),max(ay,by)),max(az,bz));
					let world = dist * ${ scalar };
					let reject = (far < dist) | vec4<bool>(${ opacity } == 0.0)
						| (vec4<bool>(ray.maxDist > 0.0) & (world >= vec4f(ray.maxDist)))
						| (vec4<bool>(result.didHit) & (world >= vec4f(result.dist)));
					let hits = select(n.refs & vec4u(0x3fffffffu), vec4u(0), reject);
					let signOrder = ray.direction >= vec3f(0);
					let l = select(hits.yx, hits.xy, signOrder[n.refs.y >> 30u]);
					let r = select(hits.wz, hits.zw, signOrder[n.refs.z >> 30u]);
					let c = select(vec4u(r,l), vec4u(l,r), signOrder[n.refs.x >> 30u]);
					stack[pointer + 1] = c.w; pointer += i32(c.w != 0u);
					stack[pointer + 1] = c.z; pointer += i32(c.z != 0u);
					stack[pointer + 1] = c.y; pointer += i32(c.y != 0u);
					if (c.x != 0u) { pointer++; stack[pointer] = c.x; }
				}
			}
			return hit;
		}
`;
	cast.outputType = resultStruct;
	cast.functionName = name;
	return cast;

}
