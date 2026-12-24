struct Node {
	lo: vec3f, first: u32,
	hi: vec3f, count: u32,
}
@group(0) @binding(0) var<storage, read> tree: array<Node>;

fn entry(node: Node, origin: vec3f, inv: vec3f, limit: f32) -> f32 {
	let a = (node.lo - origin) * inv;
	let b = (node.hi - origin) * inv;
	let t0 = min(a, b);
	let t1 = max(a, b);
	let near = max(0.0, max(t0.x, max(t0.y, t0.z)));
	let far = min(limit, min(t1.x, min(t1.y, t1.z)));
	return select(-1.0, near, near <= far);
}

fn trace(origin: vec3f, direction: vec3f, distance: f32, shadow: bool) -> Hit {
	var hit = Hit(0u, 0u, vec2f(0), distance);
	let inv = 1.0 / select(direction, vec3f(1e-30), abs(direction) < vec3f(1e-30));
	var stack: array<u32, 32>;
	var top = 0u;
	var index = 0u;
	loop {
		let node = tree[index];
		if (node.count == 0u) {
			let left = entry(tree[node.first], origin, inv, hit.t);
			let right = entry(tree[node.first + 1u], origin, inv, hit.t);
			if (left >= 0.0 || right >= 0.0) {
				let first = select(0u, 1u, left < 0.0 || (right >= 0.0 && right < left));
				if (left >= 0.0 && right >= 0.0) {
					stack[top] = node.first + (1u - first);
					top++;
				}
				index = node.first + first;
				continue;
			}
		} else {
			for (var k = node.first; k < node.first + node.count; k++) {
				let a = vertices[3u*k].position;
				let ab = vertices[3u*k+1u].position - a;
				let ac = vertices[3u*k+2u].position - a;
				let n = cross(ab, ac);
				let det = -dot(direction, n);
				if (abs(det) < 1e-15) { continue; }
				let ao = origin - a;
				let dao = cross(ao, direction);
				let uv = vec2f(dot(ac, dao), -dot(ab, dao)) / det;
				if (any(uv < vec2f(0)) || uv.x + uv.y > 1.0) { continue; }
				let t = dot(ao, n) / det;
				if (t >= 0.0 && t < hit.t) {
					hit = Hit(1u, k, uv, t);
					if (shadow) { return hit; }
				}
			}
		}
		if (top == 0u) { break; }
		top--;
		index = stack[top];
	}
	return hit;
}
