// The host selects one traversal module. Camera, transport and sampling stay identical.
struct Params {
	size: vec2u,
	samples: u32,
	bounces: u32,
	camera: mat4x4f,
	inverseProjection: mat4x4f,
	background: vec4f,
	lightCenter: vec4f,
	lightU: vec4f,
	lightV: vec4f,
	radiance: vec4f,
	layoutInfo: vec4u,
	envIntensity: f32,
	bgIntensity: f32,
	seedOffset: u32,
	padding: u32,
}

struct Vertex {
	position: vec3f,
	roughness: f32,
	normal: vec3f,
	metalness: f32,
	color: vec4f,
	emission: vec4f,
	uv: vec2f,
	mapOffset: u32,
	mapSize: u32,
}

struct Hit { kind: u32, primitive_index: u32, barycentrics: vec2f, t: f32, }
@group(0) @binding(4) var<storage, read> texels: array<vec4f>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(3) var<storage, read_write> frame: array<vec4f>;

const PI = 3.14159265359;
const EPSILON = 0.0001;
const FAR = 1e30;
var<private> seed: u32;

fn random() -> f32 {
	seed = seed * 747796405u + 2891336453u;
	let word = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
	return f32(((word >> 22u) ^ word) >> 8u) / 16777216.0;
}

fn texel(offset: u32, size: vec2i, pos: vec2i, wrap: bool) -> vec3f {
	let p = clamp(pos, vec2i(0), size - 1);
	let x = select(p.x, (pos.x + size.x) % size.x, wrap);
	return texels[offset + u32(p.y * size.x + x)].rgb;
}

fn filtered(offset: u32, size: vec2i, uv: vec2f, wrap: bool) -> vec3f {
	let p = saturate(uv) * vec2f(size) - 0.5;
	let b = vec2i(floor(p));
	let f = fract(p);
	return mix(mix(texel(offset,size,b,wrap), texel(offset,size,b+vec2i(1,0),wrap),f.x),
		mix(texel(offset,size,b+vec2i(0,1),wrap),texel(offset,size,b+vec2i(1,1),wrap),f.x),f.y);
}

fn environment(dir: vec3f, camera: bool) -> vec3f {
	if (params.layoutInfo.z == 0u || (camera && params.background.w == 0.0)) { return params.background.rgb; }
	let uv = vec2f(atan2(dir.z, dir.x) / (2.0*PI), asin(clamp(dir.y,-1.0,1.0)) / PI) + 0.5;
	return filtered(1u,vec2i(params.layoutInfo.zw),uv,true) * select(params.envIntensity,params.bgIntensity,camera);
}

struct Surface {
	n: vec3f,
	v: vec3f,
	diffuse: vec3f,
	f0: vec3f,
	alpha2: f32,
	pSpecular: f32,
}

fn smithG1(cosine: f32, alpha2: f32) -> f32 {
	return 2.0 * cosine / (cosine + sqrt(alpha2 + (1.0 - alpha2) * cosine * cosine));
}

// RGB = BRDF times incident cosine, A = mixture density in solid angle.
fn evaluate(s: Surface, l: vec3f) -> vec4f {
	let nl = dot(s.n, l);
	if (nl <= 0.0) { return vec4f(0); }
	let nv = dot(s.n, s.v);
	let h = normalize(l + s.v);
	let nh = saturate(dot(s.n, h));
	let vh = saturate(dot(s.v, h));
	let denom = (1.0 - nh * nh) + nh * nh * s.alpha2;
	let d = s.alpha2 / (PI * denom * denom);
	let g = smithG1(nv, s.alpha2) * smithG1(nl, s.alpha2);
	let f = s.f0 + (1.0 - s.f0) * pow(1.0 - vh, 5.0);
	let brdfCos = (1.0 - f) * s.diffuse * nl / PI + f * d * g / (4.0 * nv);
	return vec4f(brdfCos, mix(nl / PI, d * nh / (4.0 * vh), s.pSpecular));
}

fn sampleDirection(s: Surface) -> vec3f {
	let axis = select(vec3f(0, 0, 1), vec3f(1, 0, 0), abs(s.n.z) > 0.99);
	let tangent = normalize(cross(axis, s.n));
	let bitangent = cross(s.n, tangent);
	let specular = random() < s.pSpecular;
	let phi = 2.0 * PI * random();
	let u = random();
	// Stretch a cosine-weighted direction to sample the GGX half vector.
	// Computing sin(theta) from 1 - cos²(theta) loses precision near the mirror limit.
	let radius = sqrt(u * select(1.0, s.alpha2, specular));
	let dir = normalize(sqrt(1.0 - u) * s.n + radius * (cos(phi) * tangent + sin(phi) * bitangent));
	return select(dir, reflect(-s.v, dir), specular);
}

// Combine uniform sampling of the rectangle with BSDF sampling in solid angle.
fn powerWeight(pdf: f32, other: f32) -> f32 {
	let ratio = other / pdf;
	return 1.0 / (1.0 + ratio * ratio);
}

fn lightDistance(origin: vec3f, direction: vec3f) -> f32 {
	let u = params.lightU.xyz;
	let v = params.lightV.xyz;
	let areaNormal = cross(u, v);
	let projectedArea = dot(areaNormal, direction);
	if (projectedArea <= 0.0 || all(params.radiance.rgb == vec3f(0))) { return FAR; }
	let offset = origin - params.lightCenter.xyz;
	let dist = -dot(areaNormal, offset) / projectedArea;
	let point = offset + dist * direction;
	if (dist <= EPSILON || abs(dot(point, u)) > 0.5 * dot(u, u) || abs(dot(point, v)) > 0.5 * dot(v, v)) {
		return FAR;
	}
	return dist;
}

fn directLight(s: Surface, origin: vec3f, face: vec3f) -> vec3f {
	if (all(params.radiance.rgb == vec3f(0))) { return vec3f(0); }
	let u = params.lightU.xyz;
	let v = params.lightV.xyz;
	let delta = params.lightCenter.xyz + (random() - 0.5) * u + (random() - 0.5) * v - origin;
	let dist = length(delta);
	if (dist <= EPSILON) { return vec3f(0); }
	let l = delta / dist;
	// RectAreaLight emits along local -Z. The cross product includes its area.
	let projectedArea = dot(cross(u, v), l);
	if (projectedArea <= 0.0 || dot(face, l) <= 0.0 || dot(s.n, l) <= 0.0) { return vec3f(0); }
	if (trace(origin, l, dist - EPSILON, true).kind != 0u) { return vec3f(0); }
	let lightPdf = dist * dist / projectedArea;
	let bsdf = evaluate(s, l);
	return params.radiance.rgb * bsdf.rgb * (powerWeight(lightPdf, bsdf.a) / lightPdf);
}

fn baseColor(a: Vertex, b: Vertex, c: Vertex, bc: vec2f) -> vec3f {
	var base = a.color.rgb;
	if (a.mapOffset != 0u) {
		let st = (1.0 - bc.x - bc.y) * a.uv + bc.x * b.uv + bc.y * c.uv;
		base *= filtered(a.mapOffset, vec2i(i32(a.mapSize & 65535u), i32(a.mapSize >> 16u)), st, false);
	}
	return base;
}

fn path(pixel: vec2u, covered: ptr<function, u32>) -> vec3f {
	let uv = (vec2f(pixel) + vec2f(random(), random())) / vec2f(params.size);
	let ndc = uv * vec2f(2, -2) + vec2f(-1, 1);
	let view = params.inverseProjection * vec4f(ndc, 1, 1);
	var origin = params.camera[3].xyz;
	var direction = normalize((params.camera * vec4f(view.xyz, 0)).xyz);
	var throughput = vec3f(1);
	var result = vec3f(0);
	var previousPdf = 0.0;
	for (var depth = 0u; ; depth++) {
		let dist = lightDistance(origin, direction);
		let hit = trace(origin, direction, dist, false);
		if (hit.kind == 0u) {
			if (dist == FAR) {
				if (depth == 0u && params.background.w < 0.0) {
					*covered -= 1u;
					return vec3f(0);
				}
				result += throughput * environment(direction, depth == 0u);
			} else {
				var weight = 1.0;
				if (depth > 0u) {
					let projectedArea = dot(cross(params.lightU.xyz, params.lightV.xyz), direction);
					weight = powerWeight(previousPdf, dist * dist / projectedArea);
				}
				result += throughput * params.radiance.rgb * weight;
			}
			break;
		}
		if (depth == params.bounces) { break; }

		let i = 3u * hit.primitive_index;
		let a = vertices[i];
		let b = vertices[i + 1u];
		let c = vertices[i + 2u];
		let bc = hit.barycentrics;
		let outward = normalize(cross(b.position - a.position, c.position - a.position));
		let face = faceForward(outward, direction, outward);
		let shadingNormal = normalize((1.0 - bc.x - bc.y) * a.normal + bc.x * b.normal + bc.y * c.normal);
		let n = faceForward(shadingNormal, direction, outward);
		let base = baseColor(a,b,c,bc);
		let alpha = max(0.0025, a.roughness * a.roughness);
		let surface = Surface(select(face, n, dot(n, direction) < 0.0), -direction,
			base * (1.0 - a.metalness), mix(vec3f(0.04), base, a.metalness),
			alpha * alpha, mix(0.25, 1.0, a.metalness));

		origin += direction * hit.t + face * EPSILON;
		result += throughput * (a.emission.rgb + directLight(surface, origin, face));

		direction = sampleDirection(surface);
		if (dot(face, direction) <= 0.0) { break; }
		let weight = evaluate(surface, direction);
		if (weight.a <= 0.0) { break; }
		previousPdf = weight.a;
		throughput *= weight.rgb / weight.a;
	}
	return result;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
	if (any(id.xy >= params.size)) { return; }
	let index = id.y * params.size.x + id.x;
	// Before the final dispatch both counts are below 4096, exactly representable in 24 bits.
	// Keep alpha coverage separate from the number of completed samples.
	let previous = frame[index];
	let start = u32(previous.w) & 4095u;
	var covered = u32(previous.w) >> 12u;
	let end = min(start + 4u, params.samples);
	var sum = previous.rgb;
	for (var i = start; i < end; i++) {
		seed = index ^ ((i + params.seedOffset) * 0x9e3779b9u);
		covered += 1u;
		sum += path(id.xy, &covered);
	}
	if (end == params.samples) {
		frame[index] = vec4f(sum / f32(max(covered, 1u)), f32(covered) / f32(end));
	} else {
		frame[index] = vec4f(sum, f32(end | (covered << 12u)));
	}
}
