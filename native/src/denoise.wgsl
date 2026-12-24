// A separate centre sample supplies stable guides, independent of path noise.
struct Guide { normalDepth: vec4f, albedo: vec4f, }
@group(0) @binding(5) var<storage, read_write> guides: array<Guide>;
@group(0) @binding(6) var<storage, read_write> outputImage: array<vec4f>;

@compute @workgroup_size(8,8)
fn guide(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= params.size)) { return; }
    let index = id.y * params.size.x + id.x;
    let uv = (vec2f(id.xy) + 0.5) / vec2f(params.size);
    let view = params.inverseProjection * vec4f(uv * vec2f(2,-2) + vec2f(-1,1), 1, 1);
    let dir = normalize((params.camera * vec4f(view.xyz, 0)).xyz);
    let hit = trace(params.camera[3].xyz, dir, FAR, false);
    if (hit.kind == 0u) {
        guides[index] = Guide(vec4f(0),vec4f(0));
        return;
    }
    let i = 3u * hit.primitive_index;
    let a = vertices[i];
    let b = vertices[i+1u];
    let c = vertices[i+2u];
    let bc = hit.barycentrics;
    let n = normalize((1.0-bc.x-bc.y)*a.normal+bc.x*b.normal+bc.y*c.normal);
    guides[index] = Guide(vec4f(n,hit.t),vec4f(baseColor(a,b,c,bc),a.roughness));
}

// Cross-bilateral 5x5 reconstruction. Output never feeds back into the estimator.
@compute @workgroup_size(8,8)
fn denoise(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= params.size)) { return; }
    let index = id.y * params.size.x + id.x;
    let g = guides[index];
    let color = frame[index].rgb;
    if (g.normalDepth.w == 0.0) { outputImage[index] = frame[index]; return; }
    var sum = vec3f(0);
    var weight = 0.0;
    let radius = 2;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            let p = vec2i(id.xy) + vec2i(x,y);
            if (any(p < vec2i(0)) || any(p >= vec2i(params.size))) { continue; }
            let j = u32(p.y)*params.size.x+u32(p.x);
            let other = guides[j];
            let a = other.albedo - g.albedo;
            let z = (other.normalDepth.w - g.normalDepth.w) / g.normalDepth.w;
            let normal = 1.0 - saturate(dot(g.normalDepth.xyz,other.normalDepth.xyz));
            let rgb = frame[j].rgb;
            let d = (color-rgb)/(0.1+color+rgb);
            let w = exp(-0.22*f32(x*x+y*y) - 70.0*dot(a,a) - 1500.0*z*z - 50.0*normal - 1.8*dot(d,d));
            sum += w * rgb;
            weight += w;
        }
    }
    outputImage[index] = vec4f(sum / weight, frame[index].a);
}
