// Queue order is primary/continuation rays followed by shadow rays.
// Keep all candidates: only Studio knows the material, UV, side and alpha policy.
struct Triangle { a: vec3f, object: u32, b: vec3f, triangle: u32, c: vec3f, pad: u32 }
struct Ray { origin: vec3f, pad: f32, direction: vec3f, limit: f32 }
struct Queue { count: u32, rays: array<Ray> }
struct Hits { allocated: atomic<u32>, primary: u32, words: array<u32> }
@group(0) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(2) var<storage, read> inputRays: Queue;
@group(0) @binding(3) var<storage, read_write> hits: Hits;

fn record(i:u32, k:u32) {
    let offset = inputRays.count + atomicAdd(&hits.allocated, 3u);
    if (offset + 2u < arrayLength(&hits.words)) {
        hits.words[offset] = hits.words[i];
        hits.words[offset+1u] = triangles[k].object;
        hits.words[offset+2u] = triangles[k].triangle;
        hits.words[i] = offset;
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if (i >= inputRays.count) { return; }
    hits.words[i]=0u;
    let r=inputRays.rays[i];
    visit(i,r.origin,r.direction,select(1e30,r.limit,r.limit>0.0));
}
