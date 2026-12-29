// Same two RGBA16F planes as the Studio lighting compositor. The HDR
// accumulation and the final denoiser inputs remain RGBA32F.
@group(0) @binding(0) var beauty: texture_storage_2d<rgba32float, read>;
@group(0) @binding(1) var diffuse: texture_storage_2d<rgba32float, read>;
@group(0) @binding(2) var<storage,read_write> planes: array<vec2u>;

fn pack(v:vec4f) -> vec2u {
    return vec2u(pack2x16float(v.xy),pack2x16float(v.zw));
}

@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(beauty);
    if (any(id.xy >= size)) { return; }
    let i = id.y * size.x + id.x;
    planes[i] = pack(textureLoad(beauty, id.xy));
    planes[i + size.x * size.y] = pack(textureLoad(diffuse, id.xy));
}
