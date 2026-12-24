@group(0) @binding(0) var scene: acceleration_structure;
fn visit(i:u32, origin:vec3f, direction:vec3f, limit:f32) {
    var query: ray_query;
    rayQueryInitialize(&query, scene, RayDesc(0u,255u,0.0,limit,origin,direction));
    while (rayQueryProceed(&query)) {
        let hit=rayQueryGetCandidateIntersection(&query);
        record(i,hit.primitive_index);
    }
}
