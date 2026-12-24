@group(0) @binding(0) var tlas: acceleration_structure;

fn trace(origin: vec3f, direction: vec3f, distance: f32, shadow: bool) -> Hit {
	var query: ray_query;
	rayQueryInitialize(&query, tlas, RayDesc(select(0u, 4u, shadow), 255u, 0.0, distance, origin, direction));
	// Opaque BLAS triangles are committed directly, without shader candidates.
	_ = rayQueryProceed(&query);
	let h = rayQueryGetCommittedIntersection(&query);
	return Hit(h.kind, h.primitive_index, h.barycentrics, h.t);
}
