// The BLAS only enumerates candidates. Studio's object-space intersection
// still evaluates sidedness, sampled opacity, shadow visibility and hit data.
    var query: ray_query;
    let limit = select(1e30, shape.maxDist, shape.maxDist > 0.0);
    rayQueryInitialize(&query, studioScene, RayDesc(0u, 255u, 0.0, limit, shape.origin, shape.direction));
    while (rayQueryProceed(&query)) {
        let base = rayQueryGetCandidateIntersection(&query).primitive_index * 3u;
        let object = bvh_nodes.value[base].w;
        let triangle = bvh_nodes.value[base + 1u].w;
        var local = shape;
        transformRay(&local, object);
        if (bvh_baseOpacity != 0.0 && intersectRange(local, triangle, 1u, result)) {
            rayQueryConfirmIntersection(&query);
            transformResult(result, object);
            if (bvh_isShadowRay) { return true; }
        }
        resetRayScalar(object);
    }
    return result.didHit;
}
