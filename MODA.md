# Moda internal fork

The moda branch includes the upstream release recorded in upstream.json. Upgrade from a stable upstream release, migrate the local
changes by feature and verify Studio before issuing an internal tag.

npm-payload.json lists the reviewed package payload. Generated upstream files
used by Studio are kept with the source so tagging does not regenerate them
through upstream lifecycle hooks. A tag of the form
`v<upstream-version>-moda.<revision>` publishes one npm archive and a manifest
containing source revision and SHA-256. Studio pins the tagged artifact.

## WebGPU entries in 0.0.31

Use three-gpu-pathtracer/webgpu for the upstream WebGPU API and three-gpu-pathtracer/r3f
for its React Three Fiber components. The package no longer provides a WebGL path tracer.

Studio pairs three-gpu-pathtracer/studio with three-mesh-bvh/studio from 0.10.1+moda.1.
This entry uses separate transform and vertex buffers, synchronous scene binding and the
Studio HDR distribution textures. The native worker and the SDK Rust shader library
consume that layout. Keep the WGSL template IDs, material fields and lighting outputs
in sync. Ray records use the first word of slot zero for the queue length. Pixel queues
start with two u32 words.

The release payload includes the native crate and WGSL required by the ERP
build. See native/README.md for selection rules and offline tests.
