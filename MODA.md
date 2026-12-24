# Moda internal fork

The moda branch includes the upstream release recorded in upstream.json. Upgrade from a stable upstream release, migrate the local
changes by feature and verify Studio before issuing an internal tag.

npm-payload.json lists the reviewed package payload. Generated upstream files
used by Studio are kept with the source so tagging does not regenerate them
through upstream lifecycle hooks. A tag of the form
`v<upstream-version>-moda.<revision>` publishes one npm archive and a manifest
containing source revision and SHA-256. Studio pins the tagged artifact.

## Three r187

The main WebGPU entry tracks upstream. Studio imports three-gpu-pathtracer/studio
with three-mesh-bvh 0.9.18+moda.1. Its adaptive WaveFront pipeline keeps the
Studio material, shadow and diffuse-buffer ABI. Upstream medium queues and
auxiliary output changes remain in the upstream entry. Keep the Studio WGSL
templates and the SDK Rust shader library in sync. Ray records use the first
word of slot zero for the queue length. Pixel queues start with two u32 words.

The release payload includes the native crate and WGSL required by the ERP
build. See native/README.md for selection rules and offline tests.
