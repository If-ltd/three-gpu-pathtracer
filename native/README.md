# Native wgpu offline renderer

## Studio WaveFront worker

ERP uses `auto --resident`. Three resolves the Studio WASM/TSL programs and
bindings for the current camera. The worker compiles these WGSL programs and
executes path initialization, logic, materials, primary and shadow traversal,
adaptive classification, sample reduction and accumulation on one wgpu device.
Software uses the Studio BVH and compact triangle buffers. Ray Query uses
non-opaque geometry and replaces just the two BVH walks. Every candidate passes
through the same Studio local triangle, side, opacity and shadow tests.

Resident commands have a little-endian u32 operation and session ID.
Budget (4, ID 0) reads the selected adapter before the first open or between
sessions. Four little-endian u64 values describe the storage binding limit,
estimated working set headroom (zero if unknown), geometry payload budget and
packet budget, in bytes. An all-zero reply means no usable device. The packet
limit applies to expanded uploads too. Other operations use nonzero IDs.
Open (1) sends a scene and returns the backend byte. Step (2) sends a batch
and receives a frame. Close (3) returns one zero byte and frees session state.
Two independent sessions can interleave batches. They share a device, compiled
pipelines, a bounded sampled texture cache and matching acceleration structures.
Within a session a graph can reference previous read-only resource slots, omit
unchanged programs and supply updated world triangles at the geometry offset.
The single-session `--wavefront` replay mode omits command headers.

The scene handshake supplies world-space triangles with object and triangle
IDs. Each request has four little-endian u32 fields (payload length, JSON
length, requested samples, presentation request). A new capture supplies the graph
and packed resources. Subsequent requests have no payload. A reply contains
the byte length, six Studio counters, stage and active pixel count, then
optional tightly packed linear color and diffuse planes. A request of 0
returns counters only, 1 requests RGBA32F and values of 2 or greater request
an RGBA16F pair once that sample count is reached. Completion returns RGBA32F or a pair of
RGBA16F planes for packed, filtered lighting. Do not expose this shader interface to
untrusted origins. The graph depends on the pinned Three binding ABI.

On standard Metal the precompile reply reports device capabilities before
compilation finishes. The ordered worker compiles the exact sources into its
device cache before processing the next request. Any outstanding compile time
can therefore appear in the first render round trip. Matrix mode still waits
for subgroup validation before replying.

Byte one of the precompile reply advertises compact uploads. When the graph
includes `uploadBytes`, offsets are relative to the expanded payload. While
the remaining payload is shorter than the remaining output, read three u32s
(literal word count, repeated word count, fill value), copy the literal words
that follow, then emit the repeated value. Copy the equal-length tail directly.
Older workers receive uncompressed packets.

Byte two advertises in-place pool growth on Metal software traversal.
The optional second stage marked `growAfterPreview` starts after returning
the preview. It adds slots from the pixel queue, keeping the first stage's
sample limit and live paths. Reaching that limit directly skips the growth
stage and proceeds to the regular adaptive classification.

A graph can opt into `sparseLighting` for packed OIDN replies. Tags `OIZN`
(preview) and `OIZH` (final) omit bitwise zero blocks across both RGBA16F
planes. Each remaining run has a 16-byte header (little-endian byte offset,
byte length, eight reserved bytes) and literal bytes. Fill gaps with zeros.
Dense frames retain the original tags and layout.

For an A/B test, start the worker with `MODA_METAL_OIDN_MATRIX=1`.
A compatible Apple Metal device advertises FP32 8×8 cooperative matrices
in byte zero of the 32-byte precompile reply after confirming 32-lane
subgroups. The renderer then pairs matrix convolutions with the matching
weight layout. Leave this unset for the standard Metal convolution path.
The option does not change traversal selection or browser rendering.

Set `MODA_WAVEFRONT_PROFILE` to a writable JSONL file path before starting
a worker to time each dispatch on adapters with in-pass timestamp queries.
Each appended row reports GPU time by program in `kernels_ms` and batch
wall time, output bytes and progress in `batch`. Identical programs share
the first label. The frame timings separate encoding and submission
(`frame_submit_ms`) from the wait for mapped results (`frame_wait_map_ms`).
The wait includes GPU denoising and copies. Writing the mapped payload
to the pipe is timed separately in `frame_write_ms`. OIDN dispatches appear under
`oidn-*` in GPU timings. Browser work and graph setup are excluded.
Leave the variable unset for normal rendering.

The `--candidates` protocol is retained for isolated traversal tests and
adapter timing. Other capable adapters outside the Windows RTX and Apple M-series (M1/M2 BVH, M3+ Ray Query when available)
rules compare three timings per backend after warmup on 4096 centroid rays.
Run `node --test native/candidates.test.js` after a release build.

## Standalone offline renderer

This experimental Three.js renderer runs complete paths on one native device.
Rust owns acceleration structures, buffers, compute passes, accumulation and
optional filtering. A Node session uploads one immutable scene, sends a small
camera and sampling block for each view, and reads one linear RGBA32F frame.
The standalone protocol and shader are separate from the ERP WaveFront worker.
Standard browsers retain the Studio WebGPU pipeline.

## Run

From the fork root, install Node dependencies and build the release binary.
The Node entry points use the release build, including during tests.

```sh
npm ci --ignore-scripts
cargo build --locked --release --manifest-path native/Cargo.toml
node --test native/ray-query.test.js
node native/example.js
```

```js
import { openNativeRenderer } from './native/renderNative.js';

const renderer = await openNativeRenderer( scene, camera, {
    width: 640, height: 480, samples: 32, bounces: 8,
    backend: 'bvh', denoise: true, seed: 17,
} );
try {
    const image = await renderer.render();
    const second = await renderer.render( { view: secondCamera, samples: 96 } );
} finally {
    renderer.close();
}
```

Use one call at a time. Match the camera aspect ratio to the frame. Reopen on
geometry, material, light or resolution changes. The synchronous
`renderNative(scene, camera, options)` convenience function starts a fresh
process for every frame. Use it only for offline tasks.

- `bvh` builds a 12-bin SAH tree on the CPU and traverses it in a GPU compute shader. It never requests Ray Query.
- `ray-query` requires wgpu's experimental Ray Query on Metal or Vulkan. It builds a single opaque BLAS with an identity TLAS instance. This mode fails explicitly if unavailable.
- `auto` uses BVH on Apple M1/M2 and when Ray Query is unavailable. Windows RTX adapters with Ray Query use it directly. Other capable adapters run both paths on the scene at up to 128 × 128 and 4 SPP. The lower median of three timed renders after warm-up wins. This excludes compilation and structure builds.

The native executable is intended for trusted local input. A 256-byte little-endian
uniform block precedes 80-byte world-space vertices and linear RGBA32F texels.
Both backends use one integrator and four samples per dispatch, including a
partial last dispatch. Each render resets accumulation and restarts the chosen
sample sequence. An optional separate centre ray supplies depth, normals and
albedo for a 5×5 cross-bilateral filter. The filter never feeds back into
accumulation. Output remains linear and top-down.

## Supported scenes

- Perspective pinhole camera, complete single-material meshes, two-sided opaque triangles and full shadow visibility. Bake enabled mesh transforms into the static scene. Material side and custom visibility rules are not reproduced.
- Standard diffuse and GGX metal, roughness floor 0.05, emissive surfaces, UV0 base color with bilinear clamp sampling. Supply an RGBA DataTexture (8-bit, half or float). No transparency, normal maps, instancing, extended physical lobes or arbitrary custom shaders.
- One rectangular emitter with MIS, constant background and optional unrotated equirectangular HDR DataTexture. Environment and emissive geometry are sampled by BSDF rays. Without an environment map, the background illuminates the scene.
- Up to 1,600,000 expanded vertices, 8,388,608 total texels including a reserved white texel, 1–32 bounces and 1–4096 samples. Device storage limits also apply. Start with small images to keep GPU workloads bounded.
- The separate `renderWebGPU` Ray Query adapter requires the experimental [Chromium Vulkan patch](https://github.com/willwaltz/webgpu-ray-tracing/tree/84756927fcb9f66cc3abe6bf88acee1efcc02c5d), both WGSL files and an explicitly enabled device. It is not part of the standard browser benchmark.

## Reproduce the comparison

See [M1 Pro measurements](bench/M1-PRO.md). From the fork root, with a sibling
Moda Studio checkout containing its installed WebGPU packages, SDK WASM and
Electron, run the following commands on macOS.

```sh
node native/bench/run.js
node native/bench/build-web.cjs ../moda-studio
../moda-studio/node_modules/electron/dist/Electron.app/Contents/MacOS/Electron native/bench/electron.cjs
node native/bench/report.js
```

The native run also emits the exact packed tree and reordered mesh used by
the standard WebGPU control. The isolated Electron harness runs a local page
without ERP preload, authentication or a server. Results are written under
`native/target/bench`. The report compares unquantized display RGB using the
same Reinhard and sRGB transforms and exports PNGs plus raw timings and errors.
