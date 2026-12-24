# Experimental Three.js Ray Query path tracer

This standalone, single-frame experiment accepts Three.js scenes. Both entry points
use the same [scene layout](../src/webgpu/ray-query/packScene.js) and
[WGSL integrator](../src/webgpu/ray-query/path-trace.wgsl). It leaves
`WebGPUPathTracer`, its wavefront queues and the software BVH unchanged.

## Native wgpu

Run from the repository root with Node.js, Rust and a Metal or Vulkan adapter
advertising [EXPERIMENTAL_RAY_QUERY](https://docs.rs/wgpu/31.0.1/wgpu/struct.Features.html#associatedconstant.EXPERIMENTAL_RAY_QUERY).
Use trusted local scenes only. The Rust binary opts into experimental GPU APIs.

```sh
npm ci --ignore-scripts
cargo build --locked --manifest-path native/Cargo.toml
node --test native/ray-query.test.js
node native/example.js
```

The example writes `ray-query.png` in the current directory. To render an existing
scene from Node.js, use the synchronous offline entry point.

```js
import { renderNative } from './native/renderNative.js';

const pixels = renderNative( scene, camera, { width: 640, height: 480, samples: 32, bounces: 4 } );
```

The adapter launches one local process per frame. Rebuild after changing the shader
or binary layout. The process reads a 224-byte uniform block and non-indexed
64-byte vertices from stdin and returns linear RGBA float32 pixels on stdout.

## Patched Chromium

The browser adapter targets the [webgpu-ray-tracing patch](https://github.com/willwaltz/webgpu-ray-tracing/tree/84756927fcb9f66cc3abe6bf88acee1efcc02c5d)
for Dawn's Vulkan backend. It requires that build, a trusted origin explicitly
enabled for Ray Query and a dedicated browser profile. A native wgpu device
does not enable this feature in the browser.

```js
import { RAY_QUERY_FEATURE, renderWebGPU } from 'three-gpu-pathtracer/src/webgpu/ray-query/renderWebGPU.js';

const adapter = await navigator.gpu.requestAdapter();
if ( ! adapter?.features.has( RAY_QUERY_FEATURE ) ) throw new Error( 'Ray Query unavailable' );
const device = await adapter.requestDevice( { requiredFeatures: [ RAY_QUERY_FEATURE ] } );
const pixels = await renderWebGPU( device, scene, camera, { width: 640, height: 480, samples: 8, bounces: 3 } );
```

The caller owns the device. Serve the WGSL alongside the module or use a bundler
that resolves `new URL( ..., import.meta.url )`. Both paths return a top-down,
linear RGBA `Float32Array`. Match the camera aspect to the output dimensions.
Keep frame sizes and sample counts small enough for a single compute dispatch.

## Scope

- Each frame bakes visible triangle meshes in world space into one opaque BLAS
  and an identity TLAS instance. No software BVH is built on this path.
- The pinhole camera uses the projection for ray direction. Near/far clipping,
  depth of field and orthographic projection are outside this prototype.
- Use a single opaque, untextured MeshStandardMaterial per mesh. Shading uses
  interpolated normals, color, metalness, roughness and emission. Triangles are
  two-sided and always cast shadows. All materials use a minimum roughness of
  0.05. Instancing, texture maps, transparency and extended physical lobes are
  outside the supported subset.
- Lighting supports one rectangular area light, constant background radiance
  and emissive meshes. The integrator combines diffuse and GGX sampling with
  area light sampling using multiple importance sampling. Emissive meshes and
  the background are sampled by BSDF rays. The bounce limit counts surface
  interactions. Output has no denoising or tone mapping.
