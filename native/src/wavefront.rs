// Studio supplies the resolved Three/WASM programs, bindings and dispatch
// order. All mutable path state belongs to this device for the whole capture.
use super::*;
use serde::Deserialize;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use wgpu::{Device, Queue, TextureFormat as Format, TextureUsages as Usage};

#[path = "wavefront_oidn.rs"]
mod oidn;

const STATS: u64 = 32;
const STEPS: usize = 32;
// A few long paths can outlive the first two-sample motion batch.
// Recheck completion before charging the full slot pool another 32 passes.
const MOTION_TAIL_STEPS: usize = 4;
// Keep the first preview and profiling boundaries intact. Once lighting is
// visible, amortize the Metal counter read across two dispatch sequences.
const METAL_LIGHTING_STEPS: usize = 2 * STEPS;

#[derive(Deserialize)]
struct Graph {
    #[serde(default, rename = "sparseLighting")]
    sparse_lighting: bool,
    #[serde(default, rename = "motionLighting")]
    motion_lighting: bool,
    #[serde(rename = "uploadBytes")]
    upload_bytes: Option<usize>,
    #[serde(default)]
    timing: bool,
    oidn: Option<oidn::FilterGraph>,
    #[serde(rename = "oidnUpdate")]
    oidn_update: Option<oidn::View>,
    resources: Vec<Resource>,
    programs: Option<Vec<String>>,
    geometry: Option<usize>,
    #[serde(default)]
    labels: Vec<String>,
    commands: Vec<Command>,
    stages: Vec<Stage>,
    counters: usize,
    queue: usize,
    adaptive: bool,
    output: usize,
    diffuse: Option<usize>,
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Resource {
    Uniform {
        size: usize,
        offset: usize,
    },
    Storage {
        size: usize,
        reuse: Option<usize>,
        #[serde(default)]
        immutable: bool,
        offset: Option<usize>,
    },
    Mesh,
    Atlas {
        reuse: usize,
        pages: Vec<[u32; 5]>,
        offset: usize,
    },
    Sampler {
        wrap: [u32; 3],
        min: u32,
        mag: u32,
    },
    Texture {
        #[serde(default)]
        atlas: bool,
        format: String,
        width: u32,
        height: u32,
        layers: u32,
        levels: u32,
        dimension: String,
        array: bool,
        storage: bool,
        offset: Option<usize>,
        reuse: Option<usize>,
    },
}
#[derive(Deserialize)]
struct Command {
    program: usize,
    groups: Vec<Vec<usize>>,
    indirect: Option<usize>,
    grid: Option<[u32; 3]>,
}
#[derive(Deserialize)]
struct Stage {
    #[serde(default, rename = "growAfterPreview")]
    grow_after_preview: bool,
    begin: usize,
    #[serde(rename = "loopStart")]
    loop_start: usize,
    tally: usize,
    end: usize,
    limit: u32,
    slots: Vec<(usize, u64)>,
    capacity: u32,
}

#[derive(Clone)]
enum Binding {
    Buffer(wgpu::Buffer),
    Texture(wgpu::Texture, wgpu::TextureView),
    // A writable print atlas belongs to one session, never the shared content cache.
    Atlas(wgpu::Texture, wgpu::TextureView),
    Sampler(wgpu::Sampler),
}
impl Binding {
    fn resource(&self) -> wgpu::BindingResource<'_> {
        match self {
            Self::Buffer(b) => b.as_entire_binding(),
            Self::Texture(_, v) | Self::Atlas(_, v) => wgpu::BindingResource::TextureView(v),
            Self::Sampler(s) => wgpu::BindingResource::Sampler(s),
        }
    }
    fn buffer(&self) -> Result<&wgpu::Buffer> {
        if let Self::Buffer(b) = self {
            Ok(b)
        } else {
            Err("Expected buffer".into())
        }
    }
    fn texture(&self) -> Result<&wgpu::Texture> {
        if let Self::Texture(t, _) | Self::Atlas(t, _) = self {
            Ok(t)
        } else {
            Err("Expected texture".into())
        }
    }
}

#[derive(Clone)]
struct Program {
    pipeline: wgpu::ComputePipeline,
    query: bool,
    used: Vec<(usize, usize)>,
}
struct Geometry {
    vertices: Vec<u8>,
    mesh: wgpu::Buffer,
    tlas: wgpu::Tlas,
}

// Only immutable scene inputs and filter weights are shared across sessions. Compare exact
// bytes and layout, never renderer-owned IDs or approximate keys.
struct CachedResource {
    bytes: Vec<u8>,
    array: bool,
    binding: Binding,
}
const CACHE_BUDGET: usize = 96 << 20;
const PIPELINE_LIMIT: usize = 128;
struct Gpu {
    device: Device,
    queue: Queue,
    query: bool,
    cache: VecDeque<CachedResource>,
    cache_bytes: usize,
    last_geometry: Option<Arc<Geometry>>,
    pipelines: HashMap<String, Program>,
    preview_pipeline: std::sync::OnceLock<wgpu::ComputePipeline>,
}

impl Gpu {
    fn geometry(
        &mut self,
        vertices: Vec<u8>,
        sessions: &HashMap<u32, Session>,
    ) -> Option<Arc<Geometry>> {
        if !self.query {
            return None;
        }
        if let Some(found) = self
            .last_geometry
            .iter()
            .chain(sessions.values().filter_map(|s| s.geometry.as_ref()))
            .find(|g| g.vertices == vertices)
        {
            return Some(found.clone());
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mesh = self.device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: &vertices,
            usage: BufferUsages::STORAGE | BufferUsages::BLAS_INPUT,
        });
        let tlas = build_as(
            &self.device,
            &mut encoder,
            &mesh,
            16,
            wgpu::AccelerationStructureGeometryFlags::empty(),
        );
        self.queue.submit([encoder.finish()]);
        let result = Arc::new(Geometry {
            vertices,
            mesh,
            tlas,
        });
        // A one-triangle Apple session probe must not evict a full cached AS.
        const TRIANGLE_BYTES: usize = 3 * 16;
        if result.vertices.len() > TRIANGLE_BYTES {
            self.last_geometry = Some(result.clone());
        }
        Some(result)
    }

    fn reuse(&mut self, i: usize) -> Binding {
        let entry = self.cache.remove(i).unwrap();
        let binding = entry.binding.clone();
        self.cache.push_back(entry);
        binding
    }

    fn remember(&mut self, bytes: &[u8], array: bool, binding: &Binding) {
        while self.cache_bytes + bytes.len() > CACHE_BUDGET {
            self.cache_bytes -= self.cache.pop_front().unwrap().bytes.len();
        }
        self.cache_bytes += bytes.len();
        self.cache.push_back(CachedResource {
            array,
            bytes: bytes.to_vec(),
            binding: binding.clone(),
        });
    }

    fn bind(
        &mut self,
        geometry: Option<&Geometry>,
        resource: Resource,
        data: &[u8],
        previous: &[Binding],
        clear: Option<&mut wgpu::CommandEncoder>,
    ) -> Result<Binding> {
        let buffer = |size: usize, offset: Option<usize>, usage: BufferUsages| -> Result<Binding> {
            let limits = self.device.limits();
            let limit = if usage.contains(BufferUsages::UNIFORM) {
                u64::from(limits.max_uniform_buffer_binding_size)
            } else {
                limits.max_storage_buffer_binding_size
            };
            if size == 0 || size as u64 > limit.min(limits.max_buffer_size) || size % 4 != 0 {
                return Err("Invalid WaveFront buffer".into());
            }
            let b = if let Some(start) = offset {
                self.device.create_buffer_init(&BufferInitDescriptor {
                    label: None,
                    contents: data
                        .get(start..start.checked_add(size).ok_or("Buffer overflow")?)
                        .ok_or("Truncated buffer")?,
                    usage,
                })
            } else {
                let usage = if clear.is_some() {
                    usage | BufferUsages::COPY_DST
                } else {
                    usage
                };
                let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: size as u64,
                    usage,
                    mapped_at_creation: false,
                });
                if let Some(encoder) = clear {
                    encoder.clear_buffer(&buffer, 0, None);
                }
                buffer
            };
            Ok(Binding::Buffer(b))
        };
        match resource {
            Resource::Mesh => Ok(Binding::Buffer(
                geometry.ok_or("Missing BLAS")?.mesh.clone(),
            )),
            Resource::Uniform { size, offset } => buffer(
                size,
                Some(offset),
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            ),
            Resource::Storage {
                size,
                reuse: Some(i),
                offset: None,
                ..
            } => {
                let b = previous.get(i).ok_or("Missing scene buffer")?.buffer()?;
                if b.size() != size as u64 || !b.usage().contains(BufferUsages::STORAGE) {
                    return Err("Invalid scene buffer reuse".into());
                }
                Ok(Binding::Buffer(b.clone()))
            }
            Resource::Storage {
                size,
                offset,
                immutable,
                ..
            } => {
                let usage = BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_SRC;
                if let Some(start) = offset.filter(|_| immutable && size <= CACHE_BUDGET) {
                    let bytes = data
                        .get(start..)
                        .and_then(|rest| rest.get(..size))
                        .ok_or("Truncated buffer")?;
                    if let Some(i) = self.cache.iter().position(|entry| {
                        matches!(entry.binding, Binding::Buffer(_)) && entry.bytes == bytes
                    }) {
                        return Ok(self.reuse(i));
                    }
                    let binding = buffer(size, offset, usage)?;
                    self.remember(bytes, false, &binding);
                    Ok(binding)
                } else {
                    buffer(size, offset, usage)
                }
            }
            Resource::Sampler { wrap, min, mag } => {
                let [u, v, w] = wrap.map(|m| match m {
                    1000 => wgpu::AddressMode::Repeat,
                    1002 => wgpu::AddressMode::MirrorRepeat,
                    _ => wgpu::AddressMode::ClampToEdge,
                });
                let filter = |n| {
                    if n >= 1006 {
                        wgpu::FilterMode::Linear
                    } else {
                        wgpu::FilterMode::Nearest
                    }
                };
                Ok(Binding::Sampler(self.device.create_sampler(
                    &wgpu::SamplerDescriptor {
                        address_mode_u: u,
                        address_mode_v: v,
                        address_mode_w: w,
                        mag_filter: filter(mag),
                        min_filter: filter(min),
                        mipmap_filter: if matches!(min, 1005 | 1008) {
                            wgpu::MipmapFilterMode::Linear
                        } else {
                            wgpu::MipmapFilterMode::Nearest
                        },
                        ..Default::default()
                    },
                )))
            }
            Resource::Atlas {
                reuse,
                pages,
                offset,
            } => {
                let Some(binding @ Binding::Atlas(texture, _)) = previous.get(reuse) else {
                    return Err("Missing private atlas".into());
                };
                let patches = atlas_patch(data, offset, &pages, texture.size())?;
                for (origin, size, pixels) in patches {
                    let mut dst = texture.as_image_copy();
                    dst.origin = origin;
                    self.queue.write_texture(
                        dst,
                        pixels,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some((size.width * 4).next_multiple_of(256)),
                            rows_per_image: Some(size.height),
                        },
                        size,
                    );
                }
                Ok(binding.clone())
            }
            Resource::Texture {
                atlas,
                format,
                width,
                height,
                layers,
                levels,
                dimension,
                array,
                storage,
                offset,
                reuse,
            } => {
                if let Some(i) = reuse {
                    return Ok(previous.get(i).ok_or("Missing cached texture")?.clone());
                }
                if atlas
                    && (storage
                        || !array
                        || levels != 1
                        || dimension != "2d"
                        || format != "rgba8unorm")
                {
                    return Err("Invalid private atlas layout".into());
                }
                let format = match format.as_str() {
                    "rgba32float" => Format::Rgba32Float,
                    "r32uint" => Format::R32Uint,
                    "r32float" => Format::R32Float,
                    "rg32float" => Format::Rg32Float,
                    "rgba16float" => Format::Rgba16Float,
                    "rg16float" => Format::Rg16Float,
                    "r16float" => Format::R16Float,
                    "rgba8unorm" => Format::Rgba8Unorm,
                    "rgba8unorm-srgb" => Format::Rgba8UnormSrgb,
                    "rg8unorm" => Format::Rg8Unorm,
                    "r8unorm" => Format::R8Unorm,
                    _ => return Err(format!("Unsupported texture {format}").into()),
                };
                let dimension = if dimension == "3d" {
                    wgpu::TextureDimension::D3
                } else {
                    wgpu::TextureDimension::D2
                };
                let size = wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: layers,
                };
                let mut source = None;
                if !storage {
                    let start = offset.ok_or("Missing sampled texture")?;
                    if levels > size.max_mips(dimension) {
                        return Err("Invalid mip count".into());
                    }
                    let mut end = start;
                    for mip in 0..levels {
                        let e = size.mip_level_size(mip, dimension);
                        let pitch = (u64::from(e.width)
                            * u64::from(format.block_copy_size(None).unwrap()))
                        .next_multiple_of(256);
                        end = pitch
                            .checked_mul(e.height.into())
                            .and_then(|n| n.checked_mul(e.depth_or_array_layers.into()))
                            .and_then(|n| end.checked_add(n as usize))
                            .ok_or("Texture overflow")?;
                    }
                    let bytes = data.get(start..end).ok_or("Missing mip data")?;
                    if !atlas
                        && let Some(i) = self.cache.iter().position(|entry| {
                            let Binding::Texture(t, _) = &entry.binding else {
                                return false;
                            };
                            entry.array == array
                                && t.format() == format
                                && t.dimension() == dimension
                                && t.size() == size
                                && t.mip_level_count() == levels
                                && entry.bytes == bytes
                        })
                    {
                        return Ok(self.reuse(i));
                    }
                    if !atlas && bytes.len() <= CACHE_BUDGET {
                        source = Some(bytes);
                    }
                }
                let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size,
                    mip_level_count: if storage { 1 } else { levels },
                    sample_count: 1,
                    dimension,
                    format,
                    usage: if storage {
                        Usage::STORAGE_BINDING | Usage::TEXTURE_BINDING | Usage::COPY_SRC
                    } else {
                        Usage::TEXTURE_BINDING | Usage::COPY_DST
                    },
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                if let Some(mut start) = offset {
                    for mip in 0..levels {
                        let extent = size.mip_level_size(mip, dimension);
                        let row = (extent.width * format.block_copy_size(None).unwrap())
                            .next_multiple_of(256);
                        let len = row as usize
                            * extent.height as usize
                            * extent.depth_or_array_layers as usize;
                        let end = start.checked_add(len).ok_or("Texture overflow")?;
                        let mut dst = texture.as_image_copy();
                        dst.mip_level = mip;
                        self.queue.write_texture(
                            dst,
                            data.get(start..end).ok_or("Missing texture data")?,
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(row),
                                rows_per_image: Some(extent.height),
                            },
                            extent,
                        );
                        start = end;
                    }
                }
                let view = texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: array.then_some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                });
                if atlas {
                    return Ok(Binding::Atlas(texture, view));
                }
                let binding = Binding::Texture(texture, view);
                if let Some(bytes) = source {
                    self.remember(bytes, array, &binding);
                }
                Ok(binding)
            }
        }
    }

    // Front-load independent pipeline compilations. The cache is shared by both
    // sessions, while validation scopes belong to the compiling thread.
    fn programs(&mut self, sources: Vec<String>) -> Result<Vec<Program>> {
        let mut missing: Vec<_> = sources
            .iter()
            .filter(|s| !self.pipelines.contains_key(*s))
            .collect();
        if !missing.is_empty() {
            let workers = if cfg!(target_os = "macos") || cfg!(windows) {
                4
            } else {
                1
            };
            // A pair of large adjacent traversal programs used to serialize
            // in one chunk. Start the longest sources first on separate workers.
            // The cache key remains the complete source, independent of job order.
            if workers > 1 {
                missing.sort_unstable_by_key(|s| std::cmp::Reverse((s.len(), s.as_str())));
                missing.dedup();
            }
            let device = &self.device;
            let query = self.query;
            let compile = |first: usize| {
                missing
                    .iter()
                    .skip(first)
                    .step_by(workers)
                    .map(|source| {
                        Self::compile(device, query, source)
                            .map(|program| ((*source).clone(), program))
                            .map_err(|e| e.to_string())
                    })
                    .collect::<std::result::Result<Vec<_>, String>>()
            };
            let compiled = if workers == 1 || missing.len() == 1 {
                compile(0)?
            } else {
                std::thread::scope(|scope| {
                    let jobs: Vec<_> = (1..workers.min(missing.len()))
                        .map(|first| scope.spawn(move || compile(first)))
                        .collect();
                    let mut programs = compile(0)?;
                    for job in jobs {
                        programs.extend(job.join().map_err(|_| "GPU compiler thread failed")??);
                    }
                    Ok::<_, String>(programs)
                })?
            };
            if self.pipelines.len() + missing.len() > PIPELINE_LIMIT {
                self.pipelines.retain(|key, _| sources.contains(key));
            }
            self.pipelines.extend(compiled);
        }
        Ok(sources.iter().map(|s| self.pipelines[s].clone()).collect())
    }

    fn compile(device: &Device, hardware: bool, source: &str) -> Result<Program> {
        let query = hardware
            && (source.contains("fn raycastFirstHit(") || source.contains("fn raycastShadow("));
        let code = if query {
            query_shader(source)?
        } else {
            source.to_owned()
        };
        // Naga accepts subgroup builtins via device features. Its WGSL frontend
        // does not accept the browser's enable directive. Reflect live bindings
        // because Three emits extra samplers for textureLoad-only textures.
        use wgpu::naga::{
            front::wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let code = code.replace("enable subgroups;", "");
        let ir = wgsl::parse_str(&code).map_err(|e| e.emit_to_string(&code))?;
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&ir)
            .map_err(|e| e.emit_to_string(&code))?;
        if ir.entry_points.len() != 1 || ir.entry_points[0].name != "main" {
            return Err("Expected one Studio compute entry point".into());
        }
        let entry = info.get_entry_point(0);
        let used = ir
            .global_variables
            .iter()
            .filter_map(|(id, v)| {
                let b = v.binding.as_ref()?;
                (!entry[id].is_empty()).then_some((b.group as usize, b.binding as usize))
            })
            .collect();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Studio WaveFront"),
            source: wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(ir)),
        });
        if pollster::block_on(scope.pop()).is_some() {
            return Err(format!(
                "Studio WGSL {:?}",
                pollster::block_on(module.get_compilation_info()).messages
            )
            .into());
        }
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Program {
            pipeline,
            query,
            used,
        })
    }
}

fn query_shader(source: &str) -> Result<String> {
    let init = if source.contains("fn raycastShadow(") {
        "initShadowCull"
    } else {
        "initFirstHitCull"
    };
    let start = source
        .find(&format!("{init}();"))
        .ok_or("Missing Studio ray initializer")?
        + init.len()
        + 3;
    let end = source[start..]
        .find(&format!("fn {init}("))
        .ok_or("Missing Studio traversal boundary")?
        + start;
    let mut code = format!(
        "enable wgpu_ray_query;\n{}\n{}\n{}\n@group(1) @binding(0) var studioScene: acceleration_structure;",
        &source[..start],
        include_str!("wavefront-query.wgsl"),
        &source[end..]
    );
    if !code.contains("array< BVHNode >") {
        return Err("Unexpected Studio BVH layout".into());
    }
    code = code.replace("array< BVHNode >", "array<vec4u>");
    Ok(code)
}

struct Dispatch {
    program: usize,
    pipeline: wgpu::ComputePipeline,
    groups: Vec<wgpu::BindGroup>,
    grid: Option<[u32; 3]>,
    indirect: Option<wgpu::Buffer>,
}
impl Dispatch {
    fn encode(&self, pass: &mut wgpu::ComputePass<'_>) -> Result<()> {
        pass.set_pipeline(&self.pipeline);
        for (i, group) in self.groups.iter().enumerate() {
            pass.set_bind_group(i as u32, group, &[])
        }
        if let Some(buffer) = &self.indirect {
            pass.dispatch_workgroups_indirect(buffer, 0)
        } else {
            let [x, y, z] = self.grid.ok_or("Missing dispatch size")?;
            pass.dispatch_workgroups(x, y, z)
        }
        Ok(())
    }
}
struct LightingPreview {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    packed: wgpu::Buffer,
}
impl LightingPreview {
    fn pipeline(device: &Device) -> wgpu::ComputePipeline {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Lighting preview"),
            source: wgpu::ShaderSource::Wgsl(include_str!("lighting-preview.wgsl").into()),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Pack lighting"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }
    fn new(gpu: &Gpu, planes: &[wgpu::Texture], bytes: u32) -> Self {
        let device = &gpu.device;
        let pipeline = gpu
            .preview_pipeline
            .get_or_init(|| Self::pipeline(device))
            .clone();
        let packed = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.into(),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let view = |i: usize| planes[i].create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view(0)),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view(1)),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: packed.as_entire_binding(),
                },
            ],
        });
        Self {
            pipeline,
            group,
            packed,
        }
    }
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Buffer,
        size: wgpu::Extent3d,
    ) {
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&self.packed, 0, frame, 0, self.packed.size());
    }
}

// Skip only bitwise zero blocks. In particular signed zero, NaNs and the
// boundary between the two lighting planes do not receive special treatment.
fn sparse_lighting(data: &[u8]) -> Option<Vec<u8>> {
    const BLOCK: usize = 256;
    let mut runs = Vec::new();
    let mut start = None;
    let mut size = 0;
    for (i, bytes) in data.chunks(BLOCK).enumerate() {
        if bytes != &[0; BLOCK][..bytes.len()] {
            start.get_or_insert(i * BLOCK);
        } else if let Some(begin) = start.take() {
            runs.push(begin..i * BLOCK);
            size += 16 + i * BLOCK - begin;
        }
    }
    if let Some(begin) = start {
        runs.push(begin..data.len());
        size += 16 + data.len() - begin;
    }
    // Only allocate and copy when the bridge can save at least a quarter.
    if size > data.len() * 3 / 4 {
        return None;
    }
    let mut result = Vec::with_capacity(size);
    for run in runs {
        result.extend_from_slice(&(run.start as u32).to_le_bytes());
        result.extend_from_slice(&(run.len() as u32).to_le_bytes());
        result.extend_from_slice(&[0; 8]);
        result.extend_from_slice(&data[run]);
    }
    Some(result)
}

struct Plan {
    sparse_lighting: bool,
    motion_lighting: bool,
    timing: bool,
    filter: Option<oidn::Filter>,
    programs: Vec<Program>,
    preview: Option<LightingPreview>,
    resources: Vec<Binding>,
    commands: Vec<Dispatch>,
    stages: Vec<Stage>,
    stage: usize,
    started: bool,
    active: u32,
    counters: wgpu::Buffer,
    queue: wgpu::Buffer,
    stats: wgpu::Buffer,
    planes: Vec<wgpu::Texture>,
    frame: Option<wgpu::Buffer>,
    adaptive: bool,
}
fn staging(device: &Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
pub(super) fn map(device: &Device, buffer: &wgpu::Buffer) -> Result<()> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |res| tx.send(res).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    Ok(())
}
fn dispatches(
    gpu: &Gpu,
    geometry: Option<&Geometry>,
    list: &[Command],
    programs: &[Program],
    resources: &[Binding],
) -> Result<Vec<Dispatch>> {
    let get = |i: usize| resources.get(i).ok_or("Invalid resource index");
    let mut commands = Vec::new();
    for cmd in list {
        let Program {
            pipeline,
            query,
            used,
        } = programs.get(cmd.program).ok_or("Invalid program")?;
        let mut groups = Vec::new();
        for (i, ids) in cmd.groups.iter().enumerate() {
            let entries = ids
                .iter()
                .enumerate()
                .filter(|(j, _)| used.contains(&(i, *j)))
                .map(|(j, &id)| {
                    Ok(wgpu::BindGroupEntry {
                        binding: j as u32,
                        resource: get(id)?.resource(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            groups.push(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(i as u32),
                entries: &entries,
            }));
        }
        if *query {
            groups.push(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(1),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: geometry.ok_or("Missing TLAS")?.tlas.as_binding(),
                }],
            }));
        }
        let indirect = if let Some(id) = cmd.indirect {
            Some(get(id)?.buffer()?.clone())
        } else {
            None
        };
        commands.push(Dispatch {
            program: cmd.program,
            pipeline: pipeline.clone(),
            groups,
            grid: cmd.grid,
            indirect,
        });
    }
    Ok(commands)
}
impl Plan {
    fn new(
        gpu: &mut Gpu,
        geometry: Option<&Geometry>,
        graph: Graph,
        data: &[u8],
        mut previous: Option<Self>,
    ) -> Result<Self> {
        if graph.stages.is_empty()
            || graph.stages.len() > 8
            || graph.commands.len() > 256
            || graph.resources.len() > 1024
            || graph.programs.as_ref().is_some_and(|p| p.len() > 64)
        {
            return Err("Invalid graph size".into());
        }
        let resources = graph
            .resources
            .into_iter()
            .map(|r| {
                gpu.bind(
                    geometry,
                    r,
                    data,
                    previous.as_ref().map_or(&[][..], |p| &p.resources[..]),
                    None,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let get = |i: usize| resources.get(i).ok_or("Invalid resource index");
        let previous_filter = previous.as_mut().and_then(|plan| plan.filter.take());
        let frame = previous.as_mut().and_then(|plan| plan.frame.take());
        let programs = match graph.programs {
            Some(sources) => gpu.programs(sources)?,
            None => previous.ok_or("Missing cached programs")?.programs,
        };
        if gpu.query && programs.iter().filter(|p| p.query).count() != 2 {
            return Err("Expected both Studio radiance and shadow Ray Query kernels".into());
        }
        let commands = dispatches(gpu, geometry, &graph.commands, &programs, &resources)?;
        let counters = get(graph.counters)?.buffer()?.clone();
        let queue = get(graph.queue)?.buffer()?.clone();
        let mut planes = vec![get(graph.output)?.texture()?.clone()];
        if let Some(i) = graph.diffuse {
            planes.push(get(i)?.texture()?.clone())
        }
        let size = planes[0].size();
        if planes
            .iter()
            .any(|t| t.size() != size || t.format() != Format::Rgba32Float)
            || size.depth_or_array_layers != 1
        {
            return Err("Invalid output planes".into());
        }
        let bytes = (size.width * 16).next_multiple_of(256) as u64
            * size.height as u64
            * planes.len() as u64;
        if bytes > gpu.device.limits().max_buffer_size || bytes + STATS + 16 > u32::MAX as u64 {
            return Err("Output too large".into());
        }
        for (i, stage) in graph.stages.iter().enumerate() {
            let setup = stage.loop_start.checked_sub(stage.begin);
            let invalid_setup = if stage.grow_after_preview {
                i != 1
                    || graph.stages.len() < 3
                    || setup != Some(1)
                    || stage.limit != graph.stages[0].limit
                    || stage.capacity <= graph.stages[0].capacity
                    || stage.capacity > size.width * size.height
            } else {
                i > 0 && setup != Some(3)
            };
            if invalid_setup
                || !(stage.begin <= stage.loop_start
                    && stage.loop_start < stage.tally
                    && stage.tally < stage.end
                    && stage.end <= commands.len())
            {
                return Err("Invalid stage".into());
            }
        }
        if graph.motion_lighting
            && (planes.len() != 2 || graph.oidn.is_some() || graph.oidn_update.is_some())
        {
            return Err("Expected two unfiltered motion planes".into());
        }
        Ok(Self {
            programs,
            filter: match (graph.oidn, graph.oidn_update) {
                (Some(graph), None) => {
                    drop(previous_filter);
                    Some(oidn::Filter::new(gpu, graph, &planes, data)?)
                }
                (None, Some(view)) => {
                    let mut filter = previous_filter.ok_or("Missing resident OIDN plan")?;
                    filter.update(gpu, view, &planes, data)?;
                    Some(filter)
                }
                (None, None) => None,
                _ => return Err("Multiple OIDN plans".into()),
            },
            preview: None,
            resources,
            commands,
            stages: graph.stages,
            stage: 0,
            started: false,
            active: size.width * size.height,
            counters,
            queue,
            stats: staging(&gpu.device, STATS),
            planes,
            frame,
            adaptive: graph.adaptive,
            timing: graph.timing,
            sparse_lighting: graph.sparse_lighting,
            motion_lighting: graph.motion_lighting,
        })
    }
    fn step(
        &mut self,
        gpu: &Gpu,
        mut profile: Option<&mut wavefront_profile::Profile>,
        target: u32,
        request: u32,
        plan_ms: f32,
        output: &mut impl Write,
    ) -> Result<()> {
        let group_start = Instant::now();
        let long_batch = request == 0
            && profile.is_none()
            && self
                .filter
                .as_ref()
                .is_some_and(|f| f.packed && f.samples == target)
            && !gpu.query
            && gpu.device.adapter_info().backend == wgpu::Backend::Metal;
        let mut batches = 0;
        let mut motion_tail = false;
        loop {
            batches += 1;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let started = Instant::now();
            let stage = &self.stages[self.stage];
            let encode = |mut timing: Option<&mut wavefront_profile::Profile>,
                          encoder: &mut wgpu::CommandEncoder,
                          range: std::ops::Range<usize>,
                          repeat: usize|
             -> Result<()> {
                let dispatches = (0..repeat).flat_map(|_| &self.commands[range.clone()]);
                if let Some(p) = timing.as_deref_mut().filter(|p| p.split_passes) {
                    for cmd in dispatches {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            timestamp_writes: Some(p.pass_writes(cmd.program)?),
                            ..Default::default()
                        });
                        cmd.encode(&mut pass)?;
                    }
                } else {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    for cmd in dispatches {
                        if let Some(p) = timing.as_deref_mut() {
                            p.start(&mut pass, cmd.program)?;
                        }
                        cmd.encode(&mut pass)?;
                        if let Some(p) = timing.as_deref() {
                            p.end(&mut pass);
                        }
                    }
                }
                Ok(())
            };
            if !self.started {
                let mut start = stage.begin;
                if self.stage > 0 && !stage.grow_after_preview {
                    // Classify and read only the active count before taking slots
                    // from the queue, exactly like Studio's _advanceAdaptiveStage.
                    start = stage.loop_start - 1;
                    encode(profile.as_deref_mut(), &mut encoder, stage.begin..start, 1)?;
                    encoder.copy_buffer_to_buffer(&self.queue, 4, &self.stats, 0, 4);
                    if let Some(p) = profile.as_deref() {
                        p.resolve(&mut encoder);
                    }
                    gpu.queue.submit([encoder.finish()]);
                    map(&gpu.device, &self.stats)?;
                    if let Some(p) = profile.as_deref_mut() {
                        p.collect(&gpu.device)?;
                    }
                    self.active = word(&self.stats.slice(..).get_mapped_range()?, 0);
                    self.stats.unmap();
                    let slots = self.active.min(stage.capacity).to_le_bytes();
                    for &(id, offset) in &stage.slots {
                        gpu.queue.write_buffer(
                            self.resources
                                .get(id)
                                .ok_or("Missing slot uniform")?
                                .buffer()?,
                            offset,
                            &slots,
                        );
                    }
                    encoder = gpu.device.create_command_encoder(&Default::default());
                }
                encode(
                    profile.as_deref_mut(),
                    &mut encoder,
                    start..stage.loop_start,
                    1,
                )?;
                self.started = true;
            }
            if self.active > 0 {
                encode(
                    profile.as_deref_mut(),
                    &mut encoder,
                    stage.loop_start..stage.tally,
                    if long_batch && batches == 1 {
                        METAL_LIGHTING_STEPS
                    } else if motion_tail {
                        MOTION_TAIL_STEPS
                    } else {
                        STEPS
                    },
                )?;
            }
            encode(
                profile.as_deref_mut(),
                &mut encoder,
                stage.tally..stage.end,
                1,
            )?;
            encoder.copy_buffer_to_buffer(&self.counters, 0, &self.stats, 0, 24);

            if let Some(p) = profile.as_deref() {
                p.resolve(&mut encoder);
            }
            gpu.queue.submit([encoder.finish()]);
            map(&gpu.device, &self.stats)?;
            if let Some(p) = profile.as_deref_mut() {
                p.collect(&gpu.device)?;
            }
            let mut stats = [0; STATS as usize];
            stats.copy_from_slice(&self.stats.slice(..).get_mapped_range()?);
            self.stats.unmap();
            let pixels = word(&stats, 4);
            if pixels == 0 {
                stats[..24].fill(0)
            }
            if self.active == 0 {
                stats[20..24].copy_from_slice(&self.stages.last().unwrap().limit.to_le_bytes());
            }
            let count = word(&stats, if self.adaptive { 5 } else { 0 });
            motion_tail = self.motion_lighting
                && count.checked_add(1) == Some(target)
                && u64::from(word(&stats, 2)) * 100 >= u64::from(pixels) * u64::from(target) * 99;
            stats[24..28].copy_from_slice(&stage.limit.to_le_bytes());
            // After the first preview only the added slots take pixels from
            // the existing queue. Keep live paths and the adaptive limit intact.
            let compact = (request >= 2 && count >= request && count < target)
                || (self.motion_lighting && count >= target);
            if self.adaptive
                && let Some(next) = self.stages.get(self.stage + 1)
            {
                if count >= stage.limit {
                    self.stage += 1 + usize::from(next.grow_after_preview);
                    self.started = false;
                } else if compact && next.grow_after_preview {
                    self.stage += 1;
                    self.started = false;
                }
            }
            if self.adaptive && count >= self.stages.last().unwrap().limit {
                self.active = 0;
            }
            stats[28..32].copy_from_slice(&self.active.to_le_bytes());
            let compute_ms = started.elapsed().as_secs_f64() * 1e3;
            // 0 = counts only, 1 = full presentation, >=2 = first sample
            // eligible for a packed lighting preview. Completion always wins.
            if compact && self.planes.len() != 2 {
                return Err("Lighting preview requires two planes".into());
            }
            let send = request == 1 || compact || count >= target;
            let size = self.planes[0].size();
            let row = size.width * 16;
            let pitch = row.next_multiple_of(256);
            let half = !compact
                && self.planes.len() == 2
                && self
                    .filter
                    .as_ref()
                    .is_some_and(|f| f.packed && target == f.samples);
            let bytes = if compact || (half && send) {
                row * size.height
            } else if send {
                row * size.height * self.planes.len() as u32
            } else {
                0
            };
            // Bound cancellation latency. Never skip a requested preview or
            // convergence check. Profiling retains individual dispatch intervals.
            if (self.filter.is_some() || self.motion_lighting)
                && !send
                && profile.is_none()
                && batches < if long_batch { 3 } else { 4 }
                && group_start.elapsed().as_millis() < 80
            {
                continue;
            }
            let filtered = self.filter.as_ref().is_some_and(|f| {
                compact || (count >= target && (self.planes.len() == 1 || target == f.samples))
            });
            let extra = 16 * (u32::from(filtered) + u32::from(self.timing));
            let write_header = |output: &mut dyn Write, length: u32| -> std::io::Result<()> {
                output.write_all(&(STATS as u32 + length + extra).to_le_bytes())?;
                output.write_all(&stats)
            };
            if !send {
                write_header(output, 0)?;
            }
            let mut wire_bytes = bytes;
            let filter_start = Instant::now();
            let mut filter_submit_ms = 0.0;
            let mut filter_mapped_ms = 0.0;
            let mut write_ms = 0.0;
            if send {
                // Packed lighting has no row padding and uses half the space of
                // two RGBA32F planes. Reuse the mapping across camera updates.
                let read_bytes = if compact || filtered {
                    u64::from(bytes)
                } else {
                    u64::from(pitch) * u64::from(size.height) * self.planes.len() as u64
                };
                let frame = match &self.frame {
                    Some(buffer) if buffer.size() == read_bytes => buffer,
                    _ => self.frame.insert(staging(&gpu.device, read_bytes)),
                };
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                if filtered {
                    self.filter.as_ref().unwrap().encode(
                        &mut encoder,
                        frame,
                        compact,
                        bytes,
                        profile.as_deref_mut(),
                    )?;
                    if let Some(p) = profile.as_deref() {
                        p.resolve(&mut encoder);
                    }
                } else if compact {
                    let preview = self
                        .preview
                        .get_or_insert_with(|| LightingPreview::new(gpu, &self.planes, bytes));
                    preview.encode(&mut encoder, frame, size);
                } else {
                    for (i, plane) in self.planes.iter().enumerate() {
                        encoder.copy_texture_to_buffer(
                            plane.as_image_copy(),
                            wgpu::TexelCopyBufferInfo {
                                buffer: frame,
                                layout: wgpu::TexelCopyBufferLayout {
                                    offset: i as u64 * pitch as u64 * size.height as u64,
                                    bytes_per_row: Some(pitch),
                                    rows_per_image: None,
                                },
                            },
                            size,
                        );
                    }
                }
                gpu.queue.submit([encoder.finish()]);
                if profile.is_some() {
                    filter_submit_ms = filter_start.elapsed().as_secs_f64() * 1e3;
                }
                map(&gpu.device, frame)?;
                if profile.is_some() {
                    filter_mapped_ms = filter_start.elapsed().as_secs_f64() * 1e3;
                }
                if filtered {
                    if let Some(p) = profile.as_deref_mut() {
                        p.collect(&gpu.device)?;
                    }
                }
                {
                    let mapped = frame.slice(..).get_mapped_range()?;
                    let filter_ms = filter_start.elapsed().as_secs_f32() * 1000.0;
                    let sparse = if self.sparse_lighting && filtered && (compact || half) {
                        sparse_lighting(&mapped[..bytes as usize])
                    } else {
                        None
                    };
                    if let Some(payload) = &sparse {
                        wire_bytes = payload.len() as u32;
                    }
                    write_header(output, wire_bytes)?;
                    if filtered {
                        output.write_all(match (half, sparse.is_some()) {
                            (true, true) => b"OIZH",
                            (false, true) => b"OIZN",
                            (true, false) => b"OIDH",
                            (false, false) => b"OIDN",
                        })?;
                        output.write_all(&filter_ms.to_le_bytes())?;
                        output.write_all(&size.width.to_le_bytes())?;
                        output.write_all(&size.height.to_le_bytes())?;
                    }
                    let write_start = profile.as_ref().map(|_| Instant::now());
                    if compact || filtered {
                        output.write_all(sparse.as_deref().unwrap_or(&mapped[..bytes as usize]))?;
                    } else if pitch == row {
                        output.write_all(&mapped)?
                    } else {
                        for line in mapped.chunks_exact(pitch as usize) {
                            output.write_all(&line[..row as usize])?
                        }
                    }
                    if let Some(start) = write_start {
                        write_ms = start.elapsed().as_secs_f64() * 1e3;
                    }
                }
                frame.unmap();
            }
            // Keep counts and frame payloads aligned. Step time includes writes
            // to the pipe, but excludes graph creation and the final flush.
            if self.timing {
                let step_ms = group_start.elapsed().as_secs_f32() * 1000.0;
                let backend = match gpu.device.adapter_info().backend {
                    wgpu::Backend::Metal => 1u32,
                    wgpu::Backend::Vulkan => 2,
                    _ => 0,
                };
                output.write_all(b"TIME")?;
                output.write_all(&backend.to_le_bytes())?;
                output.write_all(&plan_ms.to_le_bytes())?;
                output.write_all(&step_ms.to_le_bytes())?;
            }
            output.flush()?;
            if let Some(p) = profile {
                p.log(serde_json::json!({
                    "size": [size.width, size.height], "compute_ms": compute_ms,
                    "wall_ms": started.elapsed().as_secs_f64() * 1e3,
                    "bytes": bytes, "wire_bytes": wire_bytes, "target": target, "min": count, "stage": stage.limit,
                    "active": self.active, "capacity": stage.capacity,
                    "frame_submit_ms": filter_submit_ms, "frame_write_ms": write_ms,
                    "frame_wait_map_ms": filter_mapped_ms - filter_submit_ms,
                }))?;
            }
            return Ok(());
        }
    }
}

// Offsets in the graph always refer to the original byte stream. A record
// contains two word counts, a repeated four-byte value and its literal prefix.
// Once both tails have equal length the remaining bytes are all literals.
fn unpack_uploads(mut src: &[u8], size: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0; size];
    let mut dst = &mut bytes[..];
    while src.len() < dst.len() {
        let header = src.get(..12).ok_or("Truncated upload record")?;
        let literals = word(header, 0) as usize * 4;
        let count = word(header, 1) as usize * 4;
        src = &src[12..];
        if count < 256 || literals > src.len() || literals + count > dst.len() {
            return Err("Invalid upload record".into());
        }
        dst[..literals].copy_from_slice(&src[..literals]);
        dst[literals..literals + count]
            .as_chunks_mut::<4>()
            .0
            .fill(header[8..12].try_into()?);
        src = &src[literals..];
        dst = &mut dst[literals + count..];
    }
    if src.len() != dst.len() {
        return Err("Invalid upload tail".into());
    }
    dst.copy_from_slice(src);
    Ok(bytes)
}

const OPEN: u32 = 1;
const STEP: u32 = 2;
const CLOSE: u32 = 3;
struct Session {
    geometry: Option<Arc<Geometry>>,
    plan: Option<Plan>,
    labels: Vec<String>,
}
pub(super) const BUDGET: u32 = 4;
pub(super) fn command(input: &mut impl Read) -> Result<(u32, u32)> {
    let mut header = [0; 8];
    input.read_exact(&mut header)?;
    Ok((word(&header, 0), word(&header, 1)))
}

pub(super) fn first_open(
    mut cmd: (u32, u32),
    adapter: &wgpu::Adapter,
    query: bool,
    input: &mut impl Read,
    output: &mut impl Write,
) -> Result<u32> {
    while cmd == (BUDGET, 0) {
        budget::Budget::read(adapter, query).send(output)?;
        cmd = command(input)?;
    }
    if cmd.0 != OPEN || cmd.1 == 0 {
        return Err("Expected session open".into());
    }
    Ok(cmd.1)
}

pub fn run(
    adapter: &wgpu::Adapter,
    vertices: Vec<u8>,
    rt: bool,
    first: u32,
    mut input: impl Read,
    mut output: impl Write,
) -> Result<()> {
    let mut desc = wgpu::DeviceDescriptor::default();
    desc.required_features = adapter.features()
        & (wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | wgpu::Features::FLOAT32_FILTERABLE
            | wgpu::Features::SUBGROUP);
    let path = std::env::var_os("MODA_WAVEFRONT_PROFILE");
    if path.is_some() {
        desc.required_features |= wavefront_profile::features(&adapter);
    }
    desc.required_limits = adapter.limits();
    let info = adapter.get_info();
    let matrix_features = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX
        | wgpu::Features::COMPUTE_PIPELINE_SUBGROUP_SIZE;
    let matrix = std::env::var("MODA_METAL_OIDN_MATRIX").as_deref() == Ok("1")
        && info.backend == wgpu::Backend::Metal
        && info.name.starts_with("Apple ")
        && adapter.features().contains(matrix_features)
        && adapter.cooperative_matrix_properties().iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (8, 8, 8)
                && p.ab_type == wgpu::CooperativeScalarType::F32
                && p.cr_type == wgpu::CooperativeScalarType::F32
                && !p.saturating_accumulation
        });
    if matrix {
        desc.required_features |= matrix_features;
    }
    if rt {
        desc.required_features |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    }
    if rt || matrix {
        // SAFETY: selected only on adapters supporting this opt-in feature.
        desc.experimental_features = unsafe { wgpu::ExperimentalFeatures::enabled() };
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&desc))?;
    let mut profile = path
        .map(|path| wavefront_profile::Profile::new(&device, &queue, path))
        .transpose()?;
    let mut gpu = Gpu {
        device,
        queue,
        query: rt,
        cache: VecDeque::new(),
        cache_bytes: 0,
        last_geometry: None,
        pipelines: HashMap::new(),
        preview_pipeline: Default::default(),
    };
    let mut sessions = HashMap::new();
    let mut initial = Some(vertices);
    let mut limits = budget::Budget::read(adapter, rt);
    loop {
        let (op, id) = if initial.is_some() {
            (OPEN, first)
        } else if first == 0 {
            (STEP, 0)
        } else {
            let mut prefix = [0; 8];
            if input.read(&mut prefix[..1])? == 0 {
                break;
            }
            input.read_exact(&mut prefix[1..])?;
            (word(&prefix, 0), word(&prefix, 1))
        };
        match op {
            BUDGET if id == 0 => {
                limits = budget::Budget::read(adapter, rt);
                limits.send(&mut output)?;
                continue;
            }
            OPEN => {
                if sessions.len() >= 2 || sessions.contains_key(&id) {
                    return Err("Invalid session open".into());
                }
                let data = match initial.take() {
                    Some(v) => v,
                    None => candidates::read_geometry(&mut input, limits.geometry)?,
                };
                let geometry = gpu.geometry(data, &sessions);
                sessions.insert(
                    id,
                    Session {
                        geometry,
                        plan: None,
                        labels: vec![],
                    },
                );
                output.write_all(&[if rt { 2 } else { 1 }])?;
                output.flush()?;
                continue;
            }
            CLOSE => {
                sessions.remove(&id).ok_or("Unknown session")?;
                output.write_all(&[0])?;
                output.flush()?;
                continue;
            }
            STEP => {}
            _ => return Err("Unknown resident command".into()),
        }
        let mut header = [0; 16];
        if input.read(&mut header[..1])? == 0 {
            break;
        }
        input.read_exact(&mut header[1..])?;
        let len = word(&header, 0) as usize;
        let json = word(&header, 1) as usize;
        if len + header.len() > limits.packet || json > len {
            return Err("Invalid graph bytes".into());
        }
        let mut plan_ms = 0.0;
        if len > 0 {
            let mut data = vec![0; len];
            input.read_exact(&mut data)?;
            // Warm-up has no bindings or samples. Keep an existing view intact.
            if word(&header, 2) == 0 && word(&header, 3) == u32::MAX {
                if !sessions.contains_key(&id) || json != len {
                    return Err("Invalid shader warm-up".into());
                }
                let sources = serde_json::from_slice::<Vec<String>>(&data)?;
                if sources.is_empty() || sources.len() > 64 {
                    return Err("Invalid shader count".into());
                }
                // Standard OIDN needs only the device capabilities to record
                // OIDN. Overlap recording and packet preparation with compilation.
                // The ordered command loop cannot run a graph before compilation
                // succeeds. Matrix mode still needs the actual subgroup sizes.
                let metal = gpu.device.adapter_info().backend == wgpu::Backend::Metal;
                let overlap = !matrix;
                let mut sources = sources;
                let mut reply = [0; STATS as usize];
                if !overlap {
                    let programs = gpu.programs(std::mem::take(&mut sources))?;
                    reply[0] = u8::from(
                        matrix
                            && programs
                                .iter()
                                .all(|p| p.pipeline.get_subgroup_size() == Some(32)),
                    );
                }
                output.write_all(&(STATS as u32).to_le_bytes())?;
                // Warm-up has no counters. Advertise native Metal support only
                // after creating this device. Older workers return all zeros.
                reply[1] = 1; // Solid upload blocks, independent of the denoiser.
                reply[2] = u8::from(!rt && metal);
                reply[3] = 2; // Private RGBA8 atlas rectangle updates.
                output.write_all(&reply)?;
                output.flush()?;
                if overlap {
                    gpu.programs(sources)?;
                }
                continue;
            }
            let plan_start = Instant::now();
            let graph = serde_json::from_slice::<Graph>(&data[..json])?;
            let mut data = &data[json..];
            let expanded;
            if let Some(size) = graph.upload_bytes {
                if size > limits.packet - header.len() - json || size < data.len() || size % 4 != 0
                {
                    return Err("Invalid WaveFront upload size".into());
                }
                if size > data.len() {
                    expanded = unpack_uploads(data, size)?;
                    data = &expanded;
                }
            }
            if let Some(offset) = graph.geometry {
                let mut src = data.get(offset..).ok_or("Invalid geometry offset")?;
                let max_geometry = limits.geometry.min(src.len().saturating_sub(4));
                let updated = gpu.geometry(
                    candidates::read_geometry(&mut src, max_geometry)?,
                    &sessions,
                );
                sessions.get_mut(&id).ok_or("Missing session")?.geometry = updated;
            }
            let session = sessions.get_mut(&id).ok_or("Missing session")?;
            if let Some(p) = &mut profile {
                if let Some(programs) = &graph.programs {
                    p.programs(programs, &graph.labels);
                    session.labels = p.labels.clone();
                }
            }
            session.plan = Some(Plan::new(
                &mut gpu,
                session.geometry.as_deref(),
                graph,
                data,
                session.plan.take(),
            )?);
            plan_ms = plan_start.elapsed().as_secs_f32() * 1000.0;
        }
        let session = sessions.get_mut(&id).ok_or("Unknown session")?;
        if let Some(p) = &mut profile {
            p.labels.clone_from(&session.labels);
        }
        session
            .plan
            .as_mut()
            .ok_or("Missing WaveFront graph")?
            .step(
                &gpu,
                profile.as_mut(),
                word(&header, 2),
                word(&header, 3),
                plan_ms,
                &mut output,
            )?;
    }
    Ok(())
}

// Validate the full patch before writing any layer of a resident texture.
fn atlas_patch<'a>(
    data: &'a [u8],
    offset: usize,
    pages: &[[u32; 5]],
    size: wgpu::Extent3d,
) -> Result<Vec<(wgpu::Origin3d, wgpu::Extent3d, &'a [u8])>> {
    if pages.is_empty() || pages.windows(2).any(|pair| pair[0][0] >= pair[1][0]) {
        return Err("Invalid atlas page order".into());
    }
    let mut rest = data.get(offset..).ok_or("Missing atlas data")?;
    let mut patches = Vec::with_capacity(pages.len());
    for &[z, x, y, width, height] in pages {
        if z >= size.depth_or_array_layers
            || width == 0
            || height == 0
            || width > size.width.saturating_sub(x)
            || height > size.height.saturating_sub(y)
        {
            return Err("Invalid atlas rectangle".into());
        }
        // Bounds above refer to an allocated RGBA8 device texture.
        let bytes = (width * 4).next_multiple_of(256) as usize * height as usize;
        let (pixels, tail) = rest.split_at_checked(bytes).ok_or("Missing atlas pixels")?;
        rest = tail;
        patches.push((
            wgpu::Origin3d { x, y, z },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            pixels,
        ));
    }
    Ok(patches)
}

#[cfg(test)]
mod upload_tests {
    use super::{atlas_patch, unpack_uploads};

    #[test]
    fn atlas_writes_only_complete_ordered_rectangles() {
        let data = [0; 769];
        let size = wgpu::Extent3d {
            width: 128,
            height: 64,
            depth_or_array_layers: 3,
        };
        let a = [0, 8, 62, 120, 1];
        let b = [2, 0, 63, 1, 1];
        let parts = atlas_patch(&data, 1, &[a, b], size).unwrap();
        assert_eq!(parts[0].2.len(), 512);
        assert_eq!(parts[1].0.z, 2);
        assert_eq!(parts[1].2.len(), 256);
        for pages in [
            &[][..],
            &[a, a],
            &[b, a],
            &[[3, 0, 0, 1, 1]],
            &[[0, 8, 62, 121, 1]],
            &[[0, 0, 63, 1, 2]],
            &[[0, 0, 0, 0, 1]],
            &[[0, u32::MAX, 0, 1, 1]],
        ] {
            assert!(atlas_patch(&data, 0, pages, size).is_err());
        }
        assert!(atlas_patch(&data, 2, &[a, b], size).is_err());
        assert!(atlas_patch(&data, usize::MAX, &[a], size).is_err());
    }

    #[test]
    fn restores_literal_prefix_solid_block_and_literal_tail() {
        let mut encoded = vec![1, 0, 0, 0, 64, 0, 0, 0, 10, 20, 30, 40];
        encoded.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut expected = vec![1, 2, 3, 4];
        expected.extend([10, 20, 30, 40].repeat(64));
        expected.extend([5, 6, 7, 8]);
        assert_eq!(unpack_uploads(&encoded, 264).unwrap(), expected);
    }

    #[test]
    fn rejects_incomplete_or_oversized_upload_records() {
        assert!(unpack_uploads(&[0; 8], 256).is_err());
        assert!(unpack_uploads(&[0; 12], 256).is_err());
        assert!(unpack_uploads(&[1, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0], 260).is_err());
        assert!(unpack_uploads(&[0, 0, 0, 0, 65, 0, 0, 0, 0, 0, 0, 0], 256).is_err());
        assert!(unpack_uploads(&[0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4], 256).is_err());
    }
}

#[test]
fn sparse_lighting_preserves_partial_blocks_and_dense_frames() {
    let mut data = vec![0; 4 * 256 + 16];
    assert_eq!(sparse_lighting(&data), Some(vec![]));
    data[257] = 128;
    data[1028] = 255;
    let encoded = sparse_lighting(&data).unwrap();
    assert_eq!(encoded.len(), 16 + 256 + 16 + 16);
    assert_eq!((word(&encoded, 0), word(&encoded, 1)), (256, 256));
    assert_eq!(&encoded[16..272], &data[256..512]);
    assert_eq!(
        (word(&encoded[272..], 0), word(&encoded[272..], 1)),
        (1024, 16)
    );
    assert_eq!(&encoded[288..], &data[1024..]);
    assert!(sparse_lighting(&[1; 1024]).is_none());
}
