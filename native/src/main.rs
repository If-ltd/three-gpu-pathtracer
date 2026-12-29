use std::io::{self, Read, Write};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{AccelerationStructureFlags, AccelerationStructureUpdateMode, BufferUsages};

mod budget;
mod bvh;
mod candidates;
mod selection;
mod wavefront;
mod wavefront_profile;
use selection::Selection;
use std::time::{Duration, Instant};

const PARAM_BYTES: usize = 256;
const VERTEX_BYTES: usize = 80;
const INTEGRATOR: &str = include_str!("../../src/webgpu/ray-query/path-trace.wgsl");
const BVH: &str = include_str!("../../src/webgpu/ray-query/software-bvh.wgsl");
const QUERY: &str = include_str!("../../src/webgpu/ray-query/ray-query.wgsl");
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn build_as(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    mesh: &wgpu::Buffer,
    stride: usize,
    flags: wgpu::AccelerationStructureGeometryFlags,
) -> wgpu::Tlas {
    let geometry = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: (mesh.size() as usize / stride) as u32,
        index_format: None,
        index_count: None,
        flags,
    };
    let flags = AccelerationStructureFlags::PREFER_FAST_TRACE;
    let update_mode = AccelerationStructureUpdateMode::Build;
    let blas = device.create_blas(
        &wgpu::CreateBlasDescriptor {
            label: None,
            flags,
            update_mode,
        },
        wgpu::BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![geometry.clone()],
        },
    );
    let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: None,
        flags,
        update_mode,
        max_instances: 1,
    });
    tlas[0] = Some(wgpu::TlasInstance::from_blas_untransformed(&blas));

    encoder.build_acceleration_structures(
        Some(&wgpu::BlasBuildEntry {
            blas: &blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size: &geometry,
                vertex_buffer: &mesh,
                first_vertex: 0,
                vertex_stride: stride as u64,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        }),
        Some(&tlas),
    );
    tlas
}

fn word(block: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().unwrap())
}

fn main() -> Result<()> {
    let backend = std::env::args().nth(1).unwrap_or_else(|| "auto".into());
    if matches!(
        std::env::args().nth(2).as_deref(),
        Some("--candidates" | "--wavefront" | "--resident")
    ) {
        return candidates::run(&backend);
    }
    let session = std::env::args().nth(2).as_deref() == Some("--session");
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut params = [0; PARAM_BYTES];
    input.read_exact(&mut params)?;
    let [width, height, vcount, pcount] = [0, 1, 56, 57].map(|i| word(&params, i));
    if width == 0
        || height == 0
        || width > 4096
        || height > 4096
        || vcount == 0
        || vcount % 3 != 0
        || vcount > 1_600_000
        || pcount == 0
        || pcount > 8_388_608
    {
        return Err("Invalid frame or scene dimensions".into());
    }
    let mut vertices = vec![0; vcount as usize * VERTEX_BYTES];
    let mut texels = vec![0; pcount as usize * 16];
    input.read_exact(&mut vertices)?;
    input.read_exact(&mut texels)?;
    for v in vertices.chunks_exact(VERTEX_BYTES) {
        if (0..3).any(|i| !f32::from_bits(word(v, i)).is_finite()) {
            return Err("Invalid vertex position".into());
        }
    }
    if backend == "pack-bvh" {
        let nodes = bvh::build(&mut vertices);
        output.write_all(&vertices)?;
        output.write_all(&nodes)?;
        return Ok(());
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }));
    let adapter = match adapter {
        Ok(adapter) => adapter,
        Err(wgpu::RequestAdapterError::NotFound { .. }) if session && backend == "auto" => {
            output.write_all(&[0])?;
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    let info = adapter.get_info();
    let available = adapter
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        && info.device_type != wgpu::DeviceType::Cpu;
    drop(input);
    drop(output);
    let scene = Scene {
        params,
        vertices,
        texels,
    };
    let rt = match selection::select(&backend, available, &info.name, cfg!(windows))? {
        Selection::Query => true,
        Selection::Bvh => false,
        Selection::Measure => {
            // Bound the probe independently of export resolution. Use the actual
            // scene and camera, excluding compilation and acceleration structure build.
            let mut probe = scene.clone();
            for (i, value) in [width.min(128), height.min(128), 4].into_iter().enumerate() {
                probe.params[4 * i..4 * i + 4].copy_from_slice(&value.to_le_bytes());
            }
            let software = render(&adapter, probe.clone(), false, false, true)?;
            let hardware = render(&adapter, probe, true, false, true)?;
            eprintln!("probe bvh={software:?} ray-query={hardware:?}");
            hardware < software
        }
    };
    render(&adapter, scene, rt, session, false)?;
    Ok(())
}

#[derive(Clone)]
struct Scene {
    params: [u8; PARAM_BYTES],
    vertices: Vec<u8>,
    texels: Vec<u8>,
}

fn render(
    adapter: &wgpu::Adapter,
    scene: Scene,
    rt: bool,
    session: bool,
    probe: bool,
) -> Result<Duration> {
    let Scene {
        mut params,
        mut vertices,
        texels,
    } = scene;
    let [width, height, vcount] = [0, 1, 56].map(|i| word(&params, i));
    let info = adapter.get_info();
    let query = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    let (features, limits) = if rt {
        (
            query,
            wgpu::Limits::default().using_minimum_supported_acceleration_structure_values(),
        )
    } else {
        (wgpu::Features::empty(), wgpu::Limits::default())
    };
    let pixels = u64::from(width) * u64::from(height);
    if pixels * 16 > u64::from(limits.max_storage_buffer_binding_size) {
        return Err("Frame exceeds storage limit".into());
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: limits,
        // SAFETY: This prototype opts into wgpu's experimental API for trusted local scenes.
        experimental_features: if rt {
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        },
        ..Default::default()
    }))?;
    let uniform = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("Camera and light"),
        contents: &params,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let tree = if rt {
        None
    } else {
        Some(device.create_buffer_init(&BufferInitDescriptor {
            label: Some("SAH BVH"),
            contents: &bvh::build(&mut vertices),
            usage: BufferUsages::STORAGE,
        }))
    };
    let maps = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("Linear textures"),
        contents: &texels,
        usage: BufferUsages::STORAGE,
    });
    let mesh = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("Triangle vertices"),
        contents: &vertices,
        usage: if rt {
            BufferUsages::STORAGE | BufferUsages::BLAS_INPUT
        } else {
            BufferUsages::STORAGE
        },
    });

    drop(vertices);
    drop(texels);
    let tlas = rt.then(|| {
        build_as(
            &device,
            &mut encoder,
            &mesh,
            VERTEX_BYTES,
            wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        )
    });
    let mut code = if rt {
        format!("enable wgpu_ray_query;\n{INTEGRATOR}\n{QUERY}")
    } else {
        format!("{INTEGRATOR}\n{BVH}")
    };
    let filter = word(&params, 63) != 0;
    if filter {
        if pixels * 32 > u64::from(device.limits().max_storage_buffer_binding_size) {
            return Err("Guide buffer exceeds storage limit".into());
        }
        code.push_str(include_str!("denoise.wgsl"));
    }
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Path tracer"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    if let Some(error) = pollster::block_on(scope.pop()) {
        for message in pollster::block_on(shader.get_compilation_info()).messages {
            eprintln!("{}", message.message);
        }
        return Err(error.into());
    }
    let pipeline = |entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let frame = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Linear RGBA"),
        size: pixels * 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Readback"),
        size: frame.size(),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let scene_binding = || match &tlas {
        Some(astruct) => astruct.as_binding(),
        None => tree.as_ref().unwrap().as_entire_binding(),
    };
    let run = |entry, resources: Vec<(u32, wgpu::BindingResource<'_>)>| {
        let shader_pipeline = pipeline(entry);
        let entries = resources
            .into_iter()
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect::<Vec<_>>();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &shader_pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        (shader_pipeline, group)
    };
    let render = run(
        "main",
        vec![
            (0, scene_binding()),
            (1, uniform.as_entire_binding()),
            (2, mesh.as_entire_binding()),
            (3, frame.as_entire_binding()),
            (4, maps.as_entire_binding()),
        ],
    );
    let post = filter.then(|| {
        let guides = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Normal, depth and albedo"),
            size: pixels * 32,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let filtered = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Filtered radiance"),
            size: pixels * 16,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let guide = run(
            "guide",
            vec![
                (0, scene_binding()),
                (1, uniform.as_entire_binding()),
                (2, mesh.as_entire_binding()),
                (4, maps.as_entire_binding()),
                (5, guides.as_entire_binding()),
            ],
        );
        let denoise = run(
            "denoise",
            vec![
                (1, uniform.as_entire_binding()),
                (3, frame.as_entire_binding()),
                (5, guides.as_entire_binding()),
                (6, filtered.as_entire_binding()),
            ],
        );
        (guide, denoise, filtered)
    });

    queue.submit([encoder.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely())?;
    eprintln!(
        "{} / {:?} / {} / {} triangles / {width}x{height}",
        info.name,
        info.backend,
        if rt { "ray-query" } else { "bvh" },
        vcount / 3
    );
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut timings = Vec::new();
    if session {
        output.write_all(&[if rt { 2 } else { 1 }])?;
        output.flush()?;
    }
    let layout = params;
    loop {
        if session {
            if input.read(&mut params[..1])? == 0 {
                break;
            }
            input.read_exact(&mut params[1..])?;
            if params[..8] != layout[..8] || params[224..240] != layout[224..240] {
                return Err("Scene layout changed".into());
            }
        }
        let samples = word(&params, 2);
        if !(1..=4096).contains(&samples) || !(1..=32).contains(&word(&params, 3)) {
            return Err("Invalid samples or depth".into());
        }
        let start = Instant::now();
        queue.write_buffer(&uniform, 0, &params);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&frame, 0, None);
        let mut dispatch = |(pipeline, group): &(wgpu::ComputePipeline, wgpu::BindGroup)| {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        };
        for _ in 0..samples.div_ceil(4) {
            dispatch(&render);
        }
        let result = if let Some((guide, denoise, filtered)) = &post {
            dispatch(guide);
            dispatch(denoise);
            filtered
        } else {
            &frame
        };
        encoder.copy_buffer_to_buffer(result, 0, &readback, 0, frame.size());
        queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).unwrap()
            });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver.recv()??;
        if probe {
            timings.push(start.elapsed());
            readback.unmap();
            if timings.len() == 4 {
                timings[1..].sort_unstable();
                return Ok(timings[2]);
            }
            continue;
        }
        output.write_all(&readback.slice(..).get_mapped_range()?)?;
        output.flush()?;
        readback.unmap();
        if !session {
            break;
        }
    }
    Ok(Duration::ZERO)
}
