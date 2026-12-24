use std::io::{self, Read, Write};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{AccelerationStructureFlags, AccelerationStructureUpdateMode, BufferUsages};

// The JS adapter sends the uniform block followed by non-indexed Vertex triples.
const PARAM_BYTES: usize = 224;
const VERTEX_BYTES: usize = 64;
const SHADER: &str = concat!(
    "enable wgpu_ray_query;\n",
    include_str!("../../src/webgpu/ray-query/path-trace.wgsl")
);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut params = [0; PARAM_BYTES];
    io::stdin().read_exact(&mut params)?;
    let mut vertices = Vec::new();
    io::stdin().read_to_end(&mut vertices)?;
    if vertices.is_empty() || !vertices.len().is_multiple_of(3 * VERTEX_BYTES) {
        return Err("Expected complete triangles".into());
    }
    let [width, height, samples, bounces] =
        [0, 4, 8, 12].map(|i| u32::from_le_bytes(params[i..i + 4].try_into().unwrap()));
    if [width, height, samples, bounces].contains(&0) {
        return Err("Dimensions, samples and bounces must be positive".into());
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    let features = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    if !adapter.features().contains(features) {
        return Err(format!(
            "{} ({:?}) lacks EXPERIMENTAL_RAY_QUERY",
            info.name, info.backend
        )
        .into());
    }
    let limits = wgpu::Limits::default().using_minimum_supported_acceleration_structure_values();
    let max_buffer = u64::from(limits.max_storage_buffer_binding_size);
    let pixels = u64::from(width) * u64::from(height);
    if pixels > max_buffer / 16
        || vertices.len() as u64 > max_buffer
        || width.max(height).div_ceil(8) > limits.max_compute_workgroups_per_dimension
    {
        return Err("Frame or scene exceeds compute limits".into());
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: limits,
        // SAFETY: This prototype opts into wgpu's experimental API for trusted local scenes.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))?;
    let uniform = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("Camera and light"),
        contents: &params,
        usage: BufferUsages::UNIFORM,
    });
    let mesh = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("Triangle vertices"),
        contents: &vertices,
        usage: BufferUsages::STORAGE | BufferUsages::BLAS_INPUT,
    });
    let geometry = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: (vertices.len() / VERTEX_BYTES) as u32,
        index_format: None,
        index_count: None,
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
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
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.build_acceleration_structures(
        Some(&wgpu::BlasBuildEntry {
            blas: &blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size: &geometry,
                vertex_buffer: &mesh,
                first_vertex: 0,
                vertex_stride: VERTEX_BYTES as u64,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        }),
        Some(&tlas),
    );
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Path tracer"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    if let Some(error) = pollster::block_on(scope.pop()) {
        for message in pollster::block_on(shader.get_compilation_info()).messages {
            eprintln!("{}", message.message);
        }
        return Err(error.into());
    }
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let frame = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Linear RGBA"),
        size: pixels * 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Readback"),
        size: frame.size(),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: tlas.as_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: mesh.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: frame.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&frame, 0, &readback, 0, frame.size());
    queue.submit([encoder.finish()]);
    let (sender, receiver) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap()
        });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    receiver.recv()??;
    io::stdout()
        .lock()
        .write_all(&readback.slice(..).get_mapped_range()?)?;
    eprintln!(
        "{} / {:?} / Ray Query / {} triangles / {width}x{height} / {samples} spp / {bounces} bounces",
        info.name,
        info.backend,
        geometry.vertex_count / 3
    );
    Ok(())
}
