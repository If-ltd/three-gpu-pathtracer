// Studio retains the integrator. This worker only enumerates triangle candidates.
use super::*;
const MAX_RAYS: usize = 2 * 65536;
const MAX_WORDS: usize = 2 + MAX_RAYS * 25;
const STRIDE: usize = 16;

pub fn run(backend: &str) -> Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let resident = std::env::args().nth(2).as_deref() == Some("--resident");
    let first = if resident {
        Some(wavefront::command(&mut input)?)
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let instance = {
        // Both software traversal and Ray Query must use the same Metal adapter.
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::METAL;
        wgpu::Instance::new(descriptor)
    };
    #[cfg(not(target_os = "macos"))]
    let instance = wgpu::Instance::default();
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })) {
        Ok(adapter) if adapter.get_info().device_type != wgpu::DeviceType::Cpu => adapter,
        Ok(_) | Err(wgpu::RequestAdapterError::NotFound { .. }) => {
            if first == Some((wavefront::BUDGET, 0)) {
                output.write_all(&[0; 32])?;
            } else {
                output.write_all(&[0])?;
            }
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let feature = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    let info = adapter.get_info();
    let selection = selection::select(
        backend,
        adapter.features().contains(feature),
        &info.name,
        cfg!(windows),
    )?;
    let first = match first {
        Some(cmd) => wavefront::first_open(
            cmd,
            &adapter,
            selection != Selection::Bvh,
            &mut input,
            &mut output,
        )?,
        None => 0,
    };
    let limits = budget::Budget::read(&adapter, selection != Selection::Bvh);
    let vertices = read_geometry(&mut input, limits.geometry)?;
    let rt = match selection {
        Selection::Bvh => false,
        Selection::Query => true,
        Selection::Measure => {
            let batch = probe_rays(&vertices);
            let measure = |rt| -> Result<Duration> {
                let mut engine = Engine::new(&adapter, vertices.clone(), rt)?;
                engine.trace(&batch, &mut io::sink())?;
                let mut times = [Duration::ZERO; 3];
                for time in &mut times {
                    let start = Instant::now();
                    engine.trace(&batch, &mut io::sink())?;
                    *time = start.elapsed();
                }
                times.sort();
                Ok(times[1])
            };
            measure(true)? < measure(false)?
        }
    };
    if resident || std::env::args().nth(2).as_deref() == Some("--wavefront") {
        return wavefront::run(&adapter, vertices, rt, first, input, output);
    }
    let mut engine = Engine::new(&adapter, vertices, rt)?;
    output.write_all(&[if rt { 2 } else { 1 }])?;
    output.flush()?;
    while let Some(batch) = read_batch(&mut input)? {
        engine.trace(&batch, &mut output)?;
    }
    Ok(())
}
fn read_batch(input: &mut impl Read) -> Result<Option<Vec<u8>>> {
    let mut header = [0; 4];
    if input.read(&mut header[..1])? == 0 {
        return Ok(None);
    }
    input.read_exact(&mut header[1..])?;
    let count = u32::from_le_bytes(header) as usize;
    if !(1..=MAX_RAYS).contains(&count) {
        return Err("Invalid queue length".into());
    }
    let mut batch = vec![0; 16 + count * 32];
    batch[..4].copy_from_slice(&header);
    input.read_exact(&mut batch[4..])?;
    Ok(Some(batch))
}
struct Engine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    rays: wgpu::Buffer,
    hits: wgpu::Buffer,
    staging: wgpu::Buffer,
}
impl Engine {
    fn new(adapter: &wgpu::Adapter, mut vertices: Vec<u8>, rt: bool) -> Result<Self> {
        let mut desc = wgpu::DeviceDescriptor::default();
        if rt {
            desc.required_features = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
            desc.required_limits =
                wgpu::Limits::default().using_minimum_supported_acceleration_structure_values();
            // SAFETY: explicitly opted in after checking support, fixed WGSL and validated geometry.
            desc.experimental_features = unsafe { wgpu::ExperimentalFeatures::enabled() };
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&desc))?;
        let mut encoder = device.create_command_encoder(&Default::default());
        let tree = (!rt).then(|| {
            device.create_buffer_init(&BufferInitDescriptor {
                label: None,
                contents: &bvh::build_strided(&mut vertices, STRIDE),
                usage: BufferUsages::STORAGE,
            })
        });
        let mesh = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: &vertices,
            usage: BufferUsages::STORAGE
                | if rt {
                    BufferUsages::BLAS_INPUT
                } else {
                    BufferUsages::empty()
                },
        });
        let tlas = rt.then(|| {
            build_as(
                &device,
                &mut encoder,
                &mesh,
                STRIDE,
                wgpu::AccelerationStructureGeometryFlags::empty(),
            )
        });
        let geometry = match &tlas {
            Some(scene) => scene.as_binding(),
            None => tree.as_ref().unwrap().as_entire_binding(),
        };
        let common = include_str!("candidates.wgsl");
        let code = if rt {
            format!(
                "enable wgpu_ray_query;\n{common}\n{}",
                include_str!("query.wgsl")
            )
        } else {
            format!("{common}\n{}", include_str!("visit-bvh.wgsl"))
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Studio candidates"),
            source: wgpu::ShaderSource::Wgsl(code.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let rays = buffer(
            16 + MAX_RAYS * 32,
            BufferUsages::COPY_DST | BufferUsages::STORAGE,
        );
        let hits = buffer(
            MAX_WORDS * 4,
            BufferUsages::COPY_SRC | BufferUsages::COPY_DST | BufferUsages::STORAGE,
        );
        let staging = buffer(
            MAX_WORDS * 4,
            BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        );
        let resources = [
            geometry,
            mesh.as_entire_binding(),
            rays.as_entire_binding(),
            hits.as_entire_binding(),
        ];
        let entries = resources
            .into_iter()
            .enumerate()
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource,
            })
            .collect::<Vec<_>>();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        queue.submit([encoder.finish()]);
        Ok(Self {
            device,
            queue,
            pipeline,
            group,
            rays,
            hits,
            staging,
        })
    }
    fn trace(&mut self, batch: &[u8], output: &mut impl Write) -> Result<()> {
        let n = word(batch, 0);
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.queue.write_buffer(&self.rays, 0, batch);
        self.queue.write_buffer(&self.hits, 0, &[0; 8]);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
        }
        let mut size = (2 + n as u64 * 7) * 4;
        // Read the common case in one submit. Dense transparent geometry may need
        // the remainder of the pool. Never truncate candidates or rerun tracing.
        loop {
            enc.copy_buffer_to_buffer(&self.hits, 0, &self.staging, 0, size);
            self.queue.submit([enc.finish()]);
            let slice = self.staging.slice(..size);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
            rx.recv()??;
            let data = slice.get_mapped_range()?;
            let bytes = 4 * (2 + n as u64 + word(&data, 0) as u64);
            if bytes > self.hits.size() {
                return Err("Studio candidate pool exceeded".into());
            }
            if bytes <= size {
                output.write_all(&data[..bytes as usize])?;
                output.flush()?;
                drop(data);
                self.staging.unmap();
                break;
            }
            drop(data);
            self.staging.unmap();
            size = bytes;
            enc = self.device.create_command_encoder(&Default::default());
        }
        Ok(())
    }
}

// Stratify over actual triangle centroids, without needing a camera in the worker.
fn probe_rays(vertices: &[u8]) -> Vec<u8> {
    const N: usize = 4096;
    let mut batch = vec![0; 16 + 32 * N];
    batch[..4].copy_from_slice(&(N as u32).to_le_bytes());
    for (i, ray) in batch[16..].chunks_exact_mut(32).enumerate() {
        let tri = &vertices[(i * (vertices.len() / 48) / N) * 48..];
        for axis in 0..3 {
            let mut c = 0.;
            for j in 0..3 {
                c += f32::from_bits(word(tri, axis + j * 4)) / 3.;
            }
            let dir = if axis == i % 3 { 1f32 } else { 0. };
            ray[axis * 4..axis * 4 + 4].copy_from_slice(&(c - dir).to_le_bytes());
            ray[16 + axis * 4..20 + axis * 4].copy_from_slice(&dir.to_le_bytes());
        }
    }
    batch
}

pub(super) fn read_geometry(input: &mut impl Read, limit: usize) -> Result<Vec<u8>> {
    let mut header = [0; 4];
    input.read_exact(&mut header)?;
    let count = u32::from_le_bytes(header) as usize;
    if count == 0 || count > limit / (3 * STRIDE) {
        return Err("Invalid triangle count".into());
    }
    let mut vertices = vec![0; count * 3 * STRIDE];
    input.read_exact(&mut vertices)?;
    for vertex in vertices.chunks_exact(STRIDE) {
        if (0..3).any(|i| !f32::from_bits(word(vertex, i)).is_finite()) {
            return Err("Nonfinite position".into());
        }
    }
    Ok(vertices)
}

#[test]
fn geometry_respects_negotiated_byte_limit_before_reading_vertices() {
    let mut one = vec![0; 52];
    one[0] = 1;
    assert_eq!(read_geometry(&mut one.as_slice(), 48).unwrap().len(), 48);
    assert!(read_geometry(&mut one.as_slice(), 47).is_err());
    let count = 2_000_001_u32;
    let requires_data =
        read_geometry(&mut count.to_le_bytes().as_slice(), count as usize * 48).unwrap_err();
    assert!(requires_data.is::<std::io::Error>());
}
