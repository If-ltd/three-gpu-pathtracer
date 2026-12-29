// Reuse the renderer's resolved OIDN programs. Both passes consume the same
// rasterized guides, but never overwrite the progressive HDR accumulation.
use super::*;

#[derive(Deserialize)]
pub(super) struct View {
    samples: u32,
    guides: [Resource; 2],
}
#[derive(Deserialize)]
pub(super) struct FilterGraph {
    #[serde(flatten)]
    view: View,
    #[serde(default)]
    packed: bool,
    resources: Vec<Resource>,
    programs: Vec<String>,
    commands: Vec<Command>,
    early: Option<Range>,
    #[serde(rename = "final")]
    complete: Range,
}

#[derive(Deserialize)]
struct Range {
    start: usize,
    end: usize,
    output: usize,
}

pub(super) struct Filter {
    pub(super) samples: u32,
    pub(super) packed: bool,
    passes: Vec<Vec<Dispatch>>,
    programs: Vec<Program>,
    commands: Vec<Command>,
    resources: Vec<Binding>,
    early: Option<Range>,
    complete: Range,
}

impl Filter {
    pub(super) fn new(
        gpu: &mut Gpu,
        graph: FilterGraph,
        planes: &[wgpu::Texture],
        data: &[u8],
    ) -> Result<Self> {
        if graph.resources.len() > 4096 || graph.commands.len() > 4096 || graph.programs.len() > 128
        {
            return Err("Invalid OIDN graph size".into());
        }
        let mut resources = Self::inputs(gpu, graph.view.guides, &planes[0], data)?;
        // Avoid deferring Metal activation buffer initialization to the first
        // preview. Queue their zero fill while the CPU builds the filter graph.
        // Weights and uniforms already carry data and must never be cleared.
        let mut clear = (graph.early.is_some()
            && gpu.device.adapter_info().backend == wgpu::Backend::Metal)
            .then(|| gpu.device.create_command_encoder(&Default::default()));
        for entry in graph.resources {
            resources.push(gpu.bind(None, entry, data, &[], clear.as_mut())?);
        }
        if let Some(encoder) = clear {
            gpu.queue.submit([encoder.finish()]);
        }
        let programs = gpu.programs(graph.programs)?;
        let mut filter = Self {
            samples: graph.view.samples,
            packed: graph.packed,
            resources,
            commands: graph.commands,
            programs,
            passes: Vec::new(),
            early: graph.early,
            complete: graph.complete,
        };
        filter.bind_inputs(gpu, planes)?;
        Ok(filter)
    }

    fn inputs(
        gpu: &mut Gpu,
        guides: [Resource; 2],
        plane: &wgpu::Texture,
        data: &[u8],
    ) -> Result<Vec<Binding>> {
        let mut inputs = vec![Binding::Texture(
            plane.clone(),
            plane.create_view(&Default::default()),
        )];
        for guide in guides {
            let binding = gpu.bind(None, guide, data, &[], None)?;
            let tex = binding.texture()?;
            if tex.size() != plane.size() || tex.format() != Format::Rgba8Unorm {
                return Err("Invalid OIDN guide".into());
            }
            inputs.push(binding);
        }
        Ok(inputs)
    }

    // Camera motion invalidates the rasterized guides and HDR planes only.
    // Retain the model, tile uniforms and activation allocations in this session.
    pub(super) fn update(
        &mut self,
        gpu: &mut Gpu,
        view: View,
        planes: &[wgpu::Texture],
        data: &[u8],
    ) -> Result<()> {
        if self.resources[0].texture()?.size() != planes[0].size() {
            return Err("Incompatible resident OIDN size".into());
        }
        self.samples = view.samples;
        self.resources
            .splice(..3, Self::inputs(gpu, view.guides, &planes[0], data)?);
        self.bind_inputs(gpu, planes)
    }

    fn bind_inputs(&mut self, gpu: &Gpu, planes: &[wgpu::Texture]) -> Result<()> {
        self.passes.clear();
        for plane in planes {
            self.resources[0] =
                Binding::Texture(plane.clone(), plane.create_view(&Default::default()));
            self.passes.push(dispatches(
                gpu,
                None,
                &self.commands,
                &self.programs,
                &self.resources,
            )?);
        }
        Ok(())
    }

    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Buffer,
        early: bool,
        bytes: u32,
        mut profile: Option<&mut wavefront_profile::Profile>,
    ) -> Result<()> {
        let range = if early {
            self.early.as_ref().ok_or("Missing OIDN preview")?
        } else {
            &self.complete
        };
        let result = self
            .resources
            .get(range.output)
            .ok_or("Missing OIDN output")?
            .buffer()?;
        let stride = result.size();
        if stride * self.passes.len() as u64 != u64::from(bytes) {
            return Err("Incorrect OIDN output size".into());
        }
        for (i, commands) in self.passes.iter().enumerate() {
            let steps = commands
                .get(range.start..range.end)
                .filter(|s| !s.is_empty())
                .ok_or("Invalid OIDN command range")?;
            if let Some(p) = profile.as_deref_mut() {
                for step in steps {
                    let id = p.labels.len();
                    p.labels.push(format!("oidn-{}", step.program));
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        timestamp_writes: Some(p.pass_writes(id)?),
                        ..Default::default()
                    });
                    step.encode(&mut pass)?;
                }
            } else {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for step in steps {
                    step.encode(&mut pass)?;
                }
            }
            encoder.copy_buffer_to_buffer(result, 0, frame, i as u64 * stride, stride);
        }
        Ok(())
    }
}
