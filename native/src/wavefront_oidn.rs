// Reuse the renderer's resolved OIDN programs. Both passes consume the same
// rasterized guides, but never overwrite the progressive HDR accumulation.
use super::*;

#[derive(Deserialize)]
pub(super) struct FilterGraph {
    samples: u32,
    guides: [Resource; 2],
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
    passes: Vec<Vec<Dispatch>>,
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
        let mut resources = Vec::new();
        let input =
            |t: &wgpu::Texture| Binding::Texture(t.clone(), t.create_view(&Default::default()));
        resources.push(input(&planes[0]));
        for guide in graph.guides {
            let binding = gpu.bind(None, guide, data, &[])?;
            let tex = binding.texture()?;
            if tex.size() != planes[0].size() || tex.format() != Format::Rgba8Unorm {
                return Err("Invalid OIDN guide".into());
            }
            resources.push(binding);
        }
        for entry in graph.resources {
            resources.push(gpu.bind(None, entry, data, &[])?);
        }
        let programs = graph
            .programs
            .into_iter()
            .map(|s| gpu.pipeline(s))
            .collect::<Result<Vec<_>>>()?;
        let mut passes = Vec::new();
        for plane in planes {
            resources[0] = input(plane);
            passes.push(dispatches(
                gpu,
                None,
                &graph.commands,
                &programs,
                &resources,
            )?);
        }
        Ok(Self {
            samples: graph.samples,
            resources,
            passes,
            early: graph.early,
            complete: graph.complete,
        })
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
