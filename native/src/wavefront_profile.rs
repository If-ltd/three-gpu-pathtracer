// Optional GPU timestamps. The production path neither requests the feature
// nor allocates query buffers. Only profiling splits passes on stage-boundary devices.
use super::*;
use std::collections::BTreeMap;
pub fn features(adapter: &wgpu::Adapter) -> wgpu::Features {
    wgpu::Features::TIMESTAMP_QUERY
        | (adapter.features() & wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
}

pub struct Profile {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    pub(super) labels: Vec<String>,
    order: Vec<usize>,
    totals: BTreeMap<String, f64>,
    file: std::fs::File,
    period: f64,
    pub(super) split_passes: bool,
}

impl Profile {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: std::ffi::OsString,
    ) -> Result<Self> {
        let count = wgpu::QUERY_SET_MAX_QUERIES;
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let size = u64::from(count) * 8;
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolve = buffer(BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC);
        let read = buffer(BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        Ok(Self {
            queries,
            resolve,
            read,
            labels: vec![],
            order: vec![],
            totals: BTreeMap::new(),
            file,
            split_passes: !device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
            period: queue.get_timestamp_period() as f64 / 1e6,
        })
    }

    pub fn programs(&mut self, programs: &[String], labels: &[String]) {
        if labels.len() == programs.len() {
            self.labels = labels.to_vec();
            return;
        }
        self.labels = programs
            .iter()
            .enumerate()
            .map(|(i, src)| {
                src.lines()
                    .find_map(|line| line.trim().strip_prefix("// flow -> "))
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("program-{i}"))
            })
            .collect();
    }

    fn reserve(&mut self, id: usize) -> Result<u32> {
        let index = self.order.len() as u32 * 2;
        if index >= wgpu::QUERY_SET_MAX_QUERIES {
            return Err("WaveFront timestamp capacity exceeded".into());
        }
        self.order.push(id);
        Ok(index)
    }

    pub fn pass_writes(&mut self, id: usize) -> Result<wgpu::ComputePassTimestampWrites<'_>> {
        let index = self.reserve(id)?;
        Ok(wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(index),
            end_of_pass_write_index: Some(index + 1),
        })
    }

    pub fn start(&mut self, pass: &mut wgpu::ComputePass<'_>, id: usize) -> Result<()> {
        let index = self.reserve(id)?;
        pass.write_timestamp(&self.queries, index);
        Ok(())
    }
    pub fn end(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.write_timestamp(&self.queries, self.order.len() as u32 * 2 - 1);
    }
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let count = self.order.len() as u32 * 2;
        encoder.resolve_query_set(&self.queries, 0..count, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, u64::from(count) * 8);
    }
    pub fn collect(&mut self, device: &wgpu::Device) -> Result<()> {
        super::wavefront::map(device, &self.read)?;
        {
            let data = self.read.slice(..).get_mapped_range()?;
            for (chunk, id) in data.chunks_exact(16).zip(self.order.drain(..)) {
                let start = u64::from_le_bytes(chunk[..8].try_into()?);
                let end = u64::from_le_bytes(chunk[8..].try_into()?);
                let ticks = end.checked_sub(start).ok_or("Invalid GPU timestamps")?;
                *self.totals.entry(self.labels[id].clone()).or_default() +=
                    ticks as f64 * self.period;
            }
        }
        self.read.unmap();
        Ok(())
    }
    pub fn log(&mut self, record: serde_json::Value) -> Result<()> {
        writeln!(
            self.file,
            "{}",
            serde_json::json!({"kernels_ms":self.totals,"batch":record,"split_passes":self.split_passes})
        )?;
        self.totals.clear();
        Ok(())
    }
}
