// Snapshot the actual adapter used by the resident worker. Working-set headroom
// is an estimate; it is independent of the maximum size of one binding.
use super::*;
const TRIANGLE_BYTES: u64 = 3 * 16;
const HEADER_BYTES: u64 = 4;

#[cfg(target_os = "macos")]
fn available(adapter: &wgpu::Adapter) -> Option<u64> {
    use objc2_metal::MTLDevice;
    // SAFETY: borrow the selected device only for read-only Metal queries.
    let metal = unsafe { adapter.as_hal::<wgpu::hal::api::Metal>() }?;
    let device = metal.raw_device();
    let working_set = device.recommendedMaxWorkingSetSize();
    (working_set > 0).then(|| working_set.saturating_sub(device.currentAllocatedSize() as u64))
}

#[cfg(not(target_os = "macos"))]
fn available(adapter: &wgpu::Adapter) -> Option<u64> {
    use ash::vk;
    // SAFETY: the HAL guard keeps the instance and physical device alive.
    let raw = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;
    let instance = raw.shared_instance();
    if instance.instance_api_version() < vk::API_VERSION_1_1
        || !raw
            .physical_device_capabilities()
            .supports_extension(ash::ext::memory_budget::NAME)
    {
        return None;
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: the extension is present and both output structures outlive the call.
    unsafe {
        instance
            .raw_instance()
            .get_physical_device_memory_properties2(raw.raw_physical_device(), &mut props);
    }
    let memory = props.memory_properties;
    memory.memory_heaps[..memory.memory_heap_count as usize]
        .iter()
        .enumerate()
        .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|(i, _)| budget.heap_budget[i].saturating_sub(budget.heap_usage[i]))
        .max()
}

#[derive(Clone, Copy)]
pub(super) struct Budget {
    binding: u64,
    available: Option<u64>,
    pub geometry: usize,
    pub packet: usize,
}

impl Budget {
    pub fn read(adapter: &wgpu::Adapter, query: bool) -> Self {
        let limits = adapter.limits();
        let binding = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let available = available(adapter);
        // The wire format has 32-bit byte offsets. A graph spans many bindings.
        let packet = available
            .unwrap_or(limits.max_buffer_size)
            .min(u32::MAX as u64);
        let mut geometry = binding.min(packet.saturating_sub(HEADER_BYTES));
        if query {
            geometry = geometry.min(u64::from(limits.max_blas_primitive_count) * TRIANGLE_BYTES);
        }
        Self {
            binding,
            available,
            geometry: geometry as usize,
            packet: packet as usize,
        }
    }

    pub fn send(self, output: &mut impl Write) -> Result<()> {
        // Zero means no telemetry. Keep exhausted but supported heaps distinct.
        for field in [
            self.binding,
            self.available.map_or(0, |bytes| bytes.max(1)),
            self.geometry as u64,
            self.packet as u64,
        ] {
            output.write_all(&field.to_le_bytes())?;
        }
        output.flush()?;
        Ok(())
    }
}
