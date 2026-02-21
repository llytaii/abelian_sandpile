use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

const MAX_DIMS: usize = 8;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ToppleParams {
    pub dims: u32,
    pub size: u32,
    pub threshold: u32,
    pub total_cells: u32,
    pub strides: [u32; MAX_DIMS],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SliceParams {
    pub axis0: u32,
    pub axis1: u32,
    pub size: u32,
    pub center_base: u32,
    pub strides: [u32; MAX_DIMS],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RenderParams {
    pub viewport_size: [f32; 2],
    pub grid_size: f32,
    pub cell_scale: f32,
    pub offset: [f32; 2],
    pub zoom: f32,
    pub max_grains: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PaletteUniform {
    pub colors: [[f32; 4]; 4],
}

impl PaletteUniform {
    pub fn by_name(name: &str) -> Self {
        match name {
            "ocean" => Self {
                colors: [
                    [0.93, 0.97, 1.00, 1.0], // light ice
                    [0.53, 0.75, 0.87, 1.0], // sky blue
                    [0.20, 0.47, 0.70, 1.0], // ocean blue
                    [0.07, 0.21, 0.40, 1.0], // deep navy
                ],
            },
            "fire" => Self {
                colors: [
                    [1.00, 0.97, 0.88, 1.0], // pale yellow
                    [1.00, 0.78, 0.28, 1.0], // amber
                    [0.93, 0.42, 0.13, 1.0], // orange
                    [0.65, 0.12, 0.08, 1.0], // dark red
                ],
            },
            "neon" => Self {
                colors: [
                    [0.05, 0.05, 0.12, 1.0], // near black
                    [0.10, 0.85, 0.55, 1.0], // neon green
                    [0.85, 0.15, 0.90, 1.0], // magenta
                    [0.20, 0.60, 1.00, 1.0], // electric blue
                ],
            },
            _ => Self {
                colors: [
                    [0.96, 0.94, 0.88, 1.0], // cream
                    [0.88, 0.82, 0.71, 1.0], // light beige
                    [0.76, 0.68, 0.55, 1.0], // warm beige
                    [0.61, 0.52, 0.42, 1.0], // dark beige
                ],
            },
        }
    }

    pub fn background(&self) -> wgpu::Color {
        let c = self.colors[0];
        wgpu::Color {
            r: c[0] as f64,
            g: c[1] as f64,
            b: c[2] as f64,
            a: 1.0,
        }
    }
}

#[allow(dead_code)]
pub struct GpuState {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: wgpu::Surface<'static>,
    pub surface_config: wgpu::SurfaceConfiguration,

    // Grid ping-pong buffers
    pub grid_buffers: [wgpu::Buffer; 2],
    pub current_src: usize,

    // Topple pipeline
    pub topple_pipeline: wgpu::ComputePipeline,
    pub topple_bind_groups: [wgpu::BindGroup; 2],
    pub topple_params_buffer: wgpu::Buffer,
    pub status_buffer: wgpu::Buffer,
    pub status_readback: wgpu::Buffer,

    // Slice pipeline
    pub slice_pipeline: wgpu::ComputePipeline,
    pub slice_bind_groups: [wgpu::BindGroup; 2],
    pub slice_params_buffer: wgpu::Buffer,
    pub slice_buffer: wgpu::Buffer,

    // Render pipeline
    pub render_pipeline: wgpu::RenderPipeline,
    pub render_bind_group: wgpu::BindGroup,
    pub render_params_buffer: wgpu::Buffer,

    // Config
    pub topple_params: ToppleParams,
    pub total_cells: u32,
    pub bg_color: wgpu::Color,
}

/// Pre-initialized GPU resources created before the event loop starts.
/// This avoids calling `pollster::block_on` inside the winit event loop,
/// which would panic due to recursive locking on some platforms (e.g. Wayland).
pub struct GpuInit {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuInit {
    pub fn new() -> Self {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("Failed to find GPU adapter");

        log::info!("Using adapter: {:?}", adapter.get_info().name);

        let adapter_limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("sandpile_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
                    max_buffer_size: adapter_limits.max_buffer_size,
                    ..Default::default()
                },
                ..Default::default()
            },
        ))
        .expect("Failed to create device");

        Self { instance, adapter, device, queue }
    }
}

impl GpuState {
    pub fn new(gpu_init: GpuInit, window: Arc<Window>, dims: u32, size: u32, cell_scale: f32, palette: PaletteUniform) -> Self {
        let GpuInit { instance, adapter, device, queue } = gpu_init;

        let surface = instance.create_surface(window.clone()).unwrap();

        let win_size = window.inner_size();
        let surface_config = surface
            .get_default_config(&adapter, win_size.width, win_size.height)
            .expect("Surface not supported");
        surface.configure(&device, &surface_config);

        // Compute strides and total cells
        let mut strides = [0u32; MAX_DIMS];
        let mut total: u32 = 1;
        for d in 0..dims as usize {
            strides[d] = total;
            total = total.checked_mul(size).expect("Grid too large");
        }
        let total_cells = total;
        let threshold = 2 * dims - 1;

        let topple_params = ToppleParams {
            dims,
            size,
            threshold,
            total_cells,
            strides,
        };

        let zeros = vec![0u32; total_cells as usize];
        let zero_bytes = bytemuck::cast_slice(&zeros);

        let grid_buffers = [
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grid_a"),
                contents: zero_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            }),
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grid_b"),
                contents: zero_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            }),
        ];

        let topple_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("topple_params"),
            contents: bytemuck::bytes_of(&topple_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let status_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("status"),
            contents: &[0u8; 4],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });

        let status_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("status_readback"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Topple pipeline
        let topple_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("topple_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/topple.wgsl").into()),
        });

        let topple_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("topple_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let topple_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("topple_pl"),
                bind_group_layouts: &[&topple_bind_group_layout],
                push_constant_ranges: &[],
            });

        let topple_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("topple_pipeline"),
            layout: Some(&topple_pipeline_layout),
            module: &topple_shader,
            entry_point: Some("topple"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Two bind groups for ping-pong
        let topple_bind_groups = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("topple_bg_0"),
                layout: &topple_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: topple_params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: grid_buffers[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: grid_buffers[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: status_buffer.as_entire_binding() },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("topple_bg_1"),
                layout: &topple_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: topple_params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: grid_buffers[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: grid_buffers[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: status_buffer.as_entire_binding() },
                ],
            }),
        ];

        // Slice pipeline
        let slice_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("slice_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/slice.wgsl").into()),
        });

        let slice_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slice_out"),
            size: (size as u64) * (size as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Compute center_base for slice
        let center = size / 2;
        let mut center_base: u32 = 0;
        for d in 0..dims as usize {
            if d != 0 && d != 1 {
                center_base += center * strides[d];
            }
        }

        let slice_params = SliceParams {
            axis0: 0,
            axis1: 1,
            size,
            center_base,
            strides,
        };

        let slice_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("slice_params"),
            contents: bytemuck::bytes_of(&slice_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let slice_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("slice_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let slice_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("slice_pl"),
                bind_group_layouts: &[&slice_bind_group_layout],
                push_constant_ranges: &[],
            });

        let slice_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("slice_pipeline"),
            layout: Some(&slice_pipeline_layout),
            module: &slice_shader,
            entry_point: Some("extract_slice"),
            compilation_options: Default::default(),
            cache: None,
        });

        let slice_bind_groups = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("slice_bg_0"),
                layout: &slice_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: slice_params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: grid_buffers[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: slice_buffer.as_entire_binding() },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("slice_bg_1"),
                layout: &slice_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: slice_params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: grid_buffers[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: slice_buffer.as_entire_binding() },
                ],
            }),
        ];

        // Render pipeline
        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/render.wgsl").into()),
        });

        let render_params = RenderParams {
            viewport_size: [win_size.width as f32, win_size.height as f32],
            grid_size: size as f32,
            cell_scale,
            offset: [win_size.width as f32 / 2.0, win_size.height as f32 / 2.0],
            zoom: 1.0,
            max_grains: (2 * dims - 1) as f32,
        };

        let render_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("render_params"),
            contents: bytemuck::bytes_of(&render_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let palette_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("palette"),
            contents: bytemuck::bytes_of(&palette),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let render_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("render_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("render_pl"),
                bind_group_layouts: &[&render_bind_group_layout],
                push_constant_ranges: &[],
            });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("render_pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_config.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_bg"),
            layout: &render_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: render_params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: slice_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: palette_buffer.as_entire_binding() },
            ],
        });

        Self {
            device,
            queue,
            surface,
            surface_config,
            grid_buffers,
            current_src: 0,
            topple_pipeline,
            topple_bind_groups,
            topple_params_buffer,
            status_buffer,
            status_readback,
            slice_pipeline,
            slice_bind_groups,
            slice_params_buffer,
            slice_buffer,
            render_pipeline,
            render_bind_group,
            render_params_buffer,
            topple_params,
            total_cells,
            bg_color: palette.background(),
        }
    }

    pub fn add_grain(&self, center_idx: u32, new_value: u32) {
        self.queue.write_buffer(
            &self.grid_buffers[self.current_src],
            (center_idx as u64) * 4,
            bytemuck::bytes_of(&new_value),
        );
    }

    pub fn topple_batch(&mut self, max_passes: u32) -> bool {
        // Compute 2D dispatch to stay within 65535 limit per dimension
        let total_wg = (self.total_cells + 63) / 64;
        let wg_x = total_wg.min(65535);
        let wg_y = (total_wg + wg_x - 1) / wg_x;

        // Scale batch size down for large grids to avoid GPU timeouts (TDR).
        // Each pass dispatches total_wg workgroups; keep total invocations per
        // submission under ~500M to stay well within typical driver timeout limits.
        let max_invocations_per_submit: u64 = 500_000_000;
        let invocations_per_pass = total_wg as u64 * 64;
        let max_batch_by_size = (max_invocations_per_submit / invocations_per_pass.max(1)).max(1) as u32;
        let check_interval = max_passes.min(32).min(max_batch_by_size);
        let mut done = 0u32;

        while done < max_passes {
            let batch = check_interval.min(max_passes - done);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            for _ in 0..batch {
                encoder.clear_buffer(&self.status_buffer, 0, None);
                {
                    let mut cpass = encoder.begin_compute_pass(&Default::default());
                    cpass.set_pipeline(&self.topple_pipeline);
                    cpass.set_bind_group(0, &self.topple_bind_groups[self.current_src], &[]);
                    cpass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                self.current_src = 1 - self.current_src;
            }
            encoder.copy_buffer_to_buffer(&self.status_buffer, 0, &self.status_readback, 0, 4);
            self.queue.submit(std::iter::once(encoder.finish()));
            done += batch;

            // Readback status from last pass in this batch
            if self.read_status() == 0 {
                return true;
            }
        }
        false
    }

    fn read_status(&self) -> u32 {
        let slice = self.status_readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
        self.device.poll(wgpu::PollType::Wait).unwrap();
        receiver.recv().unwrap().unwrap();

        let data = slice.get_mapped_range();
        let count: u32 = *bytemuck::from_bytes(&data);
        drop(data);
        self.status_readback.unmap();
        count
    }

    /// Read the current value at center_idx from the GPU grid.
    pub fn read_center_value(&self, center_idx: u32) -> u32 {
        let offset = (center_idx as u64) * 4;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.grid_buffers[self.current_src],
            offset,
            &self.status_readback,
            0,
            4,
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = self.status_readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
        self.device.poll(wgpu::PollType::Wait).unwrap();
        receiver.recv().unwrap().unwrap();

        let data = slice.get_mapped_range();
        let val: u32 = *bytemuck::from_bytes(&data);
        drop(data);
        self.status_readback.unmap();
        val
    }

    pub fn extract_slice_and_render(&self) -> Result<(), wgpu::SurfaceError> {
        let frame = self.surface.get_current_texture()?;
        let view = frame.texture.create_view(&Default::default());

        let size = self.topple_params.size;
        let slice_workgroups = (size + 7) / 8;

        let mut encoder = self.device.create_command_encoder(&Default::default());

        // Slice extraction
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.slice_pipeline);
            cpass.set_bind_group(0, &self.slice_bind_groups[self.current_src], &[]);
            cpass.dispatch_workgroups(slice_workgroups, slice_workgroups, 1);
        }

        // Render
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(self.bg_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            rpass.set_pipeline(&self.render_pipeline);
            rpass.set_bind_group(0, &self.render_bind_group, &[]);
            rpass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
        Ok(())
    }

    pub fn screenshot(
        &self,
        filename: &str,
        palette: &PaletteUniform,
        max_grains: f32,
    ) {
        let size = self.topple_params.size as usize;
        let byte_size = (size * size * 4) as u64;

        // Create a readback buffer for the slice
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("screenshot_readback"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&Default::default());

        // Extract slice
        let slice_workgroups = (self.topple_params.size + 7) / 8;
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.slice_pipeline);
            cpass.set_bind_group(0, &self.slice_bind_groups[self.current_src], &[]);
            cpass.dispatch_workgroups(slice_workgroups, slice_workgroups, 1);
        }

        encoder.copy_buffer_to_buffer(&self.slice_buffer, 0, &readback, 0, byte_size);
        self.queue.submit(std::iter::once(encoder.finish()));

        // Readback
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
        if let Err(e) = self.device.poll(wgpu::PollType::Wait) {
            log::error!("Screenshot failed (GPU poll): {:?}", e);
            return;
        }
        match receiver.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                log::error!("Screenshot failed (buffer map): {:?}", e);
                return;
            }
            Err(e) => {
                log::error!("Screenshot failed (channel): {:?}", e);
                return;
            }
        }

        let data = slice.get_mapped_range();
        let grid_data: &[u32] = bytemuck::cast_slice(&data);

        // Render to image using palette
        let mut imgbuf = image::RgbaImage::new(size as u32, size as u32);
        for y in 0..size {
            for x in 0..size {
                let val = grid_data[y * size + x] as f32;
                let bucket = ((val * 3.0 / max_grains).min(3.0)) as usize;
                let c = palette.colors[bucket];
                imgbuf.put_pixel(
                    x as u32,
                    y as u32,
                    image::Rgba([
                        (c[0] * 255.0) as u8,
                        (c[1] * 255.0) as u8,
                        (c[2] * 255.0) as u8,
                        255,
                    ]),
                );
            }
        }

        drop(data);
        readback.unmap();

        match imgbuf.save(filename) {
            Ok(()) => log::info!("Screenshot saved: {}", filename),
            Err(e) => log::error!("Screenshot save failed: {:?}", e),
        }
    }

    pub fn update_render_params(&self, params: &RenderParams) {
        self.queue
            .write_buffer(&self.render_params_buffer, 0, bytemuck::bytes_of(params));
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.surface_config.width = width;
            self.surface_config.height = height;
            self.surface.configure(&self.device, &self.surface_config);
        }
    }

    pub fn center_index(&self) -> u32 {
        let center = self.topple_params.size / 2;
        let mut idx = 0u32;
        for d in 0..self.topple_params.dims as usize {
            idx += center * self.topple_params.strides[d];
        }
        idx
    }
}
