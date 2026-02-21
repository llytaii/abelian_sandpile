use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey, ModifiersState};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::camera::Camera2D;
use crate::gpu::{GpuInit, GpuState, PaletteUniform, RenderParams};

pub struct Config {
    pub dims: u32,
    pub size: u32,
    pub cell_scale: f32,
    pub max_grains: u64,
    pub grains_per_frame: u32,
    pub topple_budget: u32,
    pub palette_name: String,
}

pub struct App {
    pub config: Config,
    gpu_init: Option<GpuInit>,
    window: Option<Arc<Window>>,
    gpu: Option<GpuState>,
    palette: Option<PaletteUniform>,
    camera: Camera2D,
    total_grains: u64,
    center_value: u32,
    paused: bool,
    stable: bool,
    modifiers: ModifiersState,
}

impl App {
    pub fn new(config: Config, gpu_init: GpuInit) -> Self {
        let screen = config.size as f32 * config.cell_scale;
        Self {
            config,
            gpu_init: Some(gpu_init),
            window: None,
            gpu: None,
            palette: None,
            camera: Camera2D::new(screen, screen, screen),
            total_grains: 0,
            center_value: 0,
            paused: false,
            stable: false,
            modifiers: ModifiersState::empty(),
        }
    }

    fn simulate_and_render(&mut self) {
        let gpu = self.gpu.as_mut().unwrap();

        // Add grains if not paused, not done, and currently stable
        if !self.paused && self.total_grains < self.config.max_grains && self.stable {
            let grains_to_add = (self.config.grains_per_frame as u64)
                .min(self.config.max_grains - self.total_grains) as u32;
            let center_idx = gpu.center_index();
            self.center_value += grains_to_add;
            self.total_grains += grains_to_add as u64;
            gpu.add_grain(center_idx, self.center_value);
            self.stable = false;
        }

        // Topple if unstable
        if !self.stable {
            self.stable = gpu.topple_batch(self.config.topple_budget);
            if self.stable {
                // Read the actual center value back from GPU
                let center_idx = gpu.center_index();
                self.center_value = gpu.read_center_value(center_idx);
            }
        }

        // Update render params
        let win = self.window.as_ref().unwrap();
        let win_size = win.inner_size();
        let params = RenderParams {
            viewport_size: [win_size.width as f32, win_size.height as f32],
            grid_size: self.config.size as f32,
            cell_scale: self.config.cell_scale,
            offset: self.camera.offset,
            zoom: self.camera.zoom,
            max_grains: (2 * self.config.dims - 1) as f32,
        };
        gpu.update_render_params(&params);

        // Render
        match gpu.extract_slice_and_render() {
            Ok(()) => {}
            Err(wgpu::SurfaceError::Lost) => {
                let size = win.inner_size();
                gpu.resize(size.width, size.height);
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                log::error!("Out of GPU memory");
                std::process::exit(1);
            }
            Err(e) => log::warn!("Surface error: {:?}", e),
        }

        // Update title
        let title = if self.total_grains >= self.config.max_grains {
            format!(
                "Sandpile {}D — {}/{} grains (done)",
                self.config.dims, self.total_grains, self.config.max_grains
            )
        } else if self.paused {
            format!(
                "Sandpile {}D — {}/{} grains (paused)",
                self.config.dims, self.total_grains, self.config.max_grains
            )
        } else {
            format!(
                "Sandpile {}D — {}/{} grains",
                self.config.dims, self.total_grains, self.config.max_grains
            )
        };
        win.set_title(&title);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let screen = self.config.size as f32 * self.config.cell_scale;
        let attrs = WindowAttributes::default()
            .with_title("Abelian Sandpile GPU")
            .with_inner_size(winit::dpi::PhysicalSize::new(screen as u32, screen as u32));

        let window = Arc::new(event_loop.create_window(attrs).unwrap());
        let palette = PaletteUniform::by_name(&self.config.palette_name);
        let gpu_init = self.gpu_init.take().expect("GpuInit already consumed");
        let gpu = GpuState::new(
            gpu_init,
            window.clone(),
            self.config.dims,
            self.config.size,
            self.config.cell_scale,
            palette,
        );
        self.window = Some(window);
        self.gpu = Some(gpu);
        self.palette = Some(palette);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),

            WindowEvent::RedrawRequested => {
                self.simulate_and_render();
                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }

            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                }
                self.camera.handle_resize(size.width as f32, size.height as f32);
            }

            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
            }

            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::Space) => {
                            self.paused = !self.paused;
                        }
                        PhysicalKey::Code(KeyCode::KeyS)
                            if self.modifiers.control_key() =>
                        {
                            let filename = format!(
                                "sandpile_{}d_{}.png",
                                self.config.dims, self.total_grains
                            );
                            if let (Some(gpu), Some(palette)) =
                                (&self.gpu, &self.palette)
                            {
                                let max_g = (2 * self.config.dims - 1) as f32;
                                gpu.screenshot(&filename, palette, max_g);
                            }
                        }
                        PhysicalKey::Code(KeyCode::Home) => {
                            let grid_world = self.config.size as f32 * self.config.cell_scale;
                            self.camera.center_on_grid(grid_world);
                        }
                        PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                        _ => {}
                    }
                }
            }

            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 100.0,
                };
                self.camera.handle_scroll(dy, self.camera.last_pos);
            }

            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Right || button == MouseButton::Middle {
                    if state == ElementState::Pressed {
                        self.camera.start_drag([0.0, 0.0]); // position set by CursorMoved
                    } else {
                        self.camera.stop_drag();
                    }
                }
            }

            WindowEvent::CursorMoved { position, .. } => {
                let pos = [position.x as f32, position.y as f32];
                self.camera.handle_move(pos);
            }

            _ => {}
        }
    }
}
