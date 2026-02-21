pub struct Camera2D {
    pub offset: [f32; 2],
    pub zoom: f32,
    dragging: bool,
    pub last_pos: [f32; 2],
    viewport: [f32; 2],
}

impl Camera2D {
    pub fn new(viewport_w: f32, viewport_h: f32, grid_world_size: f32) -> Self {
        let grid_center = grid_world_size / 2.0;
        Self {
            offset: [
                viewport_w / 2.0 - grid_center,
                viewport_h / 2.0 - grid_center,
            ],
            zoom: 1.0,
            dragging: false,
            last_pos: [0.0; 2],
            viewport: [viewport_w, viewport_h],
        }
    }

    /// Center and fit the entire grid in the current viewport.
    pub fn center_on_grid(&mut self, grid_world_size: f32) {
        let fit_x = self.viewport[0] * 0.9 / grid_world_size;
        let fit_y = self.viewport[1] * 0.9 / grid_world_size;
        self.zoom = fit_x.min(fit_y).clamp(0.05, 50.0);
        let grid_center = grid_world_size / 2.0;
        self.offset = [
            self.viewport[0] / 2.0 - grid_center * self.zoom,
            self.viewport[1] / 2.0 - grid_center * self.zoom,
        ];
    }

    /// Adjust camera on viewport resize: scale zoom proportionally, keep center stable.
    pub fn handle_resize(&mut self, new_width: f32, new_height: f32) {
        let scale = (new_width / self.viewport[0]).min(new_height / self.viewport[1]);
        let old_center_world = [
            (self.viewport[0] / 2.0 - self.offset[0]) / self.zoom,
            (self.viewport[1] / 2.0 - self.offset[1]) / self.zoom,
        ];
        self.zoom = (self.zoom * scale).clamp(0.05, 50.0);
        self.viewport = [new_width, new_height];
        self.offset = [
            new_width / 2.0 - old_center_world[0] * self.zoom,
            new_height / 2.0 - old_center_world[1] * self.zoom,
        ];
    }

    pub fn handle_scroll(&mut self, delta_y: f32, mouse_pos: [f32; 2]) {
        let old_world = self.screen_to_world(mouse_pos);
        self.zoom *= 1.0 + delta_y * 0.2;
        self.zoom = self.zoom.clamp(0.05, 50.0);
        let new_world = self.screen_to_world(mouse_pos);
        self.offset[0] += (new_world[0] - old_world[0]) * self.zoom;
        self.offset[1] += (new_world[1] - old_world[1]) * self.zoom;
    }

    pub fn start_drag(&mut self, pos: [f32; 2]) {
        self.dragging = true;
        self.last_pos = pos;
    }

    pub fn stop_drag(&mut self) {
        self.dragging = false;
    }

    pub fn handle_move(&mut self, pos: [f32; 2]) {
        if self.dragging {
            let dx = pos[0] - self.last_pos[0];
            let dy = pos[1] - self.last_pos[1];
            self.offset[0] += dx;
            self.offset[1] += dy;
        }
        self.last_pos = pos;
    }

    fn screen_to_world(&self, screen: [f32; 2]) -> [f32; 2] {
        [
            (screen[0] - self.offset[0]) / self.zoom,
            (screen[1] - self.offset[1]) / self.zoom,
        ]
    }
}
