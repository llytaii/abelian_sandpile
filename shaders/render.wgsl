struct RenderParams {
    viewport_size: vec2f,
    grid_size: f32,
    cell_scale: f32,
    offset: vec2f,
    zoom: f32,
    max_grains: f32,
}

struct Palette {
    colors: array<vec4f, 4>,
}

struct VertexOutput {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@group(0) @binding(0) var<uniform> params: RenderParams;
@group(0) @binding(1) var<storage, read> slice_data: array<u32>;
@group(0) @binding(2) var<uniform> palette: Palette;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    // Fullscreen triangle: 3 vertices cover entire clip space
    var out: VertexOutput;
    let x = f32(i32(vi & 1u)) * 4.0 - 1.0;
    let y = f32(i32(vi >> 1u)) * 4.0 - 1.0;
    out.pos = vec4f(x, y, 0.0, 1.0);
    out.uv = vec2f((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let screen_px = in.uv * params.viewport_size;
    let world_px = (screen_px - params.offset) / params.zoom;
    let gx = i32(floor(world_px.x / params.cell_scale));
    let gy = i32(floor(world_px.y / params.cell_scale));
    let grid_size_i = i32(params.grid_size);

    if gx < 0 || gx >= grid_size_i || gy < 0 || gy >= grid_size_i {
        return palette.colors[0];
    }

    let cell_val = f32(slice_data[u32(gy) * u32(params.grid_size) + u32(gx)]);
    let bucket = u32(min(cell_val * 3.0 / params.max_grains, 3.0));
    return palette.colors[bucket];
}
