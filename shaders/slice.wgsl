struct Params {
    axis0: u32,
    axis1: u32,
    size: u32,
    center_base: u32,
    strides: array<vec4<u32>, 2>,  // strides[0].xyzw = dims 0-3, strides[1].xyzw = dims 4-7
}

fn get_stride(d: u32) -> u32 {
    if d < 4u {
        return params.strides[0][d];
    }
    return params.strides[1][d - 4u];
}

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> grid : array<u32>;
@group(0) @binding(2) var<storage, read_write> slice_out : array<u32>;

@compute @workgroup_size(8, 8)
fn extract_slice(@builtin(global_invocation_id) gid : vec3u) {
    let x = gid.x;
    let y = gid.y;

    if x >= params.size || y >= params.size {
        return;
    }

    let grid_idx = params.center_base
                 + x * get_stride(params.axis0)
                 + y * get_stride(params.axis1);

    slice_out[y * params.size + x] = grid[grid_idx];
}
