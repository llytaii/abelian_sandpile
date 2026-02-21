struct Params {
    dims: u32,
    size: u32,
    threshold: u32,
    total_cells: u32,
    strides: array<vec4<u32>, 2>,  // strides[0].xyzw = dims 0-3, strides[1].xyzw = dims 4-7
}

fn get_stride(d: u32) -> u32 {
    if d < 4u {
        return params.strides[0][d];
    }
    return params.strides[1][d - 4u];
}

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> grid_src : array<u32>;
@group(0) @binding(2) var<storage, read_write> grid_dst : array<u32>;
@group(0) @binding(3) var<storage, read_write> status : array<atomic<u32>>;

@compute @workgroup_size(64)
fn topple(@builtin(global_invocation_id) gid : vec3u, @builtin(num_workgroups) nwg : vec3u) {
    let idx = gid.x + gid.y * nwg.x * 64u;
    if idx >= params.total_cells {
        return;
    }

    let my_val = grid_src[idx];
    let two_dims = 2u * params.dims;

    var topple_count: u32 = 0u;
    if my_val > params.threshold {
        topple_count = my_val / two_dims;
    }

    var new_val: u32 = my_val - topple_count * two_dims;

    for (var d: u32 = 0u; d < params.dims; d = d + 1u) {
        let stride = get_stride(d);
        let coord = (idx / stride) % params.size;

        if coord > 0u {
            let nv = grid_src[idx - stride];
            if nv > params.threshold {
                new_val = new_val + nv / two_dims;
            }
        }

        if coord < params.size - 1u {
            let nv = grid_src[idx + stride];
            if nv > params.threshold {
                new_val = new_val + nv / two_dims;
            }
        }
    }

    grid_dst[idx] = new_val;

    if topple_count > 0u {
        atomicAdd(&status[0], 1u);
    }
}
