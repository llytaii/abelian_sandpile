mod app;
mod camera;
mod gpu;

use app::{App, Config};
use gpu::GpuInit;
use winit::event_loop::EventLoop;

fn main() {
    env_logger::init();

    let mut dims: u32 = 3;
    let mut size: u32 = 128;
    let mut max_grains: u64 = 100_000;
    let mut cell_scale: f32 = 4.0;
    let mut grains_per_frame: u32 = 1;
    let mut topple_budget: u32 = 256;
    let mut palette_name = String::from("sand");

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dims" | "-d" => {
                i += 1;
                dims = args[i].parse().expect("invalid --dims");
            }
            "--size" | "-s" => {
                i += 1;
                size = args[i].parse().expect("invalid --size");
            }
            "--max-grains" | "-m" => {
                i += 1;
                max_grains = args[i].parse().expect("invalid --max-grains");
            }
            "--cell-scale" | "-c" => {
                i += 1;
                cell_scale = args[i].parse().expect("invalid --cell-scale");
            }
            "--grains-per-frame" | "-g" => {
                i += 1;
                grains_per_frame = args[i].parse().expect("invalid --grains-per-frame");
            }
            "--topple-budget" | "-t" => {
                i += 1;
                topple_budget = args[i].parse().expect("invalid --topple-budget");
            }
            "--palette" | "-p" => {
                i += 1;
                palette_name = args[i].clone();
            }
            "--help" | "-h" => {
                println!("Usage: abelian-sandpile-gpu [OPTIONS]");
                println!("  -d, --dims N              Number of dimensions (default: 3)");
                println!("  -s, --size N              Grid size per axis (default: 128)");
                println!("  -m, --max-grains N        Max grains to add (default: 100000)");
                println!("  -c, --cell-scale N        Pixel size per cell (default: 4.0)");
                println!("  -g, --grains-per-frame N  Grains added per frame (default: 1)");
                println!("  -t, --topple-budget N     Topple passes per frame (default: 256)");
                println!("  -p, --palette NAME        Color palette: sand, ocean, fire, neon (default: sand)");
                std::process::exit(0);
            }
            _ => {
                eprintln!("Unknown argument: {}", args[i]);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let gpu_init = GpuInit::new();

    // Memory budget check
    let total_cells: u64 = (size as u64).checked_pow(dims).unwrap_or(u64::MAX);
    let buffer_bytes = total_cells * 4;
    let mem_bytes = buffer_bytes * 2; // double-buffered, uint32
    let mem_mb = mem_bytes / (1024 * 1024);
    let max_buffer = gpu_init.device.limits().max_buffer_size;
    println!(
        "Sandpile {}D, size={}, cells={}, GPU memory: {} MB (double-buffered)",
        dims, size, total_cells, mem_mb
    );
    if buffer_bytes > max_buffer {
        eprintln!(
            "ERROR: A single grid buffer ({} MB) exceeds the GPU's max buffer size ({} MB).",
            buffer_bytes / (1024 * 1024),
            max_buffer / (1024 * 1024),
        );
        eprintln!("Reduce --size or --dims.");
        std::process::exit(1);
    }

    let config = Config {
        dims,
        size,
        cell_scale,
        max_grains,
        grains_per_frame,
        topple_budget,
        palette_name,
    };

    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(winit::event_loop::ControlFlow::Poll);
    let mut app = App::new(config, gpu_init);
    event_loop.run_app(&mut app).unwrap();
}
