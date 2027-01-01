use std::{f32::consts::PI, num::NonZeroU32};

use femtovg::{Canvas, Color, ImageFlags, ImageId, Paint, Path, RenderTarget, renderer::OpenGl};
use glutin::{
    config::ConfigTemplateBuilder,
    context::{ContextAttributesBuilder, PossiblyCurrentContext},
    display::GetGlDisplay,
    prelude::*,
    surface::{Surface, WindowSurface},
};
use glutin_winit::{DisplayBuilder, GlWindow};
use raw_window_handle::HasWindowHandle;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowAttributes, WindowId},
};

use netcdf_reader::{self, NcFile};

//display settings
const ZOOM_SCALE: f32 = 15.0; // para o placeholder flow 300
const DISPLAY_OFFSET_X: f32 = 1200.0; //ZOOM_SCALE / 3.0
const DISPLAY_OFFSET_Y: f32 = 120.0; //ZOOM_SCALE / 3.0
const DISPLAY_WIDTH: f32 = 300.0 / 150.0 * 400.0;
const DISPLAY_HEIGHT: f32 = 300.0 / 150.0 * 250.0;
const FTLE_DISPLAY_COLOR_MAX: f32 = 0.5;

//particle settings
const AMOUNT_OF_PARTICLES: i32 = 0;
const CENTER_SPAWN_X: f32 = 1.0;
const X_AMPLITUDE: f32 = 1.0;
const CENTER_SPAWN_Y: f32 = 0.5;
const Y_AMPLITUDE: f32 = 0.5;

//ftle render settings
const GRID_COLS: f32 = 400.0;
const GRID_ROWS: f32 = GRID_COLS / 2.0;
const GRID_CALC_T0: f32 = 0.0;
const GRID_CALC_TF: f32 = 10.0;

const DYNAMIC_FTLE: bool = false;
const SHOW_FTLE_HEATMAP: bool = false;
const SHOW_REAL_MATERIAL_BARRIER: bool = true;
const BARRIER_INSTANT: f32 = 0.0;
const BARRIER_TOLERANCE: f32 = 0.3;

const FTLE_PERIOD: f32 = 20.0; //depende da função fluxo que estamos utilizando
const TIME_PER_FTLE: f32 = 0.2;

//simulation settings
const TIME_BETWEEN_SAMPLES: f32 = 1.0; //EM DIAS (CHECAR O DATASET)
const ANIMATION_DT: f32 = 0.05; // quanto tempo (em dias) avança por frame

const USE_REAL_DATA: bool = true;
const SHOW_REAL_FLOW: bool = false;
const EARTH_RADIUS: f32 = 6378137.0;

#[derive(Clone, Copy, Debug)]
struct Particle {
    x: f32,
    y: f32,
}
#[derive(Clone, Copy, Debug)]
struct FtleCell {
    screen_x: f32,
    screen_y: f32,
    cell_w: f32,
    cell_h: f32,
    color: (u8, u8, u8),
}

impl Default for Particle {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0 }
    }
}

struct AppState {
    window: Window,
    gl_surface: Surface<WindowSurface>,
    gl_context: PossiblyCurrentContext,
    canvas: Canvas<OpenGl>,
    color: u8,
    is_dragging: bool,
    last_mouse_pos: (f32, f32),
    mouse_pos: (f32, f32),
    zoom: f32,
    offset_x: f32,
    offset_y: f32,
    particles: Vec<Particle>,
    barrier_particles: Vec<Particle>,
    current_time: f32,
    ftle_cells_imgs: Vec<femtovg::ImageId>,
    time_arr: ndarray::ArrayD<f64>,
    depth_arr: ndarray::ArrayD<f32>,
    lat_arr: ndarray::ArrayD<f32>,
    lon_arr: ndarray::ArrayD<f32>,
    mercator_grid: Vec<Vec<(f32, f32)>>,
    uo_arr: ndarray::ArrayD<f32>,
    vo_arr: ndarray::ArrayD<f32>,
}

#[derive(Default)]
struct App {
    state: Option<AppState>,
}

fn placeholder_velocity_field(x: f32, y: f32, t: f32) -> (f32, f32) {
    //receives position and time, returns velocity

    let epsilon: f32 = 0.25;
    let a = 0.1;
    let omega = 2.0 * PI / 10.0;

    let f =
        epsilon * ((omega * t).sin()) * x.powi(2) + (1.0 - 2.0 * epsilon * ((omega * t).sin())) * x;
    let delf_del_x =
        epsilon * ((omega * t).sin()) * 2.0 * x - 2.0 * epsilon * ((omega * t).sin()) + 1.0;

    return (
        -PI * a * ((PI * f).sin()) * ((PI * y).cos()),
        PI * a * ((PI * f).cos()) * ((PI * y).sin()) * delf_del_x,
    );
}

fn rk4_advect(mut x: f32, mut y: f32, mut t: f32, t_end: f32, steps: usize) -> (f32, f32) {
    if steps == 0 || (t_end - t).abs() < 1e-6 {
        return (x, y);
    }
    let dt = (t_end - t) / steps as f32;

    for _ in 0..steps {
        let (k1_x, k1_y) = placeholder_velocity_field(x, y, t);
        let (k2_x, k2_y) =
            placeholder_velocity_field(x + 0.5 * dt * k1_x, y + 0.5 * dt * k1_y, t + 0.5 * dt);
        let (k3_x, k3_y) =
            placeholder_velocity_field(x + 0.5 * dt * k2_x, y + 0.5 * dt * k2_y, t + 0.5 * dt);
        let (k4_x, k4_y) = placeholder_velocity_field(x + dt * k3_x, y + dt * k3_y, t + dt);

        x += (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x);
        y += (dt / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y);
        t += dt;
    }

    (x, y)
}

fn deformation_gradient(x0: f32, y0: f32, t0: f32, t: f32) -> [f32; 4] {
    let delta = 1e-3; // perturbação infinitesimal controlada
    let steps = ((t - t0).abs() * 20.0).max(10.0) as usize;

    let (px_plus, py_plus) = rk4_advect(x0 + delta, y0, t0, t, steps); //+delta no x
    let (px_minus, py_minus) = rk4_advect(x0 - delta, y0, t0, t, steps); //-delta no x
    let (qx_plus, qy_plus) = rk4_advect(x0, y0 + delta, t0, t, steps); //+delta no y
    let (qx_minus, qy_minus) = rk4_advect(x0, y0 - delta, t0, t, steps); //-delta no y

    let two_delta = 2.0 * delta;

    [
        (px_plus - px_minus) / two_delta, // dF1/dx0
        (qx_plus - qx_minus) / two_delta, // dF1/dy0
        (py_plus - py_minus) / two_delta, // dF2/dx0
        (qy_plus - qy_minus) / two_delta, // dF2/dy0
    ]
}

fn real_deformation_gradient(
    x0: f32,
    y0: f32,
    t0: f32,
    t: f32,
    mercator_grid: &Vec<Vec<(f32, f32)>>,
    uo_arr: &ndarray::ArrayD<f32>,
    vo_arr: &ndarray::ArrayD<f32>,
    mercator_grid_d: (f32, f32),
    amount_of_time_samples: usize,
) -> [f32; 4] {
    let delta = (mercator_grid_d.0 * 0.1).abs().max(100.0);
    let steps = ((t - t0).abs() * 20.0).max(10.0) as usize;

    let (px_plus, py_plus) = rk4_advect_real(
        (x0 + delta, y0),
        t0,
        t,
        steps,
        mercator_grid,
        uo_arr,
        vo_arr,
        mercator_grid_d,
        amount_of_time_samples,
    ); //+delta no x
    let (px_minus, py_minus) = rk4_advect_real(
        (x0 - delta, y0),
        t0,
        t,
        steps,
        mercator_grid,
        uo_arr,
        vo_arr,
        mercator_grid_d,
        amount_of_time_samples,
    ); //-delta no x
    let (qx_plus, qy_plus) = rk4_advect_real(
        (x0, y0 + delta),
        t0,
        t,
        steps,
        mercator_grid,
        uo_arr,
        vo_arr,
        mercator_grid_d,
        amount_of_time_samples,
    ); //+delta no y
    let (qx_minus, qy_minus) = rk4_advect_real(
        (x0, y0 - delta),
        t0,
        t,
        steps,
        mercator_grid,
        uo_arr,
        vo_arr,
        mercator_grid_d,
        amount_of_time_samples,
    ); //-delta no y

    let two_delta = 2.0 * delta;

    [
        (px_plus - px_minus) / two_delta, // dF1/dx0
        (qx_plus - qx_minus) / two_delta, // dF1/dy0
        (py_plus - py_minus) / two_delta, // dF2/dx0
        (qy_plus - qy_minus) / two_delta, // dF2/dy0
    ]
}

fn cauchy_green_tensor(deformation_matrix: [f32; 4]) -> [f32; 4] {
    let mut result = [f32::default(); 4];

    result[0] = deformation_matrix[0] * deformation_matrix[0]
        + deformation_matrix[2] * deformation_matrix[2];
    result[1] = deformation_matrix[0] * deformation_matrix[1]
        + deformation_matrix[2] * deformation_matrix[3];
    result[2] = deformation_matrix[1] * deformation_matrix[0]
        + deformation_matrix[3] * deformation_matrix[2];
    result[3] = deformation_matrix[1] * deformation_matrix[1]
        + deformation_matrix[3] * deformation_matrix[3];

    return result;
}

fn compute_ftle(cauchy_green: [f32; 4], dt: f32) -> f32 {
    let lambda2 = (cauchy_green[0]
        + cauchy_green[3]
        + ((cauchy_green[0] - cauchy_green[3]).powi(2) + 4.0 * cauchy_green[1].powi(2)).sqrt())
        / 2.0;
    if lambda2 <= 1.0 || dt.abs() < 1e-4 {
        return 0.0;
    }
    return (0.5 / dt.abs()) * lambda2.ln();
}

fn generate_initial_particles(amount: i32) -> Vec<Particle> {
    let mut particles = vec![Particle::default(); amount as usize];

    let initial_x = CENTER_SPAWN_X - X_AMPLITUDE;
    let final_x = CENTER_SPAWN_X + X_AMPLITUDE;

    let initial_y = CENTER_SPAWN_Y - Y_AMPLITUDE;
    let final_y = CENTER_SPAWN_Y + Y_AMPLITUDE;

    let mut increment_x = 0.0;
    let mut increment_y = 0.0;

    let distance_between_particles =
        ((final_x - initial_x) * (final_y - initial_y) / amount as f32).sqrt();

    for particle in &mut particles {
        particle.x = initial_x + increment_x as f32;
        increment_x += distance_between_particles;
        particle.y = initial_y + increment_y as f32;
        if initial_x + increment_x > final_x {
            increment_x = 0.0;
            increment_y += distance_between_particles;
        }
    }

    return particles;
}

fn generate_initial_particles_real(
    amount: i32,
    initial_x: f32,
    final_x: f32,
    initial_y: f32,
    final_y: f32,
) -> Vec<Particle> {
    let mut particles = vec![Particle::default(); amount as usize];

    let mut increment_x = 0.0;
    let mut increment_y = 0.0;

    let distance_between_particles =
        ((final_x - initial_x) * (final_y - initial_y) / amount as f32).sqrt();

    for particle in &mut particles {
        particle.x = initial_x + increment_x as f32;
        increment_x += distance_between_particles;
        particle.y = initial_y + increment_y as f32;
        if initial_x + increment_x > final_x {
            increment_x = 0.0;
            increment_y += distance_between_particles;
        }
    }

    return particles;
}

fn turbo_heat_map(t: f32, max: f32) -> (u8, u8, u8) {
    // Clamp t to [0, 1]
    let t = t / max;

    // Approximate component curves
    let r = (1.5 - (4.0 * t - 3.0).abs()).clamp(0.0, 1.0);
    let g = (1.5 - (4.0 * t - 2.0).abs()).clamp(0.0, 1.0);
    let b = (1.5 - (4.0 * t - 1.0).abs()).clamp(0.0, 1.0);

    return (
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
    );
}

fn precompute_ftle_grid(t0: f32, t_f: f32, calc_barrier: bool) -> (Vec<FtleCell>, Vec<Particle>) {
    let x_min = 0.0;
    let x_max = 2.0;
    let y_min = 0.0;
    let y_max = 1.0;

    let dx = (x_max - x_min) / GRID_COLS as f32;
    let dy = (y_max - y_min) / GRID_ROWS as f32;

    let mut cells = vec![
        FtleCell {
            screen_x: 0.0,
            screen_y: 0.0,
            cell_w: 0.0,
            cell_h: 0.0,
            color: (0, 0, 0)
        };
        (GRID_ROWS * GRID_COLS) as usize
    ];

    let mut barrier_particles = Vec::new();

    for row in 0..GRID_ROWS as i32 {
        let y = y_min + (row as f32 + 0.5) * dy;
        for col in 0..GRID_COLS as i32 {
            let x = x_min + (col as f32 + 0.5) * dx;

            let grad = deformation_gradient(x, y, t0, t_f);
            let cg = cauchy_green_tensor(grad);
            let ftle = compute_ftle(cg, t_f - t0);

            cells[(row * GRID_COLS as i32 + col) as usize] = FtleCell {
                screen_x: x * ZOOM_SCALE + DISPLAY_OFFSET_X,
                screen_y: y * ZOOM_SCALE + DISPLAY_OFFSET_Y,
                cell_w: dx * ZOOM_SCALE,
                cell_h: dy * ZOOM_SCALE,
                color: turbo_heat_map(ftle, FTLE_DISPLAY_COLOR_MAX),
            };

            if calc_barrier
                && SHOW_REAL_MATERIAL_BARRIER
                && ftle > FTLE_DISPLAY_COLOR_MAX * BARRIER_TOLERANCE
            {
                barrier_particles.push(Particle { x, y });
            }
        }
    }
    (cells, barrier_particles)
}

fn precompute_real_ftle_grid(
    t0: f32,
    t_f: f32,
    calc_barrier: bool,
    mercator_grid: &Vec<Vec<(f32, f32)>>,
    uo_arr: &ndarray::ArrayD<f32>,
    vo_arr: &ndarray::ArrayD<f32>,
    mercator_grid_d: (f32, f32),
    amount_of_time_samples: usize,
    zoom: f32,
    offset_x: f32,
    offset_y: f32,
) -> (Vec<FtleCell>, Vec<Particle>) {
    let (x_min, y_min) = mercator_grid[0][0];
    let (x_max, y_max) = mercator_grid[mercator_grid.len() - 1][mercator_grid[0].len() - 1];

    let dx = (x_max - x_min) / GRID_COLS as f32;
    let dy = (y_max - y_min) / GRID_ROWS as f32;

    let mut cells = vec![
        FtleCell {
            screen_x: 0.0,
            screen_y: 0.0,
            cell_w: 0.0,
            cell_h: 0.0,
            color: (0, 0, 0)
        };
        (GRID_ROWS * GRID_COLS) as usize
    ];

    let mut barrier_particles = Vec::new();

    for row in 0..GRID_ROWS as i32 {
        let y = y_min + (row as f32 + 0.5) * dy;
        for col in 0..GRID_COLS as i32 {
            let x = x_min + (col as f32 + 0.5) * dx;

            let grad = real_deformation_gradient(
                x,
                y,
                t0,
                t_f,
                mercator_grid,
                uo_arr,
                vo_arr,
                mercator_grid_d,
                amount_of_time_samples,
            );
            let cg = cauchy_green_tensor(grad);
            let ftle = compute_ftle(cg, t_f - t0);

            cells[(row * GRID_COLS as i32 + col) as usize] = FtleCell {
                screen_x: x * zoom + offset_x,
                screen_y: y * zoom + offset_y,
                cell_w: dx * zoom,
                cell_h: dy * zoom,
                color: turbo_heat_map(ftle, FTLE_DISPLAY_COLOR_MAX),
            };

            if calc_barrier
                && SHOW_REAL_MATERIAL_BARRIER
                && ftle > FTLE_DISPLAY_COLOR_MAX * BARRIER_TOLERANCE
            {
                barrier_particles.push(Particle { x, y });
            }
        }
    }
    (cells, barrier_particles)
}

fn latlon_mercator_xy(lat: f32, lon: f32) -> (f32, f32) {
    let x = EARTH_RADIUS * lon.to_radians();
    let y = EARTH_RADIUS
        * (std::f32::consts::FRAC_PI_4 + lat.to_radians() / 2.0)
            .tan()
            .ln();
    (x, y)
}

fn linear_interpol(curr: f32, next: f32, tf: f32, dt: f32) -> f32 {
    let dy = next - curr;
    let dx = tf;
    let a = dy / dx;

    return a * dt + curr;
}

fn bilinear_interpol(
    delta_pos: (f32, f32),
    delta_final: (f32, f32),
    top_left: f32,
    top_right: f32,
    bottom_left: f32,
    bottom_right: f32,
) -> (f32) {
    let cima = linear_interpol(top_left, top_right, delta_final.0, delta_pos.0);
    let baixo = linear_interpol(bottom_left, bottom_right, delta_final.0, delta_pos.0);

    let interpol = linear_interpol(cima, baixo, delta_final.1, delta_pos.1);

    interpol
}

fn real_velocity_field(
    i: usize,
    j: usize,
    vo_arr: &ndarray::ArrayD<f32>,
    uo_arr: &ndarray::ArrayD<f32>,
    mercator_grid: &Vec<Vec<(f32, f32)>>,
    current_time: f32,
    amount_of_time_samples: usize,
    particle_d: (f32, f32),
    mercator_grid_d: (f32, f32),
) -> (f32, f32) {
    if i == (mercator_grid.len() - 1) && j != (mercator_grid[0].len() - 1) {
        //lateral inferior (linear simples)

        let vo_0 = linear_interpol(
            vo_arr[[(current_time as usize) % amount_of_time_samples, 0, i, j]],
            vo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo_0 = linear_interpol(
            uo_arr[[(current_time as usize) % amount_of_time_samples, 0, i, j]],
            uo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let vo_1 = linear_interpol(
            vo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i,
                j + 1,
            ]],
            vo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j + 1,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo_1 = linear_interpol(
            uo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i,
                j + 1,
            ]],
            uo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j + 1,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let interpol_uo = linear_interpol(uo_0, uo_1, mercator_grid_d.0, particle_d.0);
        let interpol_vo = linear_interpol(vo_0, vo_1, mercator_grid_d.0, particle_d.0);

        (interpol_uo, interpol_vo)
    } else if j == (mercator_grid[0].len() - 1) && i != (mercator_grid.len() - 1) {
        //lateral direita (linear simples)
        let vo_0 = linear_interpol(
            vo_arr[[(current_time as usize) % amount_of_time_samples, 0, i, j]],
            vo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo_0 = linear_interpol(
            uo_arr[[(current_time as usize) % amount_of_time_samples, 0, i, j]],
            uo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let vo_1 = linear_interpol(
            vo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i + 1,
                j,
            ]],
            vo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i + 1,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo_1 = linear_interpol(
            uo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i + 1,
                j,
            ]],
            uo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i + 1,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let interpol_uo = linear_interpol(uo_0, uo_1, mercator_grid_d.1, particle_d.1);
        let interpol_vo = linear_interpol(vo_0, vo_1, mercator_grid_d.1, particle_d.1);

        (interpol_uo, interpol_vo)
    } else if i == (mercator_grid.len() - 1) && j == (mercator_grid[0].len() - 1) {
        //diagonal inferior direita (apenas esse valor)
        let vo_0 = linear_interpol(
            vo_arr[[(current_time as usize) % amount_of_time_samples, 0, i, j]],
            vo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo_0 = linear_interpol(
            uo_arr[[(current_time as usize) % amount_of_time_samples, 0, i, j]],
            uo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );
        (uo_0, vo_0)
    } else {
        //bilinear

        let vo_0 = linear_interpol(
            vo_arr[[(current_time as usize) % amount_of_time_samples, 0, i, j]],
            vo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo_0 = linear_interpol(
            uo_arr[[(current_time as usize) % amount_of_time_samples, 0, i, j]],
            uo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let vo_1 = linear_interpol(
            vo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i,
                j + 1,
            ]],
            vo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j + 1,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo_1 = linear_interpol(
            uo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i,
                j + 1,
            ]],
            uo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i,
                j + 1,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let vo_2 = linear_interpol(
            vo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i + 1,
                j,
            ]],
            vo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i + 1,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo_2 = linear_interpol(
            uo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i + 1,
                j,
            ]],
            uo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i + 1,
                j,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let vo_3 = linear_interpol(
            vo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i + 1,
                j + 1,
            ]],
            vo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i + 1,
                j + 1,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo_3 = linear_interpol(
            uo_arr[[
                (current_time as usize) % amount_of_time_samples,
                0,
                i + 1,
                j + 1,
            ]],
            uo_arr[[
                (current_time as usize + 1) % amount_of_time_samples,
                0,
                i + 1,
                j + 1,
            ]],
            TIME_BETWEEN_SAMPLES,
            current_time % 1.0,
        );

        let uo = bilinear_interpol(
            (particle_d.0, particle_d.1),
            (mercator_grid_d.0, mercator_grid_d.1),
            uo_0,
            uo_1,
            uo_2,
            uo_3,
        );
        let vo = bilinear_interpol(
            (particle_d.0, particle_d.1),
            (mercator_grid_d.0, mercator_grid_d.1),
            vo_0,
            vo_1,
            vo_2,
            vo_3,
        );

        (uo, vo)
    }
}

fn rk4_advect_real(
    mut pos: (f32, f32),
    mut t: f32,
    t_end: f32,
    steps: usize,
    mercator_grid: &Vec<Vec<(f32, f32)>>,
    uo_arr: &ndarray::ArrayD<f32>,
    vo_arr: &ndarray::ArrayD<f32>,
    mercator_grid_d: (f32, f32),
    amount_of_time_samples: usize,
) -> (f32, f32) {
    if steps == 0 || (t_end - t).abs() < 1e-6 {
        return pos;
    }
    let dt = (t_end - t) / steps as f32;

    for _ in 0..steps {
        let i1 = ((pos.1 - mercator_grid[0][0].1).div_euclid(mercator_grid_d.1))
            .clamp(0.0, (mercator_grid.len() - 1) as f32) as usize;
        let j1 = ((pos.0 - mercator_grid[0][0].0).div_euclid(mercator_grid_d.0))
            .clamp(0.0, (mercator_grid[0].len() - 1) as f32) as usize;

        let particle_dx1 = pos.0 - (mercator_grid[i1][j1].0);
        let particle_dy1 = pos.1 - (mercator_grid[i1][j1].1);

        let k1 = real_velocity_field(
            i1,
            j1,
            vo_arr,
            uo_arr,
            &mercator_grid,
            t,
            amount_of_time_samples,
            (particle_dx1, particle_dy1),
            (mercator_grid_d.0, mercator_grid_d.1),
        );

        let pos_k2 = (
            pos.0 + 0.5 * dt * k1.0 * 86400.0,
            pos.1 + 0.5 * dt * k1.1 * 86400.0,
        );

        let i2 = ((pos_k2.1 - mercator_grid[0][0].1).div_euclid(mercator_grid_d.1))
            .clamp(0.0, (mercator_grid.len() - 1) as f32) as usize;
        let j2 = ((pos_k2.0 - mercator_grid[0][0].0).div_euclid(mercator_grid_d.0))
            .clamp(0.0, (mercator_grid[0].len() - 1) as f32) as usize;

        let particle_dx2 = pos_k2.0 - (mercator_grid[i2][j2].0);
        let particle_dy2 = pos_k2.1 - (mercator_grid[i2][j2].1);

        let k2 = real_velocity_field(
            i2,
            j2,
            vo_arr,
            uo_arr,
            &mercator_grid,
            t + 0.5 * dt,
            amount_of_time_samples,
            (particle_dx2, particle_dy2),
            (mercator_grid_d.0, mercator_grid_d.1),
        );

        let pos_k3 = (
            pos.0 + 0.5 * dt * k2.0 * 86400.0,
            pos.1 + 0.5 * dt * k2.1 * 86400.0,
        );

        let i3 = ((pos_k3.1 - mercator_grid[0][0].1).div_euclid(mercator_grid_d.1))
            .clamp(0.0, (mercator_grid.len() - 1) as f32) as usize;
        let j3 = ((pos_k3.0 - mercator_grid[0][0].0).div_euclid(mercator_grid_d.0))
            .clamp(0.0, (mercator_grid[0].len() - 1) as f32) as usize;

        let particle_dx3 = pos_k3.0 - (mercator_grid[i3][j3].0);
        let particle_dy3 = pos_k3.1 - (mercator_grid[i3][j3].1);

        let k3 = real_velocity_field(
            i3,
            j3,
            vo_arr,
            uo_arr,
            &mercator_grid,
            t + 0.5 * dt,
            amount_of_time_samples,
            (particle_dx3, particle_dy3),
            (mercator_grid_d.0, mercator_grid_d.1),
        );

        let pos_k4 = (pos.0 + dt * k3.0 * 86400.0, pos.1 + dt * k3.1 * 86400.0);

        let i4 = ((pos_k4.1 - mercator_grid[0][0].1).div_euclid(mercator_grid_d.1))
            .clamp(0.0, (mercator_grid.len() - 1) as f32) as usize;
        let j4 = ((pos_k4.0 - mercator_grid[0][0].0).div_euclid(mercator_grid_d.0))
            .clamp(0.0, (mercator_grid[0].len() - 1) as f32) as usize;

        let particle_dx4 = pos_k4.0 - (mercator_grid[i4][j4].0);
        let particle_dy4 = pos_k4.1 - (mercator_grid[i4][j4].1);

        let k4 = real_velocity_field(
            i4,
            j4,
            vo_arr,
            uo_arr,
            &mercator_grid,
            t + dt,
            amount_of_time_samples,
            (particle_dx4, particle_dy4),
            (mercator_grid_d.0, mercator_grid_d.1),
        );

        pos.0 += (dt / 6.0) * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0) * 86400.0;
        pos.1 += (dt / 6.0) * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1) * 86400.0; // segundos em um dia

        t += dt;
    }

    pos
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }

        let window_attributes = WindowAttributes::default()
            .with_title("Iniciação Científica - 2026")
            .with_inner_size(LogicalSize::new(DISPLAY_WIDTH, DISPLAY_HEIGHT));

        let template = ConfigTemplateBuilder::new();
        let display_builder = DisplayBuilder::new().with_window_attributes(Some(window_attributes));

        let (window, gl_config) = display_builder
            .build(event_loop, template, |configs| {
                configs.into_iter().next().unwrap()
            })
            .expect("Failed to build GL display and window");

        let window = window.expect("Failed to create window");
        let gl_display = gl_config.display();

        // Window handle extraction
        let raw_window_handle = window
            .window_handle()
            .expect("Failed to get window handle")
            .as_raw();

        let context_attributes = ContextAttributesBuilder::new().build(Some(raw_window_handle));
        let not_current_gl_context = unsafe {
            gl_display
                .create_context(&gl_config, &context_attributes)
                .expect("Failed to create GL context")
        };

        let surface_attributes = window
            .build_surface_attributes(Default::default())
            .expect("Failed to build surface attributes");

        let gl_surface = unsafe {
            gl_display
                .create_window_surface(&gl_config, &surface_attributes)
                .expect("Failed to create window surface")
        };

        let gl_context = not_current_gl_context
            .make_current(&gl_surface)
            .expect("Failed to make GL context current");

        let renderer = unsafe {
            OpenGl::new_from_function_cstr(|s| gl_display.get_proc_address(s) as *const _)
                .expect("Cannot create OpenGl renderer")
        };

        let mut canvas = Canvas::new(renderer).expect("Cannot create Canvas");

        let cache_width = DISPLAY_WIDTH as usize;
        let cache_height = DISPLAY_HEIGHT as usize;

        let mut cached_img_ids: Vec<ImageId> = vec![];

        let file = NcFile::open("cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m_1797782884241.nc")
            .expect("não foi possível abrir o arquivo .nc");

        println!("Format: {:?}", file.format());

        // List variables and shapes
        for var in file
            .variables()
            .expect("não foi possível ler as variáveis do arquivo.")
        {
            println!("Variable: {} | Shape: {:?}", var.name(), var.shape());
        }

        let lat_arr = file
            .read_variable("latitude")
            .expect("não foi possível acessar a variável 'latitude'");
        let lon_arr = file
            .read_variable("longitude")
            .expect("não foi possível acessar a variável 'longitude'");

        let mut mercator_grid: Vec<Vec<(f32, f32)>> =
            vec![vec![(0.0, 0.0); lon_arr.len() as usize]; lat_arr.len() as usize];

        for (i, lat) in lat_arr.iter().enumerate() {
            for (j, lon) in lon_arr.iter().enumerate() {
                mercator_grid[i][j] = latlon_mercator_xy(*lat, *lon);
            }
        }

        let (first_x, first_y) = mercator_grid[0][0];
        let (last_x, last_y) = mercator_grid[mercator_grid.len() - 1][mercator_grid[0].len() - 1];

        let zoom_scale = (200.0 - DISPLAY_WIDTH) / (first_x - last_x);
        let display_offset_x = 100.0 - first_x * zoom_scale;
        let display_offset_y = 20.0 - first_y * zoom_scale;

        let time_arr = file
            .read_variable("time")
            .expect("não foi possível acessar a variável 'time'");
        let depth_arr = file
            .read_variable("depth")
            .expect("não foi possível acessar a variável 'depth'");

        let uo_arr = file
            .read_variable("uo")
            .expect("não foi possível acessar a variável 'uo'");
        let vo_arr = file
            .read_variable("vo")
            .expect("não foi possível acessar a variável 'vo'");

        let mercator_grid_dx_phys = mercator_grid[0][1].0 - mercator_grid[0][0].0;
        let mercator_grid_dy_phys = mercator_grid[1][0].1 - mercator_grid[0][0].1;

        let amount_of_time_samples = time_arr.len();

        let mut barrier_particles = Vec::new();

        if SHOW_FTLE_HEATMAP {
            if DYNAMIC_FTLE {
                let mut every_grid_ftle_cells = vec![
                    vec![
                        FtleCell {
                            screen_x: 0.0,
                            screen_y: 0.0,
                            cell_w: 0.0,
                            cell_h: 0.0,
                            color: (0, 0, 0)
                        };
                        (GRID_ROWS * GRID_COLS) as usize
                    ];
                    (FTLE_PERIOD / TIME_PER_FTLE) as usize
                ];

                every_grid_ftle_cells
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, ftle_cell_grid)| {
                        (*ftle_cell_grid, _) = if !USE_REAL_DATA {
                            precompute_ftle_grid(
                                GRID_CALC_T0 + TIME_PER_FTLE * i as f32,
                                GRID_CALC_TF + TIME_PER_FTLE * i as f32,
                                false,
                            )
                        } else {
                            precompute_real_ftle_grid(
                                GRID_CALC_T0 + TIME_PER_FTLE * i as f32,
                                GRID_CALC_TF + TIME_PER_FTLE * i as f32,
                                false,
                                &mercator_grid,
                                &uo_arr,
                                &vo_arr,
                                (mercator_grid_dx_phys, mercator_grid_dy_phys),
                                amount_of_time_samples,
                                zoom_scale,
                                display_offset_x,
                                display_offset_y,
                            )
                        };
                        println!(
                            "precomputed the {} of {} ftle!",
                            i,
                            FTLE_PERIOD / TIME_PER_FTLE
                        );
                    });

                for i in 0..(FTLE_PERIOD / TIME_PER_FTLE) as i32 {
                    let cache_image_id = canvas
                        .create_image_empty(
                            cache_width,
                            cache_height,
                            femtovg::PixelFormat::Rgba8,
                            ImageFlags::empty(), // or ImageFlags::empty()
                        )
                        .expect("Failed to create offscreen image");

                    // 1. Direct drawing to the off-screen image
                    canvas.set_render_target(RenderTarget::Image(cache_image_id));

                    // 2. Clear the target
                    canvas.clear_rect(
                        0,
                        0,
                        cache_width as u32,
                        cache_height as u32,
                        femtovg::Color::rgba(0, 0, 0, 0),
                    );

                    // 3. Draw ftle static squares

                    let ftle_cells = &every_grid_ftle_cells[i as usize];

                    for ftle_cell in ftle_cells {
                        let mut square = Path::new();
                        square.rect(
                            ftle_cell.screen_x,
                            ftle_cell.screen_y,
                            ftle_cell.cell_w,
                            ftle_cell.cell_h,
                        );
                        let rgb_values = ftle_cell.color;
                        let stroke_paint =
                            Paint::color(Color::rgb(rgb_values.0, rgb_values.1, rgb_values.2));
                        canvas.fill_path(&square, &stroke_paint);
                    }
                    cached_img_ids.push(cache_image_id);
                    println!(
                        "ftle image {} of {} calculated!",
                        i + 1,
                        FTLE_PERIOD as f32 / TIME_PER_FTLE
                    );
                }
            } else {
                let cache_image_id = canvas
                    .create_image_empty(
                        cache_width,
                        cache_height,
                        femtovg::PixelFormat::Rgba8,
                        ImageFlags::empty(), // or ImageFlags::empty()
                    )
                    .expect("Failed to create offscreen image");

                // 1. Direct drawing to the off-screen image
                canvas.set_render_target(RenderTarget::Image(cache_image_id));

                // 2. Clear the target
                canvas.clear_rect(
                    0,
                    0,
                    cache_width as u32,
                    cache_height as u32,
                    femtovg::Color::rgba(0, 0, 0, 0),
                );

                // 3. Draw ftle static squares

                let (ftle_cells, _) = if !USE_REAL_DATA {
                    precompute_ftle_grid(GRID_CALC_T0, GRID_CALC_TF, false)
                } else {
                    precompute_real_ftle_grid(
                        GRID_CALC_T0,
                        GRID_CALC_TF,
                        false,
                        &mercator_grid,
                        &uo_arr,
                        &vo_arr,
                        (mercator_grid_dx_phys, mercator_grid_dy_phys),
                        amount_of_time_samples,
                        zoom_scale,
                        display_offset_x,
                        display_offset_y,
                    )
                };
                (GRID_CALC_T0, GRID_CALC_TF, false);

                for ftle_cell in ftle_cells {
                    let mut square = Path::new();
                    square.rect(
                        ftle_cell.screen_x,
                        ftle_cell.screen_y,
                        ftle_cell.cell_w,
                        ftle_cell.cell_h,
                    );
                    let rgb_values = ftle_cell.color;
                    let stroke_paint =
                        Paint::color(Color::rgb(rgb_values.0, rgb_values.1, rgb_values.2));
                    canvas.fill_path(&square, &stroke_paint);
                }
                cached_img_ids.push(cache_image_id);
            }
        }
        (_, barrier_particles) = if !USE_REAL_DATA {
            precompute_ftle_grid(BARRIER_INSTANT, GRID_CALC_TF, true)
        } else {
            precompute_real_ftle_grid(
                BARRIER_INSTANT,
                GRID_CALC_TF,
                true,
                &mercator_grid,
                &uo_arr,
                &vo_arr,
                (mercator_grid_dx_phys, mercator_grid_dy_phys),
                amount_of_time_samples,
                zoom_scale,
                display_offset_x,
                display_offset_y,
            )
        };

        // 4. Switch back to the main display
        canvas.set_render_target(RenderTarget::Screen);

        self.state = Some(AppState {
            window,
            gl_surface,
            gl_context,
            canvas,
            color: 0,
            is_dragging: false,
            last_mouse_pos: (0.0, 0.0),
            mouse_pos: (0.0, 0.0),
            zoom: zoom_scale,
            offset_x: display_offset_x,
            offset_y: display_offset_y,
            particles: generate_initial_particles_real(
                AMOUNT_OF_PARTICLES,
                first_x,
                last_x,
                first_y,
                last_y,
            ),
            barrier_particles: barrier_particles,
            ftle_cells_imgs: cached_img_ids,
            current_time: BARRIER_INSTANT,
            time_arr: time_arr,
            depth_arr: depth_arr,
            lat_arr: lat_arr,
            lon_arr: lon_arr,
            mercator_grid: mercator_grid,
            uo_arr: uo_arr,
            vo_arr: vo_arr,
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    state.gl_surface.resize(
                        &state.gl_context,
                        NonZeroU32::new(new_size.width).unwrap(),
                        NonZeroU32::new(new_size.height).unwrap(),
                    );
                }
            }
            WindowEvent::MouseInput {
                state: btn_state,
                button: MouseButton::Left,
                ..
            } => {
                state.is_dragging = btn_state == ElementState::Pressed; //checa se o mouse está pressionado
            }

            //TODO: melhorar visualização para outros datasets, adicionar interpolação bilinear para o flow map, depois testar com partículas e finalmente o projeto inteiro com data real
            //TODO: também tentar ver paralelizar código na GPU: seria beeeem interessante
            //TODO: é algo que poderia inclusive ser contemplado no progress report da IC
            WindowEvent::CursorMoved { position, .. } => {
                let current_pos = (position.x as f32, position.y as f32);

                state.mouse_pos = current_pos;

                if state.is_dragging {
                    let dx = current_pos.0 - state.last_mouse_pos.0;
                    let dy = current_pos.1 - state.last_mouse_pos.1;

                    state.offset_x += dx;
                    state.offset_y += dy;
                }

                // Sempre atualize a última posição, mesmo sem estar arrastando,
                // para evitar um "salto" quando o usuário clicar.
                state.last_mouse_pos = current_pos;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll_y = match delta {
                    MouseScrollDelta::LineDelta(_x, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.05, // escala para ficar próximo de LineDelta
                };

                if scroll_y > 0.0 {
                    // Scroll para cima: aumenta o zoom (ex.: +10%)
                    state.zoom *= 1.1;
                    state.offset_x += DISPLAY_WIDTH * 0.1;
                } else if scroll_y < 0.0 {
                    // Scroll para baixo: diminui o zoom (ex.: -10%)
                    state.zoom *= 0.9;
                    state.offset_x -= DISPLAY_WIDTH * 0.1;
                }
            }
            WindowEvent::RedrawRequested => {
                let dt = ANIMATION_DT;
                let amount_of_time_samples = state.time_arr.len();

                let size = state.window.inner_size();
                let scale = state.window.scale_factor() as f32;

                state.canvas.set_size(size.width, size.height, scale);
                state
                    .canvas
                    .clear_rect(0, 0, size.width, size.height, Color::rgb(150, 150, 150));

                let ftle_img_paint;

                if SHOW_FTLE_HEATMAP {
                    if DYNAMIC_FTLE {
                        ftle_img_paint = Paint::image(
                            state.ftle_cells_imgs[(state.current_time % FTLE_PERIOD)
                                .div_euclid(TIME_PER_FTLE)
                                as usize],
                            0.0,
                            0.0,
                            DISPLAY_WIDTH,
                            DISPLAY_HEIGHT,
                            0.0,
                            1.0,
                        );
                    } else {
                        ftle_img_paint = Paint::image(
                            state.ftle_cells_imgs[0],
                            0.0,
                            0.0,
                            DISPLAY_WIDTH,
                            DISPLAY_HEIGHT,
                            0.0,
                            1.0,
                        );
                    }

                    let mut ftle_rect = Path::new();
                    ftle_rect.rect(0.0, 0.0, DISPLAY_WIDTH, DISPLAY_HEIGHT);
                    state.canvas.fill_path(&ftle_rect, &ftle_img_paint);
                }
                if !USE_REAL_DATA {
                    for particle in &mut state.particles {
                        let mut circle = Path::new();
                        circle.circle(
                            particle.x * state.zoom + state.offset_x,
                            particle.y * state.zoom + state.offset_y,
                            0.001,
                        );
                        // let mut stroke_paint = Paint::color(Color::rgb((particle.x / 2.0 * 255.0) as u8, (particle.y / 1.0 * 255.0) as u8, 125));
                        let mut stroke_paint = Paint::color(Color::rgb(255, 255, 255));
                        stroke_paint.set_line_width(5.0);
                        state.canvas.stroke_path(&mut circle, &stroke_paint);

                        // let (vx, vy) =
                        //     placeholder_velocity_field(particle.x, particle.y, state.current_time as f32);
                        // particle.x += vx * dt;
                        // particle.y += vy * dt; //EULER EXPLICITO

                        (particle.x, particle.y) = rk4_advect(
                            particle.x,
                            particle.y,
                            state.current_time,
                            state.current_time + dt,
                            5,
                        ); // RK4
                    }
                }
                if USE_REAL_DATA {
                    let mercator_grid_dx =
                        (state.mercator_grid[0][1].0 - state.mercator_grid[0][0].0) * state.zoom;
                    let mercator_grid_dy =
                        (state.mercator_grid[1][0].1 - state.mercator_grid[0][0].1) * state.zoom;

                    let mercator_grid_dx_phys =
                        state.mercator_grid[0][1].0 - state.mercator_grid[0][0].0;
                    let mercator_grid_dy_phys =
                        state.mercator_grid[1][0].1 - state.mercator_grid[0][0].1;

                    if SHOW_REAL_FLOW {
                        for (i, _) in state.lat_arr.iter().enumerate() {
                            for (j, _) in state.lon_arr.iter().enumerate() {
                                let mut lat_long_points = Path::new();

                                let (x, y) = state.mercator_grid[i][j];
                                let cx = x * state.zoom + state.offset_x;
                                let cy = y * state.zoom + state.offset_y;

                                lat_long_points.rect(cx, cy, mercator_grid_dx, mercator_grid_dy);

                                let vo = state.vo_arr[[
                                    (state.current_time as usize) % amount_of_time_samples,
                                    0,
                                    i,
                                    j,
                                ]] * 100.0;

                                let next_vo = state.vo_arr[[
                                    (state.current_time as usize + 1) % amount_of_time_samples,
                                    0,
                                    i,
                                    j,
                                ]] * 100.0;

                                // let uo =
                                //     state.uo_arr[[(state.current_time as usize) % amount_of_time_samples, 0, i, j]] * 100.0;

                                // let next_uo = state.uo_arr
                                //     [[(state.current_time as usize + 1) % amount_of_time_samples, 0, i, j]]
                                //     * 100.0;

                                let draw_val = linear_interpol(
                                    vo,
                                    next_vo,
                                    TIME_BETWEEN_SAMPLES,
                                    state.current_time % 1.0,
                                );

                                let stroke_paint: Paint = if draw_val > 0.0 {
                                    Paint::color(Color::rgb(0, draw_val as u8, 0))
                                } else {
                                    Paint::color(Color::rgb((draw_val * (-1.0)) as u8, 0, 0))
                                };
                                state.canvas.fill_path(&mut lat_long_points, &stroke_paint);
                            }
                        }
                    }

                    let mut part = Path::new();
                    for particle in &mut state.particles {
                        part.rect(
                            particle.x * state.zoom + state.offset_x,
                            particle.y * state.zoom + state.offset_y,
                            2.0,
                            2.0,
                        );
                        // let mut stroke_paint = Paint::color(Color::rgb((particle.x / 2.0 * 255.0) as u8, (particle.y / 1.0 * 255.0) as u8, 125));

                        (particle.x, particle.y) = rk4_advect_real(
                            (particle.x, particle.y),
                            state.current_time,
                            state.current_time + dt,
                            5,
                            &state.mercator_grid,
                            &state.uo_arr,
                            &state.vo_arr,
                            (mercator_grid_dx_phys, mercator_grid_dy_phys),
                            amount_of_time_samples,
                        ); // RK4
                    }
                    let paint = Paint::color(Color::rgb(255, 255, 255));
                    state.canvas.fill_path(&mut part, &paint);

                    // let i = ((state.mouse_pos.1
                    //     - state.mercator_grid[0][0].1 * state.zoom
                    //     - state.offset_y)
                    //     .div_euclid(mercator_grid_dy))
                    // .clamp(0.0, (state.mercator_grid.len() - 1) as f32)
                    //     as usize;
                    // let j = ((state.mouse_pos.0
                    //     - state.mercator_grid[0][0].0 * state.zoom
                    //     - state.offset_x)
                    //     .div_euclid(mercator_grid_dx))
                    // .clamp(0.0, (state.mercator_grid[0].len() - 1) as f32)
                    //     as usize;

                    // let particle_dx = state.mouse_pos.0
                    //     - (state.mercator_grid[i][j].0 * state.zoom + state.offset_x);
                    // let particle_dy = state.mouse_pos.1
                    //     - (state.mercator_grid[i][j].1 * state.zoom + state.offset_y);

                    // let particle_velocity = real_velocity_field(
                    //     i,
                    //     j,
                    //     &state.vo_arr,
                    //     &state.uo_arr,
                    //     &state.mercator_grid,
                    //     state.current_time,
                    //     amount_of_time_samples,
                    //     (particle_dx, particle_dy),
                    //     (mercator_grid_dx, mercator_grid_dy),
                    // );
                }
                if SHOW_REAL_MATERIAL_BARRIER {
                    if !USE_REAL_DATA {
                        let mut circle = Path::new();
                        for barrier_particle in &mut state.barrier_particles {
                            circle.rect(
                                barrier_particle.x * state.zoom + state.offset_x,
                                barrier_particle.y * state.zoom + state.offset_y,
                                1.0,
                                1.0,
                            );
                            // let mut stroke_paint = Paint::color(Color::rgb((particle.x / 2.0 * 255.0) as u8, (particle.y / 1.0 * 255.0) as u8, 125));

                            // let (vx, vy) =
                            //     placeholder_velocity_field(barrier_particle.x, barrier_particle.y, state.current_time as f32);
                            //     barrier_particle.x += vx * dt;
                            //     barrier_particle.y += vy * dt; // EULER EXPLICITO
                            (barrier_particle.x, barrier_particle.y) = rk4_advect(
                                barrier_particle.x,
                                barrier_particle.y,
                                state.current_time,
                                state.current_time + dt,
                                5,
                            ); // RK4
                        }
                        let mut stroke_paint = Paint::color(Color::rgb(177, 12, 12));
                        stroke_paint.set_line_width(5.0);
                        state.canvas.fill_path(&mut circle, &stroke_paint);
                    } else {
                        let mercator_grid_dx_phys =
                            state.mercator_grid[0][1].0 - state.mercator_grid[0][0].0;
                        let mercator_grid_dy_phys =
                            state.mercator_grid[1][0].1 - state.mercator_grid[0][0].1;
                        let mut circle = Path::new();
                        for barrier_particle in &mut state.barrier_particles {
                            circle.rect(
                                barrier_particle.x * state.zoom + state.offset_x,
                                barrier_particle.y * state.zoom + state.offset_y,
                                1.0,
                                1.0,
                            );
                            // let mut stroke_paint = Paint::color(Color::rgb((particle.x / 2.0 * 255.0) as u8, (particle.y / 1.0 * 255.0) as u8, 125));

                            // let (vx, vy) =
                            //     placeholder_velocity_field(barrier_particle.x, barrier_particle.y, state.current_time as f32);
                            //     barrier_particle.x += vx * dt;
                            //     barrier_particle.y += vy * dt; // EULER EXPLICITO
                            (barrier_particle.x, barrier_particle.y) = rk4_advect_real(
                                (barrier_particle.x, barrier_particle.y),
                                state.current_time,
                                state.current_time + dt,
                                5,
                                &state.mercator_grid,
                                &state.uo_arr,
                                &state.vo_arr,
                                (mercator_grid_dx_phys, mercator_grid_dy_phys),
                                amount_of_time_samples,
                            ); // RK4
                        }
                        let mut stroke_paint = Paint::color(Color::rgb(177, 12, 12));
                        stroke_paint.set_line_width(5.0);
                        state.canvas.fill_path(&mut circle, &stroke_paint);
                    }
                }

                state.color = state.color.wrapping_add(1);

                state.canvas.flush();
                state.gl_surface.swap_buffers(&state.gl_context).unwrap();

                state.current_time += dt;
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_ref() {
            state.window.request_redraw();
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new().expect("Failed to initialize event loop");
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::default();
    event_loop.run_app(&mut app).expect("Application crashed");

    Ok(())
}
