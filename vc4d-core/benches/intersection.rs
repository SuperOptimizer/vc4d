use criterion::{Criterion, criterion_group, criterion_main};
use vc4d_core::intersection::surface_slice_intersection;
use vc4d_core::surface::{Surface, Vec3};

fn make_tilted_surface(rows: usize, cols: usize) -> Surface {
    let mut s = Surface::new(rows, cols, "bench".into(), "bench".into());
    for r in 0..rows {
        for c in 0..cols {
            s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, r as f32));
        }
    }
    s
}

fn bench_intersection_small(c: &mut Criterion) {
    let surface = make_tilted_surface(32, 32);
    c.bench_function("intersection_32x32", |b| {
        b.iter(|| surface_slice_intersection(&surface, 15.5))
    });
}

fn bench_intersection_medium(c: &mut Criterion) {
    let surface = make_tilted_surface(256, 256);
    c.bench_function("intersection_256x256", |b| {
        b.iter(|| surface_slice_intersection(&surface, 127.5))
    });
}

fn bench_intersection_large(c: &mut Criterion) {
    let surface = make_tilted_surface(1024, 1024);
    c.bench_function("intersection_1024x1024", |b| {
        b.iter(|| surface_slice_intersection(&surface, 511.5))
    });
}

criterion_group!(benches, bench_intersection_small, bench_intersection_medium, bench_intersection_large);
criterion_main!(benches);
