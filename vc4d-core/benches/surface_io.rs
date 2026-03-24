use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use ndarray::Array2;
use vc4d_core::surface::{Surface, Vec3};
use vc4d_core::surface_io::{from_binary, mask_from_bytes, mask_to_bytes, to_binary};

fn make_surface(rows: usize, cols: usize) -> Surface {
    let mut s = Surface::new(rows, cols, "bench-id".into(), "bench".into());
    for r in 0..rows {
        for c in 0..cols {
            if (r + c) % 2 == 0 {
                s.grid[[r, c]] = Some(Vec3::new(r as f32, c as f32, 1.0));
            }
        }
    }
    s
}

fn bench_to_binary(c: &mut Criterion) {
    let mut group = c.benchmark_group("surface_io/to_binary");
    for &(rows, cols) in &[(64usize, 64usize), (256, 256), (1024, 64)] {
        let s = make_surface(rows, cols);
        group.bench_with_input(
            BenchmarkId::new("size", format!("{rows}x{cols}")),
            &s,
            |b, s| b.iter(|| to_binary(s)),
        );
    }
    group.finish();
}

fn bench_from_binary(c: &mut Criterion) {
    let mut group = c.benchmark_group("surface_io/from_binary");
    for &(rows, cols) in &[(64usize, 64usize), (256, 256), (1024, 64)] {
        let bytes = to_binary(&make_surface(rows, cols));
        group.bench_with_input(
            BenchmarkId::new("size", format!("{rows}x{cols}")),
            &bytes,
            |b, bytes| {
                b.iter_batched(
                    || bytes.clone(),
                    |data| from_binary(&data, "id".into(), "n".into()).unwrap(),
                    BatchSize::SmallInput,
                )
            },
        );
    }
    group.finish();
}

fn bench_mask_to_bytes(c: &mut Criterion) {
    let mut group = c.benchmark_group("surface_io/mask_to_bytes");
    for &(rows, cols) in &[(64usize, 64usize), (256, 256), (1024, 64)] {
        let mask = Array2::<bool>::from_elem((rows, cols), true);
        group.bench_with_input(
            BenchmarkId::new("size", format!("{rows}x{cols}")),
            &mask,
            |b, mask| b.iter(|| mask_to_bytes(mask)),
        );
    }
    group.finish();
}

fn bench_mask_from_bytes(c: &mut Criterion) {
    let mut group = c.benchmark_group("surface_io/mask_from_bytes");
    for &(rows, cols) in &[(64usize, 64usize), (256, 256), (1024, 64)] {
        let bytes = mask_to_bytes(&Array2::<bool>::from_elem((rows, cols), true));
        group.bench_with_input(
            BenchmarkId::new("size", format!("{rows}x{cols}")),
            &bytes,
            |b, bytes| b.iter(|| mask_from_bytes(bytes, rows, cols).unwrap()),
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_to_binary,
    bench_from_binary,
    bench_mask_to_bytes,
    bench_mask_from_bytes
);
criterion_main!(benches);
