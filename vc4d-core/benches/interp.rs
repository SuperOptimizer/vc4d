use criterion::{criterion_group, criterion_main, Bencher, Criterion, Throughput, black_box};
use vc4d_core::interp::trilinear;

fn bench_trilinear(c: &mut Criterion) {
    const S: usize = 64;
    let data: Vec<u16> = (0..S * S * S).map(|i| (i % 65536) as u16).collect();
    let shape = [S as u32; 3];

    let mut g = c.benchmark_group("trilinear");

    g.throughput(Throughput::Elements(1));
    g.bench_function("64cube_center", |b: &mut Bencher| {
        b.iter(|| trilinear(black_box(&data), black_box(shape), black_box([31.5, 31.5, 31.5])))
    });
    g.bench_function("64cube_near_edge", |b: &mut Bencher| {
        b.iter(|| trilinear(black_box(&data), black_box(shape), black_box([0.5, 0.5, 0.5])))
    });

    // Batch: simulate 1024 ray/surface samples.
    let points: Vec<[f32; 3]> = (0..1024)
        .map(|i| {
            let t = i as f32 / 1023.0 * 63.0;
            [t, t * 0.5 % 63.0, (i as f32 * 1.3) % 63.0]
        })
        .collect();
    g.throughput(Throughput::Elements(1024));
    g.bench_function("64cube_batch_1024", |b: &mut Bencher| {
        b.iter(|| {
            let pts = black_box(&points);
            pts.iter().map(|&p| trilinear(&data, shape, p)).sum::<f32>()
        })
    });

    g.finish();
}

criterion_group!(benches, bench_trilinear);
criterion_main!(benches);
