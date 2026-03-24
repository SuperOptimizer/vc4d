use criterion::{criterion_group, criterion_main, Bencher, Criterion, Throughput, black_box};
use vc4d_c3d::dct::{dct3d_forward, dct3d_inverse, N3};

fn bench_dct(c: &mut Criterion) {
    let bytes = (N3 * 8) as u64; // f64 = 8 bytes

    let mut g = c.benchmark_group("dct3d");
    g.throughput(Throughput::Bytes(bytes));

    // Reusable scratch buffer — clone from canonical input each iteration.
    let init: Vec<f64> = (0..N3).map(|i| (i % 256) as f64).collect();

    g.bench_function("forward", |b: &mut Bencher| {
        let mut buf = Box::new([0.0f64; N3]);
        buf.copy_from_slice(black_box(&init));
        b.iter(|| {
            buf.copy_from_slice(&init);
            dct3d_forward(black_box(&mut buf));
            black_box(&buf);
        })
    });

    let mut coeff_buf = Box::new([0.0f64; N3]);
    coeff_buf.copy_from_slice(&init);
    dct3d_forward(&mut coeff_buf);
    let coeff_init: Vec<f64> = coeff_buf.to_vec();

    g.bench_function("inverse", |b: &mut Bencher| {
        let mut buf = Box::new([0.0f64; N3]);
        buf.copy_from_slice(black_box(&coeff_init));
        b.iter(|| {
            buf.copy_from_slice(&coeff_init);
            dct3d_inverse(black_box(&mut buf));
            black_box(&buf);
        })
    });

    g.bench_function("roundtrip", |b: &mut Bencher| {
        let mut buf = Box::new([0.0f64; N3]);
        buf.copy_from_slice(black_box(&init));
        b.iter(|| {
            buf.copy_from_slice(&init);
            dct3d_forward(black_box(&mut buf));
            dct3d_inverse(black_box(&mut buf));
            black_box(&buf);
        })
    });

    g.finish();
}

criterion_group!(benches, bench_dct);
criterion_main!(benches);
