use criterion::{criterion_group, criterion_main, Bencher, Criterion, Throughput, black_box};
use vc4d_c3d::{codec, dct::N3};

fn bench_compress_u8(c: &mut Criterion) {
    let data = vec![128u8; N3];
    let bytes = N3 as u64;

    let mut g = c.benchmark_group("compress_u8");
    g.throughput(Throughput::Bytes(bytes));
    g.bench_function("q50", |b: &mut Bencher| {
        b.iter(|| codec::compress(black_box(&data), 50))
    });
    g.bench_function("q101_lossless", |b: &mut Bencher| {
        b.iter(|| codec::compress(black_box(&data), 101))
    });
    g.finish();
}

fn bench_decompress_u8(c: &mut Criterion) {
    let data = vec![128u8; N3];
    let compressed = codec::compress(&data, 50).unwrap();
    let bytes = N3 as u64;

    let mut g = c.benchmark_group("decompress_u8");
    g.throughput(Throughput::Bytes(bytes));
    g.bench_function("q50", |b: &mut Bencher| {
        b.iter(|| codec::decompress::<u8>(black_box(&compressed)))
    });
    g.finish();
}

fn bench_compress_u16(c: &mut Criterion) {
    let data = vec![32768u16; N3];
    let bytes = (N3 * 2) as u64;

    let mut g = c.benchmark_group("compress_u16");
    g.throughput(Throughput::Bytes(bytes));
    g.bench_function("q50", |b: &mut Bencher| {
        b.iter(|| codec::compress(black_box(&data), 50))
    });
    g.finish();
}

fn bench_workspace_reuse(c: &mut Criterion) {
    let data = vec![128u8; N3];
    let bytes = N3 as u64;
    let mut ws = codec::Workspace::new();

    let mut g = c.benchmark_group("workspace_compress_u8");
    g.throughput(Throughput::Bytes(bytes));
    g.bench_function("q50_reused_ws", |b: &mut Bencher| {
        b.iter(|| ws.compress_with::<u8>(black_box(&data), 50))
    });
    g.finish();
}

criterion_group!(
    benches,
    bench_compress_u8,
    bench_decompress_u8,
    bench_compress_u16,
    bench_workspace_reuse
);
criterion_main!(benches);
