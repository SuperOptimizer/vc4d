use std::io::{self, Read, Write};

use crate::error::C4DError;
use crate::frame::{C4DFrame, FRAME_HEADER_SIZE};
use crate::header::{C4DHeader, HEADER_SIZE};

/// Writes a C4DHeader followed by a sequence of C4DFrames to a byte sink.
///
/// The header is written immediately on construction. Call `write_frame` for
/// each chunk, then `finish` to recover the inner writer.
#[derive(Debug)]
pub struct C4DWriter<W: Write> {
    inner: W,
}

impl<W: Write> C4DWriter<W> {
    /// Create a writer, serializing `header` to `inner` immediately.
    pub fn new(mut inner: W, header: &C4DHeader) -> io::Result<Self> {
        inner.write_all(&header.encode())?;
        Ok(Self { inner })
    }

    /// Serialize and write one frame.
    pub fn write_frame(&mut self, frame: &C4DFrame) -> io::Result<()> {
        self.inner.write_all(&frame.encode())
    }

    /// Flush and return the inner writer.
    pub fn finish(mut self) -> W {
        let _ = self.inner.flush();
        self.inner
    }
}

/// Reads a C4DHeader then yields C4DFrames sequentially from a byte source.
///
/// The header is consumed and validated on construction. Use `read_frame` or
/// the `Iterator` impl to pull frames.
#[derive(Debug)]
pub struct C4DReader<R: Read> {
    inner: R,
    pub header: C4DHeader,
}

impl<R: Read> C4DReader<R> {
    /// Construct a reader, consuming and validating the stream header.
    pub fn new(mut inner: R) -> Result<Self, C4DError> {
        let mut buf = [0u8; HEADER_SIZE];
        read_exact_or_truncated(&mut inner, &mut buf, HEADER_SIZE)?;
        let header = C4DHeader::decode(&buf)?;
        Ok(Self { inner, header })
    }

    /// Read the next frame. Returns `Ok(None)` on clean EOF, `Err` on corrupt data.
    pub fn read_frame(&mut self) -> Result<Option<C4DFrame>, C4DError> {
        // Read the fixed-size frame header.
        let mut hdr_buf = [0u8; FRAME_HEADER_SIZE];
        match read_some(&mut self.inner, &mut hdr_buf)? {
            0 => return Ok(None), // clean EOF before any frame bytes
            n if n < FRAME_HEADER_SIZE => {
                return Err(C4DError::TruncatedFrame { need: FRAME_HEADER_SIZE, got: n });
            }
            _ => {}
        }

        // Parse data_len from the last 4 bytes of the frame header.
        let data_len =
            u32::from_le_bytes(hdr_buf[16..20].try_into().unwrap()) as usize;

        // Read data payload.
        let mut full = Vec::with_capacity(FRAME_HEADER_SIZE + data_len);
        full.extend_from_slice(&hdr_buf);
        if data_len > 0 {
            full.resize(FRAME_HEADER_SIZE + data_len, 0);
            let got = read_some(&mut self.inner, &mut full[FRAME_HEADER_SIZE..])?;
            if got < data_len {
                return Err(C4DError::TruncatedFrame {
                    need: FRAME_HEADER_SIZE + data_len,
                    got: FRAME_HEADER_SIZE + got,
                });
            }
        }

        C4DFrame::decode(&full).map(Some)
    }
}

impl<R: Read> Iterator for C4DReader<R> {
    type Item = Result<C4DFrame, C4DError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.read_frame().transpose()
    }
}

// ── helpers ─────────────────────────────────────────────────────────────────

/// Read exactly `n` bytes into `buf`, mapping short reads to TruncatedHeader.
/// Used only for the stream header.
fn read_exact_or_truncated<R: Read>(
    r: &mut R,
    buf: &mut [u8],
    need: usize,
) -> Result<(), C4DError> {
    let got = read_some(r, buf)?;
    if got < need {
        Err(C4DError::TruncatedHeader { need, got })
    } else {
        Ok(())
    }
}

/// Read up to `buf.len()` bytes, returning the number of bytes actually read.
/// Returns 0 on EOF. Retries on partial reads until the buffer is full or EOF.
fn read_some<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<usize, C4DError> {
    let mut total = 0;
    while total < buf.len() {
        match r.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(io_to_c4d(e, buf.len())),
        }
    }
    Ok(total)
}

fn io_to_c4d(_e: io::Error, need: usize) -> C4DError {
    // Map I/O errors to the closest C4DError; treat as truncation.
    C4DError::TruncatedFrame { need, got: 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::{CURRENT_VERSION, Dtype};
    use std::io::Cursor;

    fn test_header() -> C4DHeader {
        C4DHeader {
            version: CURRENT_VERSION,
            dtype: Dtype::U16,
            levels: 2,
            dims: [128, 128, 64],
            chunk_shape: [32, 32, 32],
        }
    }

    fn test_frame(level: u8, idx: [u32; 3], payload: &[u8]) -> C4DFrame {
        C4DFrame { level, chunk_idx: idx, data: payload.to_vec() }
    }

    // ── unit tests ──────────────────────────────────────────────────────────

    #[test]
    fn write_then_read_single_frame() {
        let mut buf = Vec::new();
        let mut writer = C4DWriter::new(&mut buf, &test_header()).unwrap();
        let frame = test_frame(0, [0, 0, 0], b"hello world");
        writer.write_frame(&frame).unwrap();
        drop(writer);

        let mut reader = C4DReader::new(Cursor::new(&buf)).unwrap();
        let got = reader.read_frame().unwrap().unwrap();
        assert_eq!(got, frame);
        assert!(reader.read_frame().unwrap().is_none()); // EOF
    }

    #[test]
    fn write_then_read_three_frames_via_iterator() {
        let frames = vec![
            test_frame(0, [0, 0, 0], b"chunk-a"),
            test_frame(1, [1, 0, 0], b"chunk-b-longer"),
            test_frame(0, [2, 1, 3], &[0u8; 64]),
        ];

        let mut buf = Vec::new();
        let mut writer = C4DWriter::new(&mut buf, &test_header()).unwrap();
        for f in &frames {
            writer.write_frame(f).unwrap();
        }
        drop(writer);

        let reader = C4DReader::new(Cursor::new(&buf)).unwrap();
        let collected: Vec<_> = reader.map(|r| r.unwrap()).collect();
        assert_eq!(collected, frames);
    }

    #[test]
    fn header_preserved_on_reader() {
        let h = test_header();
        let mut buf = Vec::new();
        C4DWriter::new(&mut buf, &h).unwrap();
        let reader = C4DReader::new(Cursor::new(&buf)).unwrap();
        assert_eq!(reader.header, h);
    }

    #[test]
    fn eof_after_last_frame_returns_none() {
        let mut buf = Vec::new();
        let mut writer = C4DWriter::new(&mut buf, &test_header()).unwrap();
        writer.write_frame(&test_frame(0, [0, 0, 0], b"data")).unwrap();
        drop(writer);

        let mut reader = C4DReader::new(Cursor::new(&buf)).unwrap();
        reader.read_frame().unwrap().unwrap(); // consume frame
        assert!(reader.read_frame().unwrap().is_none()); // clean EOF
        assert!(reader.read_frame().unwrap().is_none()); // still EOF
    }

    #[test]
    fn empty_data_frames_roundtrip() {
        let frame = test_frame(3, [0, 0, 0], b"");
        let mut buf = Vec::new();
        let mut writer = C4DWriter::new(&mut buf, &test_header()).unwrap();
        writer.write_frame(&frame).unwrap();
        drop(writer);

        let mut reader = C4DReader::new(Cursor::new(&buf)).unwrap();
        assert_eq!(reader.read_frame().unwrap().unwrap(), frame);
    }

    #[test]
    fn finish_returns_inner_writer_with_bytes() {
        let buf = Vec::new();
        let cursor = Cursor::new(buf);
        let writer = C4DWriter::new(cursor, &test_header()).unwrap();
        let recovered = writer.finish();
        // The inner Cursor should contain the header bytes.
        assert_eq!(recovered.into_inner().len(), HEADER_SIZE);
    }

    #[test]
    fn partial_frame_data_returns_truncated_error() {
        let frame = test_frame(0, [0, 0, 0], &[0u8; 100]);
        let mut buf = Vec::new();
        let mut writer = C4DWriter::new(&mut buf, &test_header()).unwrap();
        writer.write_frame(&frame).unwrap();
        drop(writer);

        // Truncate: keep header + frame header but only half the data.
        let keep = HEADER_SIZE + FRAME_HEADER_SIZE + 50;
        let truncated = &buf[..keep];

        let mut reader = C4DReader::new(Cursor::new(truncated)).unwrap();
        let err = reader.read_frame().unwrap_err();
        assert!(matches!(err, C4DError::TruncatedFrame { .. }));
    }

    #[test]
    fn bad_stream_header_propagates_error() {
        let mut buf = vec![0u8; HEADER_SIZE];
        buf[0..4].copy_from_slice(b"NOPE");
        let err = C4DReader::new(Cursor::new(&buf)).unwrap_err();
        assert!(matches!(err, C4DError::BadMagic(_)));
    }

    #[test]
    fn truncated_stream_header_returns_error() {
        let buf = vec![0u8; 10]; // less than HEADER_SIZE
        let err = C4DReader::new(Cursor::new(&buf)).unwrap_err();
        assert!(matches!(err, C4DError::TruncatedHeader { need: 32, .. }));
    }

    #[test]
    fn many_frames_roundtrip() {
        let mut buf = Vec::new();
        let mut writer = C4DWriter::new(&mut buf, &test_header()).unwrap();
        let frames: Vec<_> = (0u32..50)
            .map(|i| test_frame(0, [i, 0, 0], &i.to_le_bytes()))
            .collect();
        for f in &frames {
            writer.write_frame(f).unwrap();
        }
        drop(writer);

        let reader = C4DReader::new(Cursor::new(&buf)).unwrap();
        let got: Vec<_> = reader.map(|r| r.unwrap()).collect();
        assert_eq!(got, frames);
    }
}
