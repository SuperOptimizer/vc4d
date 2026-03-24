use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::Response;

/// Build the URL for a chunk request. Pure function — testable on native.
pub fn chunk_url(base_url: &str, level: u8, z: u32, y: u32, x: u32) -> String {
    format!("{base_url}/chunks/{level}/{z}.{y}.{x}")
}

pub async fn fetch_chunk(base_url: &str, level: u8, z: u32, y: u32, x: u32) -> Result<Vec<u8>, JsValue> {
    let url = chunk_url(base_url, level, z, y, x);
    let window = web_sys::window().unwrap();
    let resp: Response = JsFuture::from(window.fetch_with_str(&url)).await?.dyn_into()?;
    let buf = JsFuture::from(resp.array_buffer()?).await?;
    let uint8 = js_sys::Uint8Array::new(&buf);
    Ok(uint8.to_vec())
}

#[cfg(test)]
mod tests {
    use super::chunk_url;
    use proptest::prelude::*;

    #[test]
    fn chunk_url_basic() {
        assert_eq!(
            chunk_url("http://localhost:3000", 0, 10, 20, 30),
            "http://localhost:3000/chunks/0/10.20.30"
        );
    }

    #[test]
    fn chunk_url_level_nonzero() {
        assert_eq!(
            chunk_url("https://vc4d.example.com", 3, 0, 0, 0),
            "https://vc4d.example.com/chunks/3/0.0.0"
        );
    }

    #[test]
    fn chunk_url_max_coords() {
        assert_eq!(
            chunk_url("http://h", 255, u32::MAX, u32::MAX, u32::MAX),
            format!("http://h/chunks/255/{}.{}.{}", u32::MAX, u32::MAX, u32::MAX)
        );
    }

    #[test]
    fn chunk_url_zero_coords() {
        assert_eq!(chunk_url("http://h", 0, 0, 0, 0), "http://h/chunks/0/0.0.0");
    }

    #[test]
    fn chunk_url_no_trailing_slash_on_base() {
        let url = chunk_url("http://h", 1, 2, 3, 4);
        assert!(!url.contains("//chunks"), "unexpected double slash: {url}");
    }

    #[test]
    fn chunk_url_with_trailing_slash_on_base() {
        // Document that callers must not include a trailing slash on base_url.
        let url = chunk_url("http://h/", 1, 2, 3, 4);
        assert_eq!(url, "http://h//chunks/1/2.3.4");
    }

    proptest! {
        /// The URL must always contain the stringified coords in "z.y.x" order.
        #[test]
        fn chunk_url_contains_coords(level in 0u8..=255, z in 0u32..=1000, y in 0u32..=1000, x in 0u32..=1000) {
            let url = chunk_url("http://h", level, z, y, x);
            let coords = format!("{}.{}.{}", z, y, x);
            let level_seg = format!("/{}/", level);
            prop_assert!(url.contains(&coords), "url={url} coords={coords}");
            prop_assert!(url.contains(&level_seg), "url={url} level_seg={level_seg}");
        }

        /// The URL must always start with the base_url prefix.
        #[test]
        fn chunk_url_starts_with_base(z in 0u32..100, y in 0u32..100, x in 0u32..100) {
            let base = "http://myserver:8080";
            let url = chunk_url(base, 0, z, y, x);
            prop_assert!(url.starts_with(base), "url={url}");
        }
    }
}
