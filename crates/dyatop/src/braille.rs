//! Unicode 2x4 Braille sub-pixel graph and 8-step fractional block bar rendering.
//! Pure std Rust, zero external crates.

/// Unicode Braille dot bitmasks for (col 0..2, row 0..4), top-to-bottom.
const BRAILLE_BITS: [[u8; 4]; 2] = [
    [0x01, 0x02, 0x04, 0x40], // left column (dots 1, 2, 3, 7)
    [0x08, 0x10, 0x20, 0x80], // right column (dots 4, 5, 6, 8)
];

const FRAC_BLOCKS: [char; 9] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'];

/// Render a 2x4 sub-pixel filled area Braille graph of size `width` cols x `height` rows.
/// Values in `samples` are mapped linearly from `[min_v, max_v]` (right-aligned so newest is on the right).
pub fn render_braille_graph(
    samples: &[f64],
    width: usize,
    height: usize,
    min_v: f64,
    max_v: f64,
) -> Vec<String> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let px_w = width * 2;
    let px_h = height * 4;
    let span = (max_v - min_v).max(1e-6);

    let mut grid = vec![0u8; width * height];

    // Right-align samples into px_w sub-columns.
    let take = samples.len().min(px_w);
    let start_sample = samples.len() - take;
    let x_offset = px_w - take;

    for i in 0..take {
        let v = samples[start_sample + i];
        let norm = ((v - min_v) / span).clamp(0.0, 1.0);
        let fill_px = if v > min_v {
            ((norm * (px_h as f64)).round() as usize).clamp(1, px_h)
        } else {
            0
        };
        if fill_px == 0 {
            continue;
        }
        let px_x = x_offset + i;
        let cell_x = px_x / 2;
        let sub_x = px_x % 2;

        // Fill from bottom (px_h - 1) upward for `fill_px` sub-rows.
        for dy in 0..fill_px {
            let px_y = px_h - 1 - dy;
            let cell_y = px_y / 4;
            let sub_y = px_y % 4;
            grid[cell_y * width + cell_x] |= BRAILLE_BITS[sub_x][sub_y];
        }
    }

    let mut rows = Vec::with_capacity(height);
    for r in 0..height {
        let mut s = String::with_capacity(width * 3);
        for c in 0..width {
            let bits = grid[r * width + c];
            let ch = char::from_u32(0x2800 + bits as u32).unwrap_or(' ');
            s.push(ch);
        }
        rows.push(s);
    }
    rows
}

/// Render a crisp 8-step fractional horizontal bar of exact character width `width`,
/// returning `(filled_part, empty_track_part)` so the caller can color them separately.
pub fn render_bar_parts(frac: f64, width: usize) -> (String, String) {
    if width == 0 {
        return (String::new(), String::new());
    }
    let f = frac.clamp(0.0, 1.0);
    let eighths = (f * (width as f64) * 8.0).round() as usize;
    let full = (eighths / 8).min(width);
    let rem = eighths % 8;

    let mut filled = String::with_capacity(width * 3);
    let mut track = String::with_capacity(width * 3);
    for _ in 0..full {
        filled.push('█');
    }
    if full < width {
        if rem > 0 {
            filled.push(FRAC_BLOCKS[rem]);
            for _ in (full + 1)..width {
                track.push('░');
            }
        } else {
            for _ in full..width {
                track.push('░');
            }
        }
    }
    (filled, track)
}

/// Render a crisp 8-step fractional horizontal bar of exact character width `width`.
#[cfg(test)]
pub fn render_bar(frac: f64, width: usize) -> String {
    let (a, b) = render_bar_parts(frac, width);
    format!("{a}{b}")
}

/// Render a 1-row inline Braille sparkline of width `width` cols (`width * 2` samples).
pub fn render_sparkline(samples: &[f64], width: usize, min_v: f64, max_v: f64) -> String {
    render_braille_graph(samples, width, 1, min_v, max_v)
        .into_iter()
        .next()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_braille_dimensions_and_full_fill() {
        let vals = vec![100.0; 20];
        let rows = render_braille_graph(&vals, 10, 3, 0.0, 100.0);
        assert_eq!(rows.len(), 3);
        for row in &rows {
            assert_eq!(row.chars().count(), 10);
            assert!(row.chars().all(|c| c == '⣿'));
        }
    }

    #[test]
    fn test_braille_zero_is_blank() {
        let vals = vec![0.0; 10];
        let rows = render_braille_graph(&vals, 5, 2, 0.0, 100.0);
        assert_eq!(rows.len(), 2);
        for row in &rows {
            assert!(row.chars().all(|c| c == '⠀'));
        }
    }

    #[test]
    fn test_fractional_bar_exact_width() {
        for p in [0.0, 0.125, 0.33, 0.5, 0.875, 1.0] {
            let b = render_bar(p, 16);
            assert_eq!(b.chars().count(), 16);
        }
        assert_eq!(render_bar(1.0, 4), "████");
        assert_eq!(render_bar(0.0, 4), "░░░░");
    }
}
