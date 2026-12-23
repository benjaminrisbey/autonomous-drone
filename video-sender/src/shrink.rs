//! Makes pictures as small as the gate finder wants them.

pub const WIDTH: usize = 320;
pub const HEIGHT: usize = 240;

/// The mean over the area that each new pixel covers. `data` has 4 bytes a pixel, the result 3.
pub fn shrunk(data: &[u8], width: usize, height: usize) -> Vec<u8> {
    let (across, down) = (shares(width, WIDTH), shares(height, HEIGHT));
    let mut out = Vec::with_capacity(WIDTH * HEIGHT * 3);
    let mut row = vec![[0f32; 3]; WIDTH];
    for lines in &down {
        row.fill([0.0; 3]);
        for &(y, high) in lines {
            let line = &data[y * width * 4..(y + 1) * width * 4];
            for (to, pixels) in row.iter_mut().zip(&across) {
                for &(x, wide) in pixels {
                    for (sum, &part) in to.iter_mut().zip(&line[x * 4..x * 4 + 3]) {
                        *sum += high * wide * f32::from(part);
                    }
                }
            }
        }
        out.extend(row.iter().flatten().map(|v| v.round() as u8));
    }
    out
}

/// For each of `to` pixels, which of `from` it covers, and which share of it each of those makes up.
fn shares(from: usize, to: usize) -> Vec<Vec<(usize, f32)>> {
    let size = from as f64 / to as f64;
    (0..to)
        .map(|i| {
            let (begin, end) = (i as f64 * size, (i + 1) as f64 * size);
            (begin as usize..from.min(end.ceil() as usize))
                .map(|k| (k, end.min((k + 1) as f64) - begin.max(k as f64)))
                .filter(|&(_, covered)| covered > 1e-9)
                .map(|(k, covered)| (k, (covered / size) as f32))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_add_up() {
        for from in [720, 480, 576, 320] {
            for of_one in shares(from, 320) {
                let sum: f32 = of_one.iter().map(|&(_, s)| s).sum();
                assert!((sum - 1.0).abs() < 1e-5, "{from}");
            }
        }
    }

    #[test]
    fn colours_stay_where_they_are() {
        let (width, height) = (720, 480);
        let mut data = vec![0; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let pixel = &mut data[(y * width + x) * 4..][..4];
                let red = if x < width / 2 { 200 } else { 0 };
                let blue = if y < height / 4 { 100 } else { 0 };
                pixel.copy_from_slice(&[red, 7, blue, 255]);
            }
        }
        let small = shrunk(&data, width, height);
        assert_eq!(small.len(), WIDTH * HEIGHT * 3);
        let at = |x: usize, y: usize| &small[(y * WIDTH + x) * 3..][..3];
        assert_eq!(at(159, 59), [200, 7, 100]);
        assert_eq!(at(160, 59), [0, 7, 100]);
        assert_eq!(at(159, 60), [200, 7, 0]);
    }
}
