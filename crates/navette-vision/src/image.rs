//! Grey and BGR images (row-major u8), the type every other module takes.

/// A grey image: `data[y * w + x]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Gray {
    pub fn new(w: usize, h: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), w * h, "Gray: data is not w x h");
        Self { w, h, data }
    }
    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.w + x]
    }
}

/// A BGR image (OpenCV's channel order): `data[(y * w + x) * 3 + c]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bgr {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Bgr {
    pub fn new(w: usize, h: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), w * h * 3, "Bgr: data is not w x h x 3");
        Self { w, h, data }
    }
    pub fn filled(w: usize, h: usize, bgr: [u8; 3]) -> Self {
        Self {
            w,
            h,
            data: bgr.iter().copied().cycle().take(w * h * 3).collect(),
        }
    }
}
