//! navette-vision: the image operations of Navette's SLAM (place recognition, relocalisation, the page's
//! pictures), ported from OpenCV so that the Rust runtime needs no OpenCV. Each module names the OpenCV call it
//! replaces and says how close it is (bit for bit, or to a tolerance, and why).

pub mod cvcore;
pub mod distance;
pub mod draw;
pub mod essential;
pub mod fundamental;
pub mod homography;
pub mod image;
pub mod jpeg;
pub mod kmeans;
pub mod matcher;
pub mod morph;
pub mod orb;
pub(crate) mod ptsetreg;
pub mod resize;
pub mod text;
