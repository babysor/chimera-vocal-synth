//! Pure forward v7 unified tract, 96 kHz in and 48 kHz out.
//! The two specializations share source and have no runtime precision dispatch.

mod propagation;
mod tree;

pub const CTRL: usize = 136;
pub const FIX: usize = 1242;
pub const BODY: usize = 49;
pub const SPEC: usize = 22;
pub const FS: usize = 96_000;

macro_rules! engine {
    ($name:ident, $real:ty) => {
        pub mod $name {
            use super::{propagation, tree, BODY, CTRL, FIX, FS, SPEC};
            type R = $real;
            const PI: R = std::f64::consts::PI as R;
            const H: R = 1.0 / FS as R;
            const RHO: R = 0.00114;
            const CLOSED: R = 0.0002;

            #[inline]
            fn smooth(a: R, b: R, x: R) -> R {
                let z = ((x - a) / (b - a)).clamp(0., 1.);
                z * z * (3. - 2. * z)
            }
            mod anatomy {
                use super::*;
                include!("anatomy.rs");
            }
            mod fold {
                use super::*;
                include!("fold.rs");
            }
            mod source {
                use super::*;
                include!("source.rs");
            }
            mod acoustic {
                use super::*;
                include!("acoustic.rs");
            }
            pub use anatomy::Fixed;
            pub use source::filter_white;
            include!("render.rs");
        }
    };
}
engine!(single, f32);
engine!(double, f64);

#[cfg(test)]
mod counter;
#[cfg(test)]
mod tests;
