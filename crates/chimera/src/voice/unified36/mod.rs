//! Pure-Rust 36-cell closed-loop unified 1D FDTD vocal tract (`V7 Unified`), 96 kHz internal
//! and 48 kHz output. Deterministic across native and `wasm32` (`crate::math` only), zero
//! heap allocation inside [`single::forward`].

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
            use crate::math;
            type R = $real;
            const PI: R = math::PI as R;
            const H: R = 1.0 / FS as R;
            const RHO: R = 0.00114;
            const CLOSED: R = 0.0002;

            #[inline(always)]
            fn r_sin(x: R) -> R {
                math::sin(x as f64) as R
            }
            #[inline(always)]
            fn r_cos(x: R) -> R {
                math::cos(x as f64) as R
            }
            #[inline(always)]
            fn r_exp(x: R) -> R {
                math::exp(x as f64) as R
            }
            #[inline(always)]
            fn r_expm1(x: R) -> R {
                math::expm1(x as f64) as R
            }
            #[inline(always)]
            fn r_ln(x: R) -> R {
                math::ln(x as f64) as R
            }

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
