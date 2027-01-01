#[cfg(feature = "wgpu")]
use super::kernels::*;
use super::policy::*;
use super::*;
#[cfg(feature = "wgpu")]
use cubecl::CubeKernel;

mod gpu_parity;
mod wgsl_compile;
#[cfg(feature = "wgpu")]
use wgsl_compile::compile_kernel_wgsl;
#[cfg(feature = "wgpu")]
use wgsl_compile::offline_properties;

#[test]
fn q4k_prefill_dp4a_env_mode_resolution() {
    // Unset/empty defaults Dp4a on non-Gemma4 models and Off on Gemma4.
    for raw in [None, Some(""), Some("  ")] {
        assert_eq!(
            resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Other, raw),
            Q4kPrefillDp4aMode::Dp4a,
            "model=Other raw={raw:?}"
        );
        assert_eq!(
            resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Gemma4, raw),
            Q4kPrefillDp4aMode::Off,
            "model=Gemma4 raw={raw:?}"
        );
    }
    // Explicit off disables every model.
    for raw in [Some("0"), Some("false"), Some("off"), Some(" NO ")] {
        for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(true, model, raw),
                Q4kPrefillDp4aMode::Off,
                "model={model:?} raw={raw:?}"
            );
        }
    }
    // Explicit =1 forces Dp4a on every model (opt-in).
    for raw in [Some("1"), Some("true"), Some(" ON "), Some("yes")] {
        for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(true, model, raw),
                Q4kPrefillDp4aMode::Dp4a,
                "model={model:?} raw={raw:?}"
            );
        }
    }
    // =2 is the exact-parity f32 fallback on every model.
    for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
        assert_eq!(
            resolve_q4k_prefill_dp4a_mode(true, model, Some("2")),
            Q4kPrefillDp4aMode::F32Exact
        );
    }
    // Invalid raw resolves Off.
    for raw in [Some("3"), Some("bogus")] {
        for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(true, model, raw),
                Q4kPrefillDp4aMode::Off,
                "model={model:?} raw={raw:?}"
            );
        }
    }
    // Non-eligible device never enables any requested/default mode.
    for raw in [None, Some("0"), Some("1"), Some("2")] {
        for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(false, model, raw),
                Q4kPrefillDp4aMode::Off,
                "model={model:?} raw={raw:?}"
            );
        }
    }
}

#[test]
fn q4k_prefill_model_guard_and_site_inheritance() {
    assert_eq!(current_q4k_prefill_model(), Q4kPrefillModel::Other);
    let site = Q4kPrefillSite::unspecified();
    assert_eq!(site.effective_model(), Q4kPrefillModel::Other);
    {
        let _guard = Q4kPrefillModelGuard::enter(Q4kPrefillModel::Gemma4);
        assert_eq!(current_q4k_prefill_model(), Q4kPrefillModel::Gemma4);
        assert_eq!(site.effective_model(), Q4kPrefillModel::Gemma4);
        assert_eq!(
            Q4kPrefillSite::layer(3, 61, Q4kPrefillProj::FfnUp).effective_model(),
            Q4kPrefillModel::Gemma4
        );
        // Explicit model on the site overrides the thread-local guard.
        assert_eq!(
            site.with_model(Q4kPrefillModel::Other).effective_model(),
            Q4kPrefillModel::Other
        );
        {
            let _inner = Q4kPrefillModelGuard::enter(Q4kPrefillModel::Other);
            assert_eq!(site.effective_model(), Q4kPrefillModel::Other);
        }
        assert_eq!(site.effective_model(), Q4kPrefillModel::Gemma4);
    }
    assert_eq!(current_q4k_prefill_model(), Q4kPrefillModel::Other);
    assert_eq!(site.effective_model(), Q4kPrefillModel::Other);
}

fn mask_site(layer: usize, total: usize, proj: Q4kPrefillProj) -> Q4kPrefillSite {
    Q4kPrefillSite::layer(layer, total, proj)
}

#[test]
fn q4k_prefill_mask_defaults_allow_all_scopes() {
    let mask = parse_q4k_prefill_mask(None, None, None, None);
    assert!(mask.is_valid());
    for proj in [
        Q4kPrefillProj::AttnQ,
        Q4kPrefillProj::AttnK,
        Q4kPrefillProj::AttnV,
        Q4kPrefillProj::AttnO,
        Q4kPrefillProj::FfnGate,
        Q4kPrefillProj::FfnUp,
        Q4kPrefillProj::FfnDown,
        Q4kPrefillProj::LmHead,
        Q4kPrefillProj::Unspecified,
    ] {
        assert!(mask.allows(mask_site(0, 36, proj)), "proj={proj:?}");
    }
    assert!(mask.allows(Q4kPrefillSite::unspecified()));
    assert!(mask.allows(Q4kPrefillSite::lm_head(36)));
    // Empty env values behave as unset.
    let empty = parse_q4k_prefill_mask(Some(""), Some(" "), Some(""), Some(""));
    assert!(empty.is_valid());
    assert!(empty.allows(mask_site(17, 36, Q4kPrefillProj::AttnO)));
    assert!(empty.allows(Q4kPrefillSite::unspecified()));
}

#[test]
fn q4k_prefill_mask_layer_selectors() {
    let layer_ok = |mask: &Q4kPrefillMask, layer: usize| {
        mask.allows(mask_site(layer, 36, Q4kPrefillProj::AttnQ))
    };

    // Inclusion `first:2`: only the first two layers use D1.
    let mask = parse_q4k_prefill_mask(Some("first:2"), None, None, None);
    assert!(mask.is_valid());
    assert!(layer_ok(&mask, 0));
    assert!(layer_ok(&mask, 1));
    assert!(!layer_ok(&mask, 2));
    assert!(!layer_ok(&mask, 35));

    // Inclusion `last:2`: only the final two layers use D1.
    let mask = parse_q4k_prefill_mask(Some("last:2"), None, None, None);
    assert!(!layer_ok(&mask, 33));
    assert!(layer_ok(&mask, 34));
    assert!(layer_ok(&mask, 35));
    assert!(!layer_ok(&mask, 0));

    // Inclusion `middle:2`: all layers except the first and last two.
    let mask = parse_q4k_prefill_mask(Some("middle:2"), None, None, None);
    assert!(!layer_ok(&mask, 0));
    assert!(!layer_ok(&mask, 1));
    assert!(layer_ok(&mask, 2));
    assert!(layer_ok(&mask, 33));
    assert!(!layer_ok(&mask, 34));
    assert!(!layer_ok(&mask, 35));

    // `EXACT_LAYERS=middle:2` (default all minus first/last 2) is the complement.
    let mask = parse_q4k_prefill_mask(None, Some("middle:2"), None, None);
    assert!(layer_ok(&mask, 0));
    assert!(layer_ok(&mask, 1));
    assert!(!layer_ok(&mask, 2));
    assert!(!layer_ok(&mask, 33));
    assert!(layer_ok(&mask, 34));
    assert!(layer_ok(&mask, 35));

    // List/range/stride: `3,5-7,stride:10:2` -> {2,3,5,6,7,12,22,32}.
    let mask = parse_q4k_prefill_mask(Some("3,5-7,stride:10:2"), None, None, None);
    let allowed: Vec<usize> = (0..36).filter(|l| layer_ok(&mask, *l)).collect();
    assert_eq!(allowed, vec![2, 3, 5, 6, 7, 12, 22, 32]);

    // `EXACT_LAYERS` subtracts from an inclusion selector.
    let mask = parse_q4k_prefill_mask(Some("0-9"), Some("first:2,7-8"), None, None);
    let allowed: Vec<usize> = (0..36).filter(|l| layer_ok(&mask, *l)).collect();
    assert_eq!(allowed, vec![2, 3, 4, 5, 6, 9]);

    // Explicit `none` allows no layers.
    let mask = parse_q4k_prefill_mask(Some("none"), None, None, None);
    assert!((0..36).all(|l| !layer_ok(&mask, l)));

    // `mask:HEX` bitmask (bits 0 and 3).
    let mask = parse_q4k_prefill_mask(Some("mask:0x9"), None, None, None);
    let allowed: Vec<usize> = (0..36).filter(|l| layer_ok(&mask, *l)).collect();
    assert_eq!(allowed, vec![0, 3]);

    // `all` inclusion (default) minus `middle:2` restriction keeps the ends.
    let mask = parse_q4k_prefill_mask(Some("all"), Some("middle:2"), None, None);
    assert!((0..36).all(|l| layer_ok(&mask, l) == !(2..=33).contains(&l)));

    // Restrictive layer masks deny unscoped / layerless call sites.
    let mask = parse_q4k_prefill_mask(Some("middle:2"), None, None, None);
    assert!(!mask.allows(Q4kPrefillSite::unspecified()));
    assert!(!mask.allows(Q4kPrefillSite::lm_head(36)));
    // Default-include + exclusion also requires a layer to evaluate.
    let mask = parse_q4k_prefill_mask(None, Some("first:2"), None, None);
    assert!(!mask.allows(Q4kPrefillSite::unspecified()));

    // `last`/`middle` require a total layer count; without it they fail closed.
    let mask = parse_q4k_prefill_mask(Some("last:2"), None, None, None);
    let no_total = Q4kPrefillSite {
        layer: Some(35),
        total_layers: None,
        proj: Q4kPrefillProj::AttnQ,
        model: None,
    };
    assert!(!mask.allows(no_total));
}

#[test]
fn q4k_prefill_mask_projection_selectors() {
    let proj_ok = |mask: &Q4kPrefillMask, proj: Q4kPrefillProj| mask.allows(mask_site(4, 36, proj));

    let attn = parse_q4k_prefill_mask(None, None, Some("attn"), None);
    assert!(attn.is_valid());
    for proj in [
        Q4kPrefillProj::AttnQ,
        Q4kPrefillProj::AttnK,
        Q4kPrefillProj::AttnV,
        Q4kPrefillProj::AttnO,
    ] {
        assert!(proj_ok(&attn, proj), "proj={proj:?}");
    }
    for proj in [
        Q4kPrefillProj::FfnGate,
        Q4kPrefillProj::FfnUp,
        Q4kPrefillProj::FfnDown,
        Q4kPrefillProj::LmHead,
        Q4kPrefillProj::Unspecified,
    ] {
        assert!(!proj_ok(&attn, proj), "proj={proj:?}");
    }

    // `EXACT_PROJ=attn` keeps D1 on FFN + lm_head only.
    let ffn = parse_q4k_prefill_mask(None, None, None, Some("attn"));
    assert!(ffn.is_valid());
    assert!(!proj_ok(&ffn, Q4kPrefillProj::AttnQ));
    assert!(!proj_ok(&ffn, Q4kPrefillProj::AttnO));
    assert!(proj_ok(&ffn, Q4kPrefillProj::FfnGate));
    assert!(proj_ok(&ffn, Q4kPrefillProj::FfnUp));
    assert!(proj_ok(&ffn, Q4kPrefillProj::FfnDown));
    assert!(ffn.allows(Q4kPrefillSite::lm_head(36)));
    assert!(!ffn.allows(Q4kPrefillSite::unspecified()));

    let qkv_gate = parse_q4k_prefill_mask(None, None, None, Some("qkv,ffn.gate"));
    for proj in [
        Q4kPrefillProj::AttnQ,
        Q4kPrefillProj::AttnK,
        Q4kPrefillProj::AttnV,
        Q4kPrefillProj::FfnGate,
    ] {
        assert!(!proj_ok(&qkv_gate, proj), "proj={proj:?}");
    }
    for proj in [
        Q4kPrefillProj::AttnO,
        Q4kPrefillProj::FfnUp,
        Q4kPrefillProj::FfnDown,
        Q4kPrefillProj::LmHead,
    ] {
        assert!(proj_ok(&qkv_gate, proj), "proj={proj:?}");
    }

    // Inclusion list with aliases: only `down`, `q`, and `lm_head`.
    let only = parse_q4k_prefill_mask(None, None, Some("ffn.down, attn.q ,lm_head"), None);
    assert!(only.is_valid());
    assert!(proj_ok(&only, Q4kPrefillProj::FfnDown));
    assert!(proj_ok(&only, Q4kPrefillProj::AttnQ));
    assert!(proj_ok(&only, Q4kPrefillProj::LmHead));
    assert!(!proj_ok(&only, Q4kPrefillProj::FfnUp));
    assert!(!proj_ok(&only, Q4kPrefillProj::AttnK));

    // Projection restriction does not require layer metadata on scoped sites.
    assert!(only.allows(mask_site(35, 36, Q4kPrefillProj::FfnDown)));
    // But unscoped projection sites fail closed.
    assert!(!only.allows(Q4kPrefillSite::unspecified()));

    // `all` minus `ffn` leaves attention + lm_head.
    let no_ffn = parse_q4k_prefill_mask(None, None, Some("all"), Some("ffn"));
    assert!(proj_ok(&no_ffn, Q4kPrefillProj::AttnQ));
    assert!(proj_ok(&no_ffn, Q4kPrefillProj::LmHead));
    assert!(!proj_ok(&no_ffn, Q4kPrefillProj::FfnGate));
    assert!(!proj_ok(&no_ffn, Q4kPrefillProj::FfnUp));
    assert!(!proj_ok(&no_ffn, Q4kPrefillProj::FfnDown));

    // Layer + projection restrictions combine (conjunction).
    let combo = parse_q4k_prefill_mask(Some("middle:2"), None, None, Some("attn"));
    assert!(combo.allows(mask_site(10, 36, Q4kPrefillProj::FfnUp)));
    assert!(!combo.allows(mask_site(10, 36, Q4kPrefillProj::AttnQ)));
    assert!(!combo.allows(mask_site(0, 36, Q4kPrefillProj::FfnUp)));
    assert!(!combo.allows(mask_site(35, 36, Q4kPrefillProj::FfnUp)));
}

#[test]
fn q4k_prefill_mask_invalid_disables_dispatch() {
    let invalid_layer_tokens = [
        "first:abc",
        "first:",
        "last:-1",
        "middle:",
        "stride:0",
        "stride:4:4",
        "stride:4:1:0",
        "mask:",
        "mask:zz",
        "3-1",
        "7-",
        "-3",
        "all,bogus",
    ];
    for raw in invalid_layer_tokens {
        let mask = parse_q4k_prefill_mask(Some(raw), None, None, None);
        assert!(!mask.is_valid(), "raw={raw}");
        assert!(
            !mask.allows(mask_site(5, 36, Q4kPrefillProj::AttnQ)),
            "raw={raw}"
        );
        // Any mask restriction is bypassed by an invalid selector: D1 stays off.
        assert!(!mask.allows(Q4kPrefillSite::unspecified()), "raw={raw}");
    }
    for raw in ["bogus", "attn,bogus", "ffn.foo"] {
        let mask = parse_q4k_prefill_mask(None, None, None, Some(raw));
        assert!(!mask.is_valid(), "raw={raw}");
        assert!(
            !mask.allows(mask_site(5, 36, Q4kPrefillProj::FfnUp)),
            "raw={raw}"
        );
    }
    // Invalid exclusion selector also fails closed.
    let mask = parse_q4k_prefill_mask(None, Some("last:x"), None, None);
    assert!(!mask.is_valid());
    assert!(!mask.allows(mask_site(5, 36, Q4kPrefillProj::AttnQ)));
}

#[test]
fn q4k_prefill_dp4a_site_dispatch_selection() {
    let ffn_only = parse_q4k_prefill_mask(None, None, None, Some("attn"));
    let ffn_site = mask_site(4, 36, Q4kPrefillProj::FfnUp);
    let attn_site = mask_site(4, 36, Q4kPrefillProj::AttnQ);

    assert!(q4k_prefill_dp4a_site_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::Dp4a,
        true,
        true,
        &ffn_only,
        ffn_site,
    ));
    assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::Dp4a,
        true,
        true,
        &ffn_only,
        attn_site,
    ));

    let default = parse_q4k_prefill_mask(None, None, None, None);
    // Device predicate, mode, Q4_K SoA kind, and shape gate all still apply.
    assert!(q4k_prefill_dp4a_site_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::Dp4a,
        true,
        true,
        &default,
        attn_site,
    ));
    for (dev, mode, q4k, shape) in [
        (false, Q4kPrefillDp4aMode::Dp4a, true, true),
        (true, Q4kPrefillDp4aMode::Off, true, true),
        (true, Q4kPrefillDp4aMode::F32Exact, true, true),
        (true, Q4kPrefillDp4aMode::Dp4a, false, true),
        (true, Q4kPrefillDp4aMode::Dp4a, true, false),
    ] {
        assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
            dev, mode, q4k, shape, &default, attn_site
        ));
    }
    // Restrictive mask denies unscoped calls even when the dispatch gates pass.
    assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::Dp4a,
        true,
        true,
        &ffn_only,
        Q4kPrefillSite::unspecified(),
    ));
    // Invalid mask denies everything.
    let invalid = parse_q4k_prefill_mask(Some("bogus"), None, None, None);
    assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::Dp4a,
        true,
        true,
        &invalid,
        ffn_site,
    ));
}

#[test]
fn q4k_prefill_dp4a_model_default_dispatch() {
    let mask = parse_q4k_prefill_mask(None, None, None, None);
    let site = mask_site(4, 36, Q4kPrefillProj::FfnUp);
    // Unset env: Other defaults Dp4a, Gemma4 stays Off.
    let other_default = resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Other, None);
    assert_eq!(other_default, Q4kPrefillDp4aMode::Dp4a);
    assert!(q4k_prefill_dp4a_site_dispatch_enabled(
        true,
        other_default,
        true,
        true,
        &mask,
        site
    ));
    let g4_default = resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Gemma4, None);
    assert_eq!(g4_default, Q4kPrefillDp4aMode::Off);
    assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
        true, g4_default, true, true, &mask, site
    ));
    // =1 forces DP4A dispatch on either model; =2 never dispatches D1; =0 stays off.
    for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
        let forced = resolve_q4k_prefill_dp4a_mode(true, model, Some("1"));
        assert!(q4k_prefill_dp4a_site_dispatch_enabled(
            true, forced, true, true, &mask, site
        ));
        let exact = resolve_q4k_prefill_dp4a_mode(true, model, Some("2"));
        assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
            true, exact, true, true, &mask, site
        ));
        let off = resolve_q4k_prefill_dp4a_mode(true, model, Some("0"));
        assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
            true, off, true, true, &mask, site
        ));
    }
}

#[test]
fn q4k_prefill_dp4a_requires_q4k_soa_and_shape() {
    // Device + mode + Q4_K SoA kind + shape all required.
    assert!(q4k_prefill_dp4a_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::Dp4a,
        true,
        true
    ));
    assert!(!q4k_prefill_dp4a_dispatch_enabled(
        false,
        Q4kPrefillDp4aMode::Dp4a,
        true,
        true
    ));
    assert!(!q4k_prefill_dp4a_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::Off,
        true,
        true
    ));
    assert!(!q4k_prefill_dp4a_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::F32Exact,
        true,
        true
    ));
    // Only `WeightMatrix::Q4KSoA` (not Q4KDirect/Q5K/Q6K/Q8_0) may dispatch.
    assert!(!q4k_prefill_dp4a_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::Dp4a,
        false,
        true
    ));
    assert!(!q4k_prefill_dp4a_dispatch_enabled(
        true,
        Q4kPrefillDp4aMode::Dp4a,
        true,
        false
    ));

    let (batch, rows, cols) = (64usize, 128usize, 512usize);
    let total = batch * cols;
    let ok = |b, r, c, ql, sl, xl, qsl, scl, suml| {
        q4k_prefill_dp4a_shape_ok(b, r, c, ql, sl, xl, qsl, scl, suml)
    };
    let good = (
        rows * cols / 8,
        rows * (cols / 256) * 5,
        total,
        total / 4,
        total / 32,
        total / 32,
    );
    assert!(ok(
        batch, rows, cols, good.0, good.1, good.2, good.3, good.4, good.5
    ));
    // batch >= 8, cols multiple of 256, rows > 0.
    assert!(!ok(
        7, rows, cols, good.0, good.1, good.2, good.3, good.4, good.5
    ));
    assert!(!ok(
        batch, rows, 384, good.0, 0, good.2, good.3, good.4, good.5
    ));
    assert!(!ok(batch, 0, cols, 0, 0, good.2, good.3, good.4, good.5));
    // Vec4 alignment + scratch sizing.
    assert!(!ok(
        batch,
        rows,
        cols,
        good.0 + 1,
        good.1,
        good.2,
        good.3,
        good.4,
        good.5
    ));
    assert!(!ok(
        batch,
        rows,
        cols,
        good.0,
        good.1,
        total - 1,
        good.3,
        good.4,
        good.5
    ));
    assert!(!ok(
        batch,
        rows,
        cols,
        good.0,
        good.1,
        total,
        good.3 + 1,
        good.4,
        good.5
    ));
    assert!(!ok(
        batch,
        rows,
        cols,
        good.0,
        good.1,
        total,
        good.3,
        good.4 - 1,
        good.5
    ));
    assert!(!ok(
        batch,
        rows,
        cols,
        good.0,
        good.1,
        total,
        good.3,
        good.4,
        good.5 - 1
    ));
}

#[test]
fn q4k_prefill_dp4a_tile_geometry_and_shared_budget() {
    assert_eq!(Q4kPrefillTile::T64x64.dims(), (64, 64));
    assert_eq!(Q4kPrefillTile::T64x32.dims(), (64, 32));
    assert_eq!(Q4kPrefillTile::T32x64.dims(), (32, 64));
    // Pre-unpacked `sh_wlo` + `sh_whi` + `sh_wdm` + `sh_xq` + `sh_xds` stay <= 16 KiB on all tiles.
    assert_eq!(Q4kPrefillTile::T64x64.shared_bytes(), 10240);
    assert_eq!(Q4kPrefillTile::T64x32.shared_bytes(), 7680);
    assert_eq!(Q4kPrefillTile::T32x64.shared_bytes(), 7680);
    assert_eq!(Q4kPrefillTile::T128x64.shared_bytes(), 15360);
    assert_eq!(
        parse_q4k_prefill_tile(Some("64x64")),
        Some(Q4kPrefillTile::T64x64)
    );
    assert_eq!(
        parse_q4k_prefill_tile(Some("64x32")),
        Some(Q4kPrefillTile::T64x32)
    );
    assert_eq!(
        parse_q4k_prefill_tile(Some("32x64")),
        Some(Q4kPrefillTile::T32x64)
    );
    assert_eq!(parse_q4k_prefill_tile(Some("bogus")), None);
    assert_eq!(parse_q4k_prefill_tile(None), None);

    // Auto selection defaults to 64x64 across batch sizes to avoid cold-JIT stalls
    // when transitioning across warmup (16) and prefill chunks (64/128).
    assert_eq!(
        select_q4k_prefill_tile(32, 4096, None),
        Q4kPrefillTile::T64x64
    );
    assert_eq!(
        select_q4k_prefill_tile(64, 4096, None),
        Q4kPrefillTile::T64x64
    );
    assert_eq!(
        select_q4k_prefill_tile(64, 5376, None),
        Q4kPrefillTile::T64x64
    );
    assert_eq!(
        select_q4k_prefill_tile(64, 21504, None),
        Q4kPrefillTile::T64x64
    );
    assert_eq!(
        select_q4k_prefill_tile(128, 4096, None),
        Q4kPrefillTile::T64x64
    );
    assert_eq!(
        select_q4k_prefill_tile(128, 5376, None),
        Q4kPrefillTile::T64x64
    );
    assert_eq!(
        select_q4k_prefill_tile(16, 5376, None),
        Q4kPrefillTile::T64x64
    );
    // Explicit override wins.
    assert_eq!(
        select_q4k_prefill_tile(128, 4096, Some(Q4kPrefillTile::T64x32)),
        Q4kPrefillTile::T64x32
    );

    // Grid geometry: gemma-4-31B down shape pp64 / pp128 and 32x64 row doubling.
    let g64 = q4k_prefill_grid(64, 5376, 5376, Q4kPrefillTile::T64x64);
    assert_eq!(g64.n_tiles, 84);
    assert_eq!(g64.m_tiles, 1);
    assert_eq!(g64.k_units, 5376 / 64);
    let g32 = q4k_prefill_grid(64, 5376, 5376, Q4kPrefillTile::T32x64);
    assert_eq!(g32.n_tiles, 168);
    assert_eq!(g32.k_units, 84);
    let p128 = q4k_prefill_grid(128, 5376, 5376, Q4kPrefillTile::T64x64);
    assert_eq!(p128.m_tiles, 2);
    assert_eq!(p128.n_tiles, 84);
    // 64x32 small-batch tile covers batch 32 in one token tile.
    let small = q4k_prefill_grid(32, 4096, 4096, Q4kPrefillTile::T64x32);
    assert_eq!(small.m_tiles, 1);
    assert_eq!(small.n_tiles, 64);
}

/// CPU reference of Q8_1 quantization + integer sums and the Q4_K chunk dot math.
/// `(q_sum, dot_low, dot_high)` per block.
fn q8_1_ref(x: &[f32]) -> (i32, Vec<i32>, f32) {
    let amax = x.iter().fold(0.0f32, |m, v| f32::max(m, v.abs()));
    let d = amax / 127.0f32;
    let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let q: Vec<i32> = x
        .iter()
        .map(|v| (v * inv_d).round_ties_even().clamp(-127.0, 127.0) as i32)
        .collect();
    let sum: i32 = q.iter().sum();
    (sum, q, d)
}

#[test]
fn q8_1_sums_and_q4k_chunk_scale_math_reference() {
    let x: Vec<f32> = (0..32usize)
        .map(|i| ((i as f32) * 0.37).sin() * 1.7)
        .collect();
    let (sum, q, xs) = q8_1_ref(&x);
    assert_eq!(sum, q.iter().sum::<i32>());
    assert!(q.iter().all(|&v| (-127..=127).contains(&v)));
    assert!((xs - x.iter().map(|v| v.abs()).fold(0.0f32, f32::max) / 127.0).abs() < 1e-7);

    // One 32-value nibble half: int dot and min correction vs dequantized reference.
    let nibbles: Vec<u32> = (0..32usize).map(|i| ((i * 5 + 3) % 16) as u32).collect();
    let d = 0.031f32;
    let m = 0.17f32;
    let dot: i32 = nibbles
        .iter()
        .zip(q.iter())
        .map(|(&n, &qv)| n as i32 * qv)
        .sum();
    let folded = xs * sum as f32;
    let kernel_style = xs * d * dot as f32 - m * folded;
    let dequant: f32 = nibbles
        .iter()
        .zip(q.iter())
        .map(|(&n, &qv)| (d * n as f32 - m) * qv as f32)
        .sum();
    let reference = dequant * xs;
    assert!(
        (kernel_style - reference).abs() < 1e-4,
        "kernel-style {kernel_style} vs reference {reference}"
    );

    // Packed 4-byte dp4a order matches `q & 0x0F0F0F0F` / `(q >> 4) & 0x0F0F0F0F`.
    let mut lo_words = [0u32; 8];
    let mut hi_words = [0u32; 8];
    for j in 0..8usize {
        for b in 0..4usize {
            lo_words[j] |= nibbles[j * 4 + b] << (b * 8);
            hi_words[j] |= ((j * 4 + b) as u32 % 16) << (b * 8 + 4);
        }
    }
    let packed_lo: u32 = lo_words[0] & 0x0F0F_0F0Fu32;
    assert_eq!(packed_lo & 0xFF, nibbles[0]);
    assert_eq!((packed_lo >> 8) & 0xFF, nibbles[1]);
    assert_eq!((packed_lo >> 16) & 0xFF, nibbles[2]);
    assert_eq!((packed_lo >> 24) & 0xFF, nibbles[3]);
    let packed_hi = (hi_words[0] >> 4u32) & 0x0F0F_0F0Fu32;
    assert_eq!(packed_hi & 0xFF, 0);
    assert_eq!((packed_hi >> 8) & 0xFF, 1);
    assert_eq!((packed_hi >> 16) & 0xFF, 2);
    assert_eq!((packed_hi >> 24) & 0xFF, 3);
}

#[test]
fn q4k_dp4a_exact_i32_parity_clamp_nibbles_and_large_sums() {
    use super::exact::scalar::*;

    // Negative activation at the -128 boundary must clamp to -127 and never emit 0x80.
    assert_eq!(clamp_q8_scaled(-128.0), -127);
    assert_eq!(clamp_q8_scaled(-128.75), -127);
    assert_eq!(clamp_q8_scaled(-512.0), -127);
    assert_eq!(clamp_q8_scaled(127.0), 127);
    assert_eq!(clamp_q8_scaled(255.0), 127);
    assert_eq!(clamp_q8_scaled(f32::NAN), 0);
    assert_eq!(clamp_q8_scaled(f32::INFINITY), 0);

    let mut x = [1.0f32; 32];
    x[0] = -1.0;
    let rms = row_rms(&x);
    let block = quantize_block(&x, rms);
    assert_eq!(block.q[0], -127);
    assert!(block.q.iter().all(|&v| (-127..=127).contains(&v)));
    for word in pack_q8_block(&block.q) {
        for lane in 0..4 {
            let byte = ((word >> (lane * 8)) & 0xFF) as u8;
            assert_ne!(byte, 0x80, "must never emit -128 byte");
        }
    }

    // Full signed nibble range [-8, +7] matches the strict scalar i32 oracle bit-for-bit,
    // including maximal magnitude block sums (32 * -8 * -127 = 32512).
    let mut w_signed = [0i32; 32];
    let mut w_u4 = [0u32; 32];
    for i in 0..32 {
        let q = (i as u32 * 5 + 3) % 16;
        w_u4[i] = q;
        w_signed[i] = signed_nibble(q);
    }
    assert!(w_signed.contains(&-8));
    assert!(w_signed.contains(&7));
    let mut q_extreme = [0i32; 32];
    for (i, slot) in q_extreme.iter_mut().enumerate() {
        *slot = if i % 2 == 0 { 127 } else { -127 };
    }
    let w_packed = pack_w_block(&w_signed);
    let q_packed = pack_q8_block(&q_extreme);
    let kernel_dot = kernel_dot_block_i32(&w_packed, &q_packed);
    let oracle_dot = oracle_dot_block_i32(&w_signed, &q_extreme);
    assert_eq!(kernel_dot, oracle_dot);
    let kernel_sum = oracle_sum_i32(&q_extreme);
    assert_eq!(kernel_sum, q_extreme.iter().sum::<i32>());

    // Verify exact equivalence between signed centered dot + (8d-m) bias and unsigned Q4_K.
    let dot_u = oracle_dot_unsigned_nibbles(&w_u4.map(|v| v as i32), &q_extreme);
    assert_eq!(kernel_dot + 8 * kernel_sum, dot_u);

    let x_scale = 0.013_671_875f32;
    let d = 0.03125f32;
    let m = 0.000_976_562_5f32;
    let kernel_term = kernel_block_term(x_scale, d, m, kernel_dot, kernel_sum);
    let oracle_term = oracle_block_term(x_scale, d, m, oracle_dot, oracle_sum_i32(&q_extreme));
    assert_eq!(
        kernel_term.to_bits(),
        oracle_term.to_bits(),
        "kernel/oracle two-level i32 term must be 0-bit delta"
    );
    let expected_unsigned = x_scale * d * dot_u as f32 - m * (x_scale * kernel_sum as f32);
    assert!(
        (kernel_term - expected_unsigned).abs() <= 1e-4,
        "signed centered + bias {kernel_term} vs unsigned {expected_unsigned}"
    );

    // Maximal magnitude all-negative block sum: 32 * (-8) * (-127) = 32512.
    let w_neg8 = [-8i32; 32];
    let q_neg127 = [-127i32; 32];
    let max_dot = kernel_dot_block_i32(&pack_w_block(&w_neg8), &pack_q8_block(&q_neg127));
    assert_eq!(max_dot, 32 * 8 * 127);
    assert_eq!(oracle_dot_block_i32(&w_neg8, &q_neg127), max_dot);
    // Signed-centered + bias equals the unsigned Q4_K dot with q_u4 = 0 for every lane.
    assert_eq!(
        max_dot + 8 * oracle_sum_i32(&q_neg127),
        oracle_dot_unsigned_nibbles(&[0i32; 32], &q_neg127)
    );

    // Multi-block accumulation stays within the single-promote non-contracted rule.
    let mut kernel_acc = 0.0f32;
    let mut oracle_acc = 0.0f32;
    for blk in 0..8usize {
        let mut wb = [0i32; 32];
        let mut qb = [0i32; 32];
        for i in 0..32 {
            let q = ((blk * 7 + i * 3) % 16) as u32;
            wb[i] = signed_nibble(q);
            qb[i] = if (i + blk) % 3 == 0 {
                -127
            } else {
                127 - ((i * blk) % 11) as i32
            };
        }
        let dk = 0.0078125f32 * (blk as f32 + 1.0);
        let mk = 0.000_244_140_62f32 * (blk as f32 + 1.0);
        let xsk = 0.003_906_25f32 * (blk as f32 + 1.0);
        let kd = kernel_dot_block_i32(&pack_w_block(&wb), &pack_q8_block(&qb));
        let od = oracle_dot_block_i32(&wb, &qb);
        let ks = oracle_sum_i32(&qb);
        kernel_acc = kernel_acc + kernel_block_term(xsk, dk, mk, kd, ks);
        oracle_acc = oracle_acc + oracle_block_term(xsk, dk, mk, od, ks);
        assert_eq!(kernel_acc.to_bits(), oracle_acc.to_bits(), "blk={blk}");
    }
}

#[test]
fn q4k_dp4a_single_promote_exact_bias_and_amax_9_scale_bits() {
    use super::exact::scalar::*;

    // Exact counterexample: d=3, m=0, scale_x=3/127, sum_q=127, dot_s=-1016.
    // dot_u = dot_s + 8*sum_q = u32-critical exact 0 in i32 before any f32 promote.
    let d = 3.0f32;
    let m = 0.0f32;
    let x_scale = 3.0f32 / 127.0f32;
    let kernel = kernel_block_term(x_scale, d, m, -1016, 127);
    let oracle = oracle_block_term(x_scale, d, m, -1016, 127);
    assert_eq!(
        kernel.to_bits(),
        0u32,
        "kernel counterexample must be exact +0.0"
    );
    assert_eq!(
        oracle.to_bits(),
        0u32,
        "oracle counterexample must be exact +0.0"
    );

    // amax=9 regression: scalar `d = amax * (1/127)` matches the adaptive kernel's
    // `d_hi = amax * (1.0f32 / 127.0f32)` bit-for-bit (1-ULP division differs here).
    let mut block_x = [0.0f32; 32];
    block_x[0] = 9.0f32;
    let block = quantize_block(&block_x, 1.0);
    let kernel_d = 9.0f32 * (1.0f32 / 127.0f32);
    assert_eq!(block.scale.to_bits(), kernel_d.to_bits());
    assert_eq!(block.q[0], 127);
    assert_eq!(block.sum, 127);
}

#[test]
fn q4k_dp4a_outlier_sideband_exact_and_no_double_count() {
    use super::exact::scalar::*;

    // Non-finite / zero RMS guards must never classify lanes as outliers.
    assert!(!is_outlier(100.0, 0.0));
    assert!(!is_outlier(100.0, f32::NAN));
    assert!(!is_outlier(100.0, f32::INFINITY));
    assert!(!is_outlier(f32::NAN, 1.0));
    assert!(!is_outlier(f32::INFINITY, 1.0));
    assert!(is_outlier(12.0, 1.0));
    assert!(!is_outlier(11.999_9, 1.0));

    // Row of 512 lanes: mostly 1.0 with one 100.0 outlier at lane 7 of block 0.
    // RMS ~= 4.53, ratio ~= 22 >= 12.
    let mut row = [1.0f32; 512];
    row[7] = 100.0;
    let rms = row_rms(&row);
    assert!(is_outlier(row[7], rms));
    assert!(!is_outlier(row[6], rms));

    let row_block: [f32; 32] = row[0..32].try_into().unwrap();
    let row_q = quantize_block(&row_block, rms);
    assert_eq!(row_q.outlier_mask, 1u32 << 7);
    assert_eq!(
        row_q.q[7], 0,
        "outlier lane must be zeroed in quantized i8 path"
    );
    assert_eq!(
        row_q.sum,
        row_q.q.iter().sum::<i32>(),
        "block sum must exclude outlier lane"
    );
    assert!(
        row_q
            .q
            .iter()
            .filter(|&&v| v != 0)
            .all(|&v| (-127..=127).contains(&v))
    );
    // All normal lanes quantize to about +-127 because the outlier was excluded from amax.
    assert!(row_q.q[0].abs() >= 120);

    // Full signed nibble weights covering [-8, 7].
    let mut w_signed = [0i32; 32];
    let mut q_u4 = [0u32; 32];
    for i in 0..32 {
        let q = ((i * 11 + 5) % 16) as u32;
        q_u4[i] = q;
        w_signed[i] = signed_nibble(q);
    }
    let d = 0.015625f32;
    let m = 0.000_488_281_25f32;
    let x_scale = row_q.scale;
    let dot_s = kernel_dot_block_i32(&pack_w_block(&w_signed), &pack_q8_block(&row_q.q));
    let oracle_dot = oracle_dot_block_i32(&w_signed, &row_q.q);
    assert_eq!(dot_s, oracle_dot);
    let quant_term = kernel_block_term(x_scale, d, m, dot_s, row_q.sum);
    assert_eq!(
        quant_term.to_bits(),
        oracle_block_term(x_scale, d, m, oracle_dot, oracle_sum_i32(&row_q.q)).to_bits()
    );

    // Sideband exactness: sparse FMA loop matches strict scalar oracle bit-for-bit.
    let x_block: [f32; 32] = row[0..32].try_into().unwrap();
    let side_kernel = kernel_outlier_block(quant_term, &x_block, &q_u4, d, m, row_q.outlier_mask);
    let side_oracle = oracle_outlier_block(quant_term, &x_block, &q_u4, d, m, row_q.outlier_mask);
    assert_eq!(side_kernel.to_bits(), side_oracle.to_bits());
    let total = side_kernel;

    // Zero double-counting: the quantized path contributes nothing for the outlier lane,
    // so the full exact contribution is `quant_term + w_dequant(row7) * row[7]`.
    let w_out = dequant_weight(q_u4[7], d, m);
    let outlier_exact = w_out.mul_add(row[7], 0.0);
    assert_eq!(total.to_bits(), (quant_term + outlier_exact).to_bits());
    // If double-counting were attempted with a non-zero quantized outlier lane, it differs.
    let double_count_probe = quant_term
        + kernel_block_term(x_scale, d, m, signed_nibble(q_u4[7]) * 127, 127)
        + outlier_exact;
    assert_ne!(total.to_bits(), double_count_probe.to_bits());
    // Sideband must be nonzero and material for a 100.0 outlier.
    assert!((total - quant_term).abs() > 1.0);

    // Non-finite and all-zero inputs produce clean zero masks / zero lanes.
    let nan_block = [f32::NAN; 32];
    let nan_q = quantize_block(&nan_block, 1.0);
    assert_eq!(nan_q.outlier_mask, 0);
    assert!(nan_q.q.iter().all(|&v| v == 0));
    let zero_row = [0.0f32; 512];
    let zero_rms = row_rms(&zero_row);
    assert_eq!(zero_rms, 0.0);
    let zero_block: [f32; 32] = zero_row[0..32].try_into().unwrap();
    let zero_q = quantize_block(&zero_block, zero_rms);
    assert_eq!(zero_q.outlier_mask, 0);
    assert_eq!(zero_q.sum, 0);
    assert_eq!(zero_q.scale, 0.0);
}
