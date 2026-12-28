#[cfg(feature = "wgpu")]
use super::kernels::*;
use super::policy::*;
use super::*;
#[cfg(feature = "wgpu")]
use cubecl::CubeKernel;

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

#[cfg(feature = "wgpu")]
fn compile_kernel_wgsl(kernel: impl cubecl::CubeKernel, supports_wgsl_dp4a: bool) -> String {
    use cubecl::wgpu::WgslCompiler;
    use cubecl::{Compiler, WgpuCompilationOptions};

    let options = WgpuCompilationOptions {
        supports_wgsl_dp4a,
        ..Default::default()
    };
    WgslCompiler
        .compile(kernel.define(), &options)
        .expect("kernel compiles")
        .to_string()
}

#[cfg(feature = "wgpu")]
fn offline_properties() -> cubecl::prelude::DeviceProperties {
    use cubecl::ir::{
        DeviceIdentity, HardwareProperties, MemoryDeviceProperties, VectorSize, features::Features,
    };
    use cubecl::prelude::DeviceProperties;
    use cubecl::profile::TimingMethod;

    let hardware = HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        max_unit_register_count: None,
        plane_size_min: 64,
        plane_size_max: 64,
        max_bindings: 32,
        max_shared_memory_size: 65536,
        max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 1024),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        num_cpu_cores: None,
        num_cpu_physical_cores: None,
        last_level_cache_size: None,
        max_vector_size: VectorSize::MAX,
        cube_mma_reserved_shared_memory: 0,
    };
    DeviceProperties::new(
        Features::default(),
        MemoryDeviceProperties::new(u64::MAX, 256),
        hardware,
        TimingMethod::Device,
        DeviceIdentity {
            name: "offline".to_string(),
            fingerprint: "offline".to_string(),
            physical: None,
        },
    )
}

#[cfg(feature = "wgpu")]
fn compile_d1_wgsl(tile: Q4kPrefillTile, compact: bool) -> String {
    use std::sync::Arc;

    use cubecl::ir::{
        ElemType, FloatKind, IntKind, UIntKind,
        features::TypeUsage,
        settings::{ExecutionMode, KernelSettings},
    };
    use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};

    let mut props = offline_properties();
    props.register_address_type(AddressType::U32);
    for ty in [
        ElemType::Index,
        ElemType::Int(IntKind::I32),
        ElemType::UInt(UIntKind::U32),
        ElemType::Float(FloatKind::F32),
        ElemType::Bool,
    ] {
        props.register_type_usage(ty, TypeUsage::all());
    }
    let settings = KernelSettings::new(
        *CubeDim::new_1d(tile.cube_dim()),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let buf = || BufferCompilationArg { inplace: None };
    let props = Arc::new(props);
    let target = Arc::new(TargetProperties::default());
    match tile {
        Q4kPrefillTile::T64x64 => {
            let kernel = gemm_q4k_q8_1_dp4a_64x64_kernel::GemmQ4kQ81Dp4a64x64Kernel::new(
                settings,
                props,
                target,
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                (),
                compact,
            );
            compile_kernel_wgsl(kernel, true)
        }
        Q4kPrefillTile::T64x32 => {
            let kernel = gemm_q4k_q8_1_dp4a_64x32_kernel::GemmQ4kQ81Dp4a64x32Kernel::new(
                settings,
                props,
                target,
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                (),
                compact,
            );
            compile_kernel_wgsl(kernel, true)
        }
        Q4kPrefillTile::T32x64 => {
            let kernel = gemm_q4k_q8_1_dp4a_32x64_kernel::GemmQ4kQ81Dp4a32x64Kernel::new(
                settings,
                props,
                target,
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                (),
                compact,
            );
            compile_kernel_wgsl(kernel, true)
        }
        Q4kPrefillTile::T128x64 => {
            let kernel = gemm_q4k_q8_1_dp4a_128x64_kernel::GemmQ4kQ81Dp4a128x64Kernel::new(
                settings,
                props,
                target,
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                (),
                compact,
            );
            compile_kernel_wgsl(kernel, true)
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn q4k_prefill_dp4a_wgsl_uses_dot4_i8_packed() {
    let wgsl_64 = compile_d1_wgsl(Q4kPrefillTile::T64x64, true);
    // 4 rows x 8 tokens x (2 vec4 x 4 lanes x 2 halves) = 512 packed dots.
    assert_eq!(
        wgsl_64.matches("dot4I8Packed(").count(),
        512,
        "expected 512 native dp4a per 64x64 kernel"
    );
    assert!(
        !wgsl_64.contains("0x80u"),
        "dp4a polyfill must not be emitted"
    );
    assert!(
        !wgsl_64.contains("var<private>"),
        "transposed weight/accumulator arrays must scalarize into registers"
    );
    // Tile variants halve tokens/rows -> 256 packed dots each.
    for tile in [Q4kPrefillTile::T64x32, Q4kPrefillTile::T32x64] {
        let wgsl = compile_d1_wgsl(tile, true);
        assert_eq!(
            wgsl.matches("dot4I8Packed(").count(),
            256,
            "expected 256 packed dots for {tile:?}"
        );
        assert!(!wgsl.contains("0x80u"));
        assert!(
            !wgsl.contains("var<private>"),
            "arrays must scalarize for {tile:?}"
        );
    }
    let wgsl_128 = compile_d1_wgsl(Q4kPrefillTile::T128x64, true);
    assert_eq!(
        wgsl_128.matches("dot4I8Packed(").count(),
        512,
        "expected 512 native dp4a per 128x64 kernel"
    );
    assert!(!wgsl_128.contains("0x80u"));
    assert!(!wgsl_128.contains("var<private>"));
    // Legacy scale path compiles too and still uses native dp4a (compact switches only loader).
    let wgsl_legacy = compile_d1_wgsl(Q4kPrefillTile::T64x64, false);
    assert!(wgsl_legacy.contains("dot4I8Packed("));
    // Without native dp4a support the WGSL polyfill is emitted instead.
    let mut props = offline_properties();
    props.register_address_type(cubecl::prelude::AddressType::U32);
    for ty in [
        cubecl::ir::ElemType::Index,
        cubecl::ir::ElemType::Int(cubecl::ir::IntKind::I32),
        cubecl::ir::ElemType::UInt(cubecl::ir::UIntKind::U32),
        cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32),
        cubecl::ir::ElemType::Bool,
    ] {
        props.register_type_usage(ty, cubecl::ir::features::TypeUsage::all());
    }
    let settings = cubecl::ir::settings::KernelSettings::new(
        *cubecl::prelude::CubeDim::new_1d(128),
        cubecl::ir::settings::ExecutionMode::Unchecked,
        cubecl::prelude::AddressType::U32,
    );
    let kernel = gemm_q4k_q8_1_dp4a_64x64_kernel::GemmQ4kQ81Dp4a64x64Kernel::new(
        settings,
        std::sync::Arc::new(props),
        std::sync::Arc::new(cubecl::prelude::TargetProperties::default()),
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        (),
        (),
        (),
        (),
        true,
    );
    let polyfill = compile_kernel_wgsl(kernel, false);
    assert!(!polyfill.contains("dot4I8Packed("));
}

#[cfg(feature = "wgpu")]
#[test]
fn q4k_prefill_d2_wgsl_compiles_exact_no_contraction() {
    use std::sync::Arc;

    use cubecl::ir::{
        ElemType, FloatKind, IntKind, UIntKind,
        features::TypeUsage,
        settings::{ExecutionMode, KernelSettings},
    };
    use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};
    use cubecl::wgpu::WgslCompiler;
    use cubecl::{Compiler, WgpuCompilationOptions};

    let mut props = offline_properties();
    props.register_address_type(AddressType::U32);
    for ty in [
        ElemType::Index,
        ElemType::Int(IntKind::I32),
        ElemType::UInt(UIntKind::U32),
        ElemType::Float(FloatKind::F32),
        ElemType::Bool,
    ] {
        props.register_type_usage(ty, TypeUsage::all());
    }
    let settings = KernelSettings::new(
        *CubeDim::new_1d(128),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let buf = || BufferCompilationArg { inplace: None };
    let kernel = super::super::q4k::gemm_64x64_q4k_f32_nib_kernel::Gemm64x64Q4kF32NibKernel::new(
        settings,
        Arc::new(props),
        Arc::new(TargetProperties::default()),
        buf(),
        buf(),
        buf(),
        buf(),
        (),
        (),
        (),
        true,
    );
    let wgsl = WgslCompiler
        .compile(
            kernel.define(),
            &WgpuCompilationOptions {
                supports_wgsl_dp4a: true,
                ..Default::default()
            },
        )
        .expect("D2 kernel compiles")
        .to_string();
    // 2 KiB nibble qwords + 1 KiB f32 scales per 64-K chunk.
    assert!(wgsl.contains("array<u32, 512>"), "expected 512-u32 sh_wq");
    assert!(
        wgsl.contains("array<vec4<f32>, 64>"),
        "expected 64-vec4 sh_wdm"
    );
    assert!(
        !wgsl.contains("var<private>"),
        "all accumulators should scalarize"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn q4k_dp4a_gpu_exact_vs_cpu_q8_1_ref() {
    use crate::core::{
        dequantize_q4_k_row, quantize_q4_k_row, repack_q4_k_compact, repack_q4_k_legacy,
    };
    use crate::kernels::backend::{BackendPreference, Device};
    use crate::kernels::gemm::{CubeCount, CubeDim, reduce_gemm_ksplit};
    use crate::kernels::moe::quantize_f32_to_q8_1_sums;

    let dev = match Device::init(BackendPreference::Wgpu) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    if !dev.supports_q4k_soa_dp4a() {
        eprintln!(
            "skipping q4k_dp4a GPU test on non-Adreno device: {}",
            dev.profile.name
        );
        return;
    }

    let unpack_i8 = |word: u32, lane: usize| -> i32 {
        let b = ((word >> (lane * 8)) & 0xFF) as u8;
        (b as i8) as i32
    };
    let cpu_q8_1_dp4a_ref = |qs: &[u32],
                             sm: &[u32],
                             compact: bool,
                             x_qs: &[u32],
                             x_sc: &[f32],
                             x_sums: &[i32],
                             batch: usize,
                             rows: usize,
                             cols: usize|
     -> Vec<f32> {
        let sb_per_row = cols / 256;
        let x_blocks = cols / 32;
        let mut out = vec![0.0f32; batch * rows];
        for t in 0..batch {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for sb in 0..sb_per_row {
                    for chunk in 0..4usize {
                        let (d1, m1, d2, m2) = if compact {
                            let rec = (r * sb_per_row + sb) * 5;
                            let meta = sm[rec];
                            let sw = sm[rec + 1 + chunk];
                            let d = half::f16::from_bits((meta & 0xFFFF) as u16).to_f32();
                            let dmin = half::f16::from_bits((meta >> 16) as u16).to_f32();
                            (
                                d * (sw & 0xFF) as f32,
                                dmin * ((sw >> 8) & 0xFF) as f32,
                                d * ((sw >> 16) & 0xFF) as f32,
                                dmin * (sw >> 24) as f32,
                            )
                        } else {
                            let base = (r * sb_per_row + sb) * 8 + chunk * 2;
                            let sm0 = sm[base];
                            let sm1 = sm[base + 1];
                            (
                                half::f16::from_bits((sm0 & 0xFFFF) as u16).to_f32(),
                                half::f16::from_bits((sm0 >> 16) as u16).to_f32(),
                                half::f16::from_bits((sm1 & 0xFFFF) as u16).to_f32(),
                                half::f16::from_bits((sm1 >> 16) as u16).to_f32(),
                            )
                        };
                        let q_base = (r * sb_per_row + sb) * 32 + chunk * 8;
                        let blk = sb * 8 + chunk * 2;
                        let xb_lo = (t * x_blocks + blk) * 8;
                        let xb_hi = (t * x_blocks + blk + 1) * 8;
                        let mut s_lo = 0i32;
                        let mut s_hi = 0i32;
                        for wi in 0..8usize {
                            let qw = qs[q_base + wi];
                            let xl = x_qs[xb_lo + wi];
                            let xh = x_qs[xb_hi + wi];
                            for b in 0..4usize {
                                let lo = ((qw >> (b * 8)) & 0x0F) as i32;
                                let hi = ((qw >> (b * 8 + 4)) & 0x0F) as i32;
                                s_lo += lo * unpack_i8(xl, b);
                                s_hi += hi * unpack_i8(xh, b);
                            }
                        }
                        let xs_lo = x_sc[t * x_blocks + blk];
                        let xs_hi = x_sc[t * x_blocks + blk + 1];
                        let sum_lo = x_sums[t * x_blocks + blk] as f32;
                        let sum_hi = x_sums[t * x_blocks + blk + 1] as f32;
                        acc += xs_lo * d1 * s_lo as f32;
                        acc += xs_hi * d2 * s_hi as f32;
                        acc -= m1 * (xs_lo * sum_lo);
                        acc -= m2 * (xs_hi * sum_hi);
                    }
                }
                out[t * rows + r] = acc;
            }
        }
        out
    };

    let cases: &[(usize, usize, usize, u32)] = &[
        (16, 128, 256, 1),
        (32, 128, 512, 1),
        (37, 130, 512, 2),
        (64, 256, 1024, 1),
        (64, 256, 1024, 2),
        (128, 128, 512, 1),
        (128, 300, 1024, 2),
    ];
    let tiles = [
        Q4kPrefillTile::T64x64,
        Q4kPrefillTile::T64x32,
        Q4kPrefillTile::T32x64,
        Q4kPrefillTile::T128x64,
    ];

    for &(batch, rows, cols, k_split) in cases {
        let mut raw_q4k = Vec::new();
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let wf: Vec<f32> = (0..cols)
                .map(|c| {
                    let s = ((r as f32) * 0.13 + (c as f32) * 0.07).sin();
                    let t = ((r as f32) * 0.03 - (c as f32) * 0.11).cos();
                    s * 0.4 + t * 0.3
                })
                .collect();
            let qrow = quantize_q4_k_row(&wf).unwrap();
            dequantize_q4_k_row(&qrow, &mut w_deq[r * cols..(r + 1) * cols]).unwrap();
            raw_q4k.extend_from_slice(&qrow);
        }
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.19).sin() * 1.3 + ((i as f32) * 0.05).cos() * 0.7)
            .collect();
        let gx = dev.create_f32(&x);
        let x_blocks = batch * cols / 32;
        let gx_qs = dev.empty_u32((batch * cols / 4).next_multiple_of(4));
        let gx_sc = dev.empty_f32(x_blocks);
        let gx_sums = dev.empty_u32(x_blocks);
        quantize_f32_to_q8_1_sums(&dev, &gx, &gx_qs, &gx_sc, &gx_sums, batch * cols);
        let h_xqs = dev.read_u32(&gx_qs).unwrap();
        let h_xsc = dev.read_f32(&gx_sc).unwrap();
        let h_xsums: Vec<i32> = dev
            .read_u32(&gx_sums)
            .unwrap()
            .into_iter()
            .map(|w| w as i32)
            .collect();

        // Check GPU Q8_1 sums match exact sum of GPU's own quantized bytes.
        for blk in 0..x_blocks {
            let mut s = 0i32;
            for wi in 0..8usize {
                let w = h_xqs[blk * 8 + wi];
                for b in 0..4usize {
                    s += unpack_i8(w, b);
                }
            }
            assert_eq!(s, h_xsums[blk], "Q8_1 sum mismatch at blk={blk}");
        }

        // Exact f32 dequantized matmul reference (for reporting Q8_1 error vs kernel error).
        let mut ref_f32 = vec![0.0f32; batch * rows];
        for t in 0..batch {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_deq[r * cols + c] * x[t * cols + c];
                }
                ref_f32[t * rows + r] = acc;
            }
        }

        for compact in [true, false] {
            let rep = if compact {
                repack_q4_k_compact(&raw_q4k, rows, cols).unwrap()
            } else {
                repack_q4_k_legacy(&raw_q4k, rows, cols).unwrap()
            };
            let g_qs = dev.create_u32(&rep.qs);
            let g_sm = dev.create_u32(&rep.scales_mins);
            let ref_q8 = cpu_q8_1_dp4a_ref(
                &rep.qs,
                &rep.scales_mins,
                compact,
                &h_xqs,
                &h_xsc,
                &h_xsums,
                batch,
                rows,
                cols,
            );
            let g_out = dev.empty_f32(batch * rows);
            let g_part = dev.empty_f32(batch * rows * (k_split as usize));

            for tile in tiles {
                let grid = q4k_prefill_grid(batch, rows, cols, tile);
                let count = CubeCount::Static(grid.n_tiles as u32, grid.m_tiles as u32, k_split);
                let dim = CubeDim::new_1d(tile.cube_dim());
                let target = if k_split > 1 { &g_part } else { &g_out };
                unsafe {
                    match tile {
                        Q4kPrefillTile::T64x64 => {
                            gemm_q4k_q8_1_dp4a_64x64_kernel::launch_unchecked(
                                &dev.client,
                                count,
                                dim,
                                g_qs.as_vec4_arg(),
                                g_sm.as_arg(),
                                gx_qs.as_vec4_arg(),
                                gx_sc.as_arg(),
                                gx_sums.as_arg(),
                                target.as_arg(),
                                batch as u32,
                                rows as u32,
                                cols as u32,
                                k_split,
                                compact,
                            )
                        }
                        Q4kPrefillTile::T64x32 => {
                            gemm_q4k_q8_1_dp4a_64x32_kernel::launch_unchecked(
                                &dev.client,
                                count,
                                dim,
                                g_qs.as_vec4_arg(),
                                g_sm.as_arg(),
                                gx_qs.as_vec4_arg(),
                                gx_sc.as_arg(),
                                gx_sums.as_arg(),
                                target.as_arg(),
                                batch as u32,
                                rows as u32,
                                cols as u32,
                                k_split,
                                compact,
                            )
                        }
                        Q4kPrefillTile::T32x64 => {
                            gemm_q4k_q8_1_dp4a_32x64_kernel::launch_unchecked(
                                &dev.client,
                                count,
                                dim,
                                g_qs.as_vec4_arg(),
                                g_sm.as_arg(),
                                gx_qs.as_vec4_arg(),
                                gx_sc.as_arg(),
                                gx_sums.as_arg(),
                                target.as_arg(),
                                batch as u32,
                                rows as u32,
                                cols as u32,
                                k_split,
                                compact,
                            )
                        }
                        Q4kPrefillTile::T128x64 => {
                            gemm_q4k_q8_1_dp4a_128x64_kernel::launch_unchecked(
                                &dev.client,
                                count,
                                dim,
                                g_qs.as_vec4_arg(),
                                g_sm.as_arg(),
                                gx_qs.as_vec4_arg(),
                                gx_sc.as_arg(),
                                gx_sums.as_arg(),
                                target.as_arg(),
                                batch as u32,
                                rows as u32,
                                cols as u32,
                                k_split,
                                compact,
                            )
                        }
                    }
                }
                if k_split > 1 {
                    reduce_gemm_ksplit(&dev, target, &g_out, batch, rows, k_split);
                }
                let got = dev.read_f32(&g_out).unwrap();
                let mut max_abs = 0.0f32;
                let mut max_abs_f32 = 0.0f32;
                let mut max_rel = 0.0f32;
                let mut nan_cnt = 0usize;
                for i in 0..batch * rows {
                    if !got[i].is_finite() {
                        nan_cnt += 1;
                        continue;
                    }
                    let d = (got[i] - ref_q8[i]).abs();
                    max_abs = max_abs.max(d);
                    let denom = ref_q8[i].abs().max(1.0);
                    max_rel = max_rel.max(d / denom);
                    max_abs_f32 = max_abs_f32.max((got[i] - ref_f32[i]).abs());
                }
                eprintln!(
                    "dp4a tile={tile:?} compact={compact} M={batch} N={rows} K={cols} ks={k_split}: nan={nan_cnt} max_abs_vs_q8ref={max_abs:.6e} max_rel={max_rel:.6e} max_abs_vs_f32={max_abs_f32:.6e}"
                );
                assert_eq!(nan_cnt, 0, "NaN/Inf in output");
                assert!(
                    max_abs <= 1e-4,
                    "dp4a mismatch tile={tile:?} compact={compact} M={batch} N={rows} K={cols} ks={k_split}: max_abs={max_abs:.6e}"
                );
            }
        }
    }
}

#[test]
fn q4k_prefill_dp4a_adaptive_policy_resolution() {
    // Adaptive 15-bit DP4A is opt-in via `=adaptive` or `=3`; unset/other overrides stay off.
    for raw in [
        None,
        Some(""),
        Some("  "),
        Some("0"),
        Some("1"),
        Some("2"),
        Some("off"),
        Some("bogus"),
    ] {
        for model in [Q4kPrefillModel::Gemma4, Q4kPrefillModel::Other] {
            assert!(!resolve_q4k_prefill_dp4a_adaptive(true, model, raw));
        }
    }
    for raw in [Some("adaptive"), Some("ADAPTIVE"), Some("3")] {
        for model in [Q4kPrefillModel::Gemma4, Q4kPrefillModel::Other] {
            assert!(resolve_q4k_prefill_dp4a_adaptive(true, model, raw));
            assert!(!resolve_q4k_prefill_dp4a_adaptive(false, model, raw));
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn q4k_prefill_dp4a_adaptive_wgsl_uses_dot4_i8_packed() {
    use std::sync::Arc;

    use cubecl::ir::{
        ElemType, FloatKind, IntKind, UIntKind,
        features::TypeUsage,
        settings::{ExecutionMode, KernelSettings},
    };
    use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};

    let mut props = offline_properties();
    props.register_address_type(AddressType::U32);
    for ty in [
        ElemType::Index,
        ElemType::Int(IntKind::I32),
        ElemType::UInt(UIntKind::U32),
        ElemType::Float(FloatKind::F32),
        ElemType::Bool,
    ] {
        props.register_type_usage(ty, TypeUsage::all());
    }
    let settings = KernelSettings::new(
        *CubeDim::new_1d(128),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let buf = || BufferCompilationArg { inplace: None };
    let kernel = gemm_q4k_q8_1_dp4a_adaptive_64x64_kernel::GemmQ4kQ81Dp4aAdaptive64x64Kernel::new(
        settings,
        Arc::new(props),
        Arc::new(TargetProperties::default()),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        (),
        (),
        (),
        true,
    );
    let wgsl = compile_kernel_wgsl(kernel, true);
    // 512 primary Q8_hi dots + 512 sparse Q8_lo residual dots = 1024 native dot4I8Packed calls.
    assert_eq!(
        wgsl.matches("dot4I8Packed(").count(),
        1024,
        "expected 1024 native dp4a calls in adaptive 64x64 kernel"
    );
    assert!(!wgsl.contains("0x80u"), "dp4a polyfill must not be emitted");
    assert!(
        !wgsl.contains("var<private>"),
        "adaptive kernel arrays must scalarize into registers"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn q4k_dp4a_adaptive_gpu_outlier_accuracy() {
    use crate::core::{quantize_q4_k_row, repack_q4_k_compact, repack_q4_k_legacy};
    use crate::kernels::backend::{BackendPreference, Device};
    use crate::kernels::gemm::{CubeCount, CubeDim};
    use crate::kernels::moe::quantize_f32_to_q8_1_sums;

    let dev = match Device::init(BackendPreference::Wgpu) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    if !dev.supports_q4k_soa_dp4a() {
        eprintln!(
            "skipping adaptive q4k_dp4a GPU test on non-Adreno device: {}",
            dev.profile.name
        );
        return;
    }

    let (batch, rows, cols) = (64usize, 128usize, 512usize);
    let mut raw_q4k = Vec::new();
    for r in 0..rows {
        let wf: Vec<f32> = (0..cols)
            .map(|c| {
                let s = ((r as f32) * 0.13 + (c as f32) * 0.07).sin();
                let t = ((r as f32) * 0.03 - (c as f32) * 0.11).cos();
                s * 0.35 + t * 0.25
            })
            .collect();
        let qrow = quantize_q4_k_row(&wf).unwrap();
        raw_q4k.extend_from_slice(&qrow);
    }

    // Gemma 4-style activation matrix: small normal values (~0.08) + massive BOS/sink & GeGLU
    // outliers (up to +-450.0) in the same 32-element sub-blocks.
    let mut x = vec![0.0f32; batch * cols];
    for t in 0..batch {
        for c in 0..cols {
            let mut v = ((t * 17 + c * 31) as f32 * 0.11).sin() * 0.08;
            if t == 0 && (c % 32 == 3 || c % 32 == 19) {
                v = if c % 64 < 32 { 450.0 } else { -320.0 };
            } else if t % 11 == 0 && c % 64 == 7 {
                v = 180.0;
            }
            x[t * cols + c] = v;
        }
    }

    let gx = dev.create_f32(&x);
    let x_blocks = batch * cols / 32;
    let q_u32_len = (batch * cols / 4).next_multiple_of(4);
    let gx_qs = dev.empty_u32(q_u32_len);
    let gx_sc = dev.empty_f32(x_blocks);
    let gx_sums = dev.empty_u32(x_blocks);
    quantize_f32_to_q8_1_sums(&dev, &gx, &gx_qs, &gx_sc, &gx_sums, batch * cols);

    let gx_qs_hi = dev.empty_u32(q_u32_len);
    let gx_sc_hi = dev.empty_f32(x_blocks);
    let gx_sums_hi = dev.empty_u32(x_blocks);
    let gx_qs_lo = dev.empty_u32(q_u32_len);
    let gx_sc_lo = dev.empty_f32(x_blocks);
    let gx_sums_lo = dev.empty_u32(x_blocks);
    let q_cubes = (x_blocks as u32).div_ceil(128).max(1);
    unsafe {
        quantize_f32_to_q8_1_adaptive_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(q_cubes, 1, 1),
            CubeDim::new_1d(128),
            gx.as_vec4_arg(),
            gx_qs_hi.as_vec4_arg(),
            gx_sc_hi.as_arg(),
            gx_sums_hi.as_arg(),
            gx_qs_lo.as_vec4_arg(),
            gx_sc_lo.as_arg(),
            gx_sums_lo.as_arg(),
            x_blocks as u32,
            6.25f32,
        );
    }

    for compact in [true, false] {
        let rep = if compact {
            repack_q4_k_compact(&raw_q4k, rows, cols).unwrap()
        } else {
            repack_q4_k_legacy(&raw_q4k, rows, cols).unwrap()
        };
        // Exact f32 reference using the repacked layout's own (d, m) scales so compact=false
        // measures activation quantization error rather than legacy f16(d*sc) scale rounding.
        let mut ref_layout = vec![0.0f32; batch * rows];
        let sb_per_row = cols / 256;
        for r in 0..rows {
            let mut w_row = vec![0.0f32; cols];
            for sb in 0..sb_per_row {
                for chunk in 0..4usize {
                    let (d1, m1, d2, m2) = if compact {
                        let rec = (r * sb_per_row + sb) * 5;
                        let meta = rep.scales_mins[rec];
                        let sw = rep.scales_mins[rec + 1 + chunk];
                        let d = half::f16::from_bits((meta & 0xFFFF) as u16).to_f32();
                        let dmin = half::f16::from_bits((meta >> 16) as u16).to_f32();
                        (
                            d * (sw & 0xFF) as f32,
                            dmin * ((sw >> 8) & 0xFF) as f32,
                            d * ((sw >> 16) & 0xFF) as f32,
                            dmin * (sw >> 24) as f32,
                        )
                    } else {
                        let base = (r * sb_per_row + sb) * 8 + chunk * 2;
                        let sm0 = rep.scales_mins[base];
                        let sm1 = rep.scales_mins[base + 1];
                        (
                            half::f16::from_bits((sm0 & 0xFFFF) as u16).to_f32(),
                            half::f16::from_bits((sm0 >> 16) as u16).to_f32(),
                            half::f16::from_bits((sm1 & 0xFFFF) as u16).to_f32(),
                            half::f16::from_bits((sm1 >> 16) as u16).to_f32(),
                        )
                    };
                    let q_base = (r * sb_per_row + sb) * 32 + chunk * 8;
                    let k_base = sb * 256 + chunk * 64;
                    for wi in 0..8usize {
                        let qw = rep.qs[q_base + wi];
                        for b in 0..4usize {
                            let lo = ((qw >> (b * 8)) & 0x0F) as f32;
                            let hi = ((qw >> (b * 8 + 4)) & 0x0F) as f32;
                            w_row[k_base + wi * 4 + b] = d1 * lo - m1;
                            w_row[k_base + 32 + wi * 4 + b] = d2 * hi - m2;
                        }
                    }
                }
            }
            for t in 0..batch {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_row[c] * x[t * cols + c];
                }
                ref_layout[t * rows + r] = acc;
            }
        }
        let g_qs = dev.create_u32(&rep.qs);
        let g_sm = dev.create_u32(&rep.scales_mins);
        let g_out_single = dev.empty_f32(batch * rows);
        let g_out_adapt = dev.empty_f32(batch * rows);
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);

        unsafe {
            gemm_q4k_q8_1_dp4a_64x64_kernel::launch_unchecked(
                &dev.client,
                count.clone(),
                CubeDim::new_1d(128),
                g_qs.as_vec4_arg(),
                g_sm.as_arg(),
                gx_qs.as_vec4_arg(),
                gx_sc.as_arg(),
                gx_sums.as_arg(),
                g_out_single.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                1,
                compact,
            );
            gemm_q4k_q8_1_dp4a_adaptive_64x64_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                g_qs.as_vec4_arg(),
                g_sm.as_arg(),
                gx_qs_hi.as_vec4_arg(),
                gx_sc_hi.as_arg(),
                gx_sums_hi.as_arg(),
                gx_qs_lo.as_vec4_arg(),
                gx_sc_lo.as_arg(),
                gx_sums_lo.as_arg(),
                g_out_adapt.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                compact,
            );
        }

        let got_single = dev.read_f32(&g_out_single).unwrap();
        let got_adapt = dev.read_f32(&g_out_adapt).unwrap();
        let mut max_err_single = 0.0f32;
        let mut max_err_adapt = 0.0f32;
        for i in 0..batch * rows {
            assert!(
                got_adapt[i].is_finite(),
                "non-finite adaptive output at {i}"
            );
            max_err_single = max_err_single.max((got_single[i] - ref_layout[i]).abs());
            max_err_adapt = max_err_adapt.max((got_adapt[i] - ref_layout[i]).abs());
        }
        eprintln!(
            "adaptive outlier test compact={compact}: single_q8_max_err={max_err_single:.4e} adaptive_15bit_max_err={max_err_adapt:.4e} improvement={:.1}x",
            max_err_single / max_err_adapt.max(1e-9)
        );
        assert!(
            max_err_adapt < max_err_single * 0.05,
            "adaptive dual-level DP4A should slash outlier error by >20x (single={max_err_single:.4e}, adapt={max_err_adapt:.4e})"
        );
        assert!(
            max_err_adapt < 0.05,
            "adaptive dual-level DP4A max_abs={max_err_adapt:.4e} exceeded 0.05"
        );
    }
}
