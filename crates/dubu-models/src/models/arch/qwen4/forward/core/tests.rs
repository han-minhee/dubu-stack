use super::resolve_qwen4_gpu_graph;

#[test]
fn qwen4_gpu_graph_respects_override_and_per_device_recipe_default() {
    // Explicit env override wins on every device/recipe combination.
    assert!(resolve_qwen4_gpu_graph(Some(true), false, false));
    assert!(resolve_qwen4_gpu_graph(Some(true), true, false));
    assert!(!resolve_qwen4_gpu_graph(Some(false), true, true));
    assert!(!resolve_qwen4_gpu_graph(Some(false), false, true));

    // Without an override, each device's live recipe and platform capability decide.
    for recipe_gpu_graph in [false, true] {
        for platform_ok in [false, true] {
            assert_eq!(
                resolve_qwen4_gpu_graph(None, recipe_gpu_graph, platform_ok),
                recipe_gpu_graph && platform_ok,
                "recipe_gpu_graph={recipe_gpu_graph} platform_ok={platform_ok}"
            );
        }
    }
}
