//! Cluster status inspection (`dubu cluster status`).

use std::path::Path;

use anyhow::Result;
use serde_json::json;

use crate::cmd::info;
use crate::output::{self, BadgeLevel};
use crate::server_client::configured_client;

pub(crate) async fn cmd_cluster_status(
    url_override: Option<&str>,
    config: Option<&Path>,
    sets: &[String],
    usb4_addr: Option<&str>,
    json_out: bool,
) -> Result<()> {
    let cfg = info::profile_config(config, sets)?;
    let usb4_ifaces = dubu_dist::dist::net::discover_usb4_interfaces_with_override(usb4_addr);
    let windows_nd2 = dubu_dist::dist::nd2::probe_nd2();
    let (url, server) = match configured_client(url_override, config, sets) {
        Ok((u, client)) => (u, client.fetch_status().await),
        Err(err) => (
            url_override.unwrap_or("http://127.0.0.1:13828").to_owned(),
            crate::server_client::LiveServerStatus::offline("", Some(err.to_string())),
        ),
    };

    if json_out {
        let doc = json!({
            "cluster": {
                "mode": cfg.cluster.mode,
                "transport": cfg.cluster.transport,
                "profile": cfg.cluster.profile,
                "rank": cfg.cluster.rank,
                "world_size": cfg.cluster.world_size,
                "bootstrap": cfg.cluster.bootstrap,
                "wire_dtype": cfg.cluster.wire_dtype,
                "layer_split": cfg.cluster.layer_split,
                "hetero_policy": cfg.cluster.hetero_policy,
                "usb4_addr": cfg.cluster.usb4_addr,
                "usb4_socket": cfg.cluster.usb4_socket,
            },
            "usb4_links": usb4_ifaces,
            "windows_nd2": windows_nd2,
            "server": {
                "url": url,
                "reachable": server.reachable,
                "healthy": server.healthy,
                "models": server.models,
                "max_concurrent_requests": server.max_concurrent_requests,
                "available_request_slots": server.available_request_slots,
                "requests_in_flight": server.requests_in_flight,
                "requests_total": server.requests_total,
            }
        });
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }

    let role = if cfg.cluster.world_size <= 1 {
        "standalone".to_owned()
    } else if cfg.cluster.rank == 0 {
        format!("head (rank 0/{})", cfg.cluster.world_size)
    } else {
        format!(
            "worker (rank {}/{})",
            cfg.cluster.rank, cfg.cluster.world_size
        )
    };
    let mut cluster_fields = vec![
        ("Role", role),
        ("Mode", cfg.cluster.mode.clone()),
        ("Transport", cfg.cluster.transport.clone()),
        (
            "Topology",
            format!(
                "profile {} · wire {}",
                cfg.cluster.profile.as_deref().unwrap_or("auto"),
                cfg.cluster.wire_dtype
            ),
        ),
        ("Bootstrap", cfg.cluster.bootstrap.clone()),
    ];
    if let Some(ref split) = cfg.cluster.layer_split {
        cluster_fields.push(("Layer split", format!("{split:?}")));
    }
    print!("{}", output::render_section("Cluster", &cluster_fields));

    let mut link_fields: Vec<(String, String)> = if usb4_ifaces.is_empty() {
        vec![(
            "USB4/TB".to_owned(),
            "no link-local links detected".to_owned(),
        )]
    } else {
        usb4_ifaces
            .iter()
            .map(|iface| {
                let mut desc = format!(
                    "{} · {:.0}G · MTU {} · {:?}",
                    iface.ipv4, iface.link_speed_gbps, iface.mtu, iface.kind
                );
                if let Some(ref adv) = iface.advisory {
                    desc.push_str(&format!(" ({adv})"));
                }
                (iface.name.clone(), desc)
            })
            .collect()
    };
    if cfg!(target_os = "windows") || windows_nd2.available {
        link_fields.push((
            "Windows NDv2".to_owned(),
            if windows_nd2.available {
                format!(
                    "ready ({} addr(s): {:?})",
                    windows_nd2.adapter_addresses.len(),
                    windows_nd2.adapter_addresses
                )
            } else {
                format!(
                    "unavailable ({})",
                    windows_nd2
                        .reason
                        .as_deref()
                        .unwrap_or("ndprov.dll not loaded")
                )
            },
        ));
    }
    let link_refs: Vec<(&str, String)> = link_fields
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    print!(
        "\n{}",
        output::render_section("USB4 / Thunderbolt", &link_refs)
    );

    let srv_state = if server.reachable && server.healthy {
        output::status_badge(BadgeLevel::Ok, "healthy")
    } else if server.reachable {
        output::status_badge(BadgeLevel::Warn, "degraded")
    } else {
        output::status_badge(BadgeLevel::Muted, "offline")
    };
    let srv_fields = vec![
        ("Endpoint", url),
        ("State", srv_state),
        (
            "Slots",
            format!(
                "{}/{} free · {} in flight · {} total",
                server.available_request_slots,
                server.max_concurrent_requests,
                server.requests_in_flight,
                server.requests_total
            ),
        ),
        ("Loaded", server.models.len().to_string()),
    ];
    print!(
        "\n{}",
        output::render_section("Server / Gateway", &srv_fields)
    );
    Ok(())
}
