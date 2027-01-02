use super::*;

/// Cache key for the compiled multi-plane SS13 DAG topology & offscreen slot allocation.
///
/// Keyed by `(active_planes_sig, plane_masters_sig, target_size, quality_tier)` so both
/// 60–240 Hz camera glide frames AND steady-topology 20 Hz `view_delta` ticks reuse the
/// compiled execution order, identity aliases, and register-allocated texture slots in O(1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PlaneDagCacheKey {
    pub active_planes_sig: u64,
    pub plane_masters_sig: u64,
    pub target_size: (u32, u32),
    pub quality_tier: (u8, u8, bool, bool, bool, bool, bool, usize, bool),
}

/// Scalar outputs of a compiled multi-plane DAG plan cached alongside `MultiPlaneScratch`'s
/// `world`, `hud`, `referenced_targets`, `target_slot_map`, `sprite_target_slots`, and
/// `identity_aliases` tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CachedPlaneDagPlan {
    pub active_game_plate: Option<i32>,
    pub lighting_plane_id: Option<i32>,
    pub emissive_plane_id: Option<i32>,
    pub specular_plane_id: Option<i32>,
    pub use_world_hud_split: bool,
    pub scratch_base: usize,
    pub depth_cap: usize,
    pub total_slots: usize,
}

#[inline]
fn dag_mix_u64(h: &mut u64, v: u64) {
    *h ^= v;
    *h = h.wrapping_mul(0x0000_0100_0000_01B3);
}

#[inline]
fn dag_mix_str(h: &mut u64, s: &str) {
    dag_mix_u64(h, s.len() as u64);
    for chunk in s.as_bytes().chunks(8) {
        let mut word = 0u64;
        for (i, &b) in chunk.iter().enumerate() {
            word |= u64::from(b) << (i * 8);
        }
        dag_mix_u64(h, word);
    }
}

fn hash_plane_items_dag_sig(items: &[PlaneDrawItem], h: &mut u64) {
    let mut has_sprites = false;
    let mut sprite_blend_mask: u8 = 0;
    for item in items {
        match item {
            PlaneDrawItem::Sprites { blend_bucket, .. } => {
                has_sprites = true;
                sprite_blend_mask |= 1u8 << ((*blend_bucket & !BLEND_BUCKET_FORCE_NEAREST).min(7));
            }
            PlaneDrawItem::Relay {
                source_target,
                blend,
                alpha,
                composed_cm,
                offset_xy,
                transform,
                is_fullscreen,
                ..
            } => {
                dag_mix_u64(h, 1);
                dag_mix_str(h, source_target);
                let flags = u64::from(*blend)
                    | (u64::from(*alpha > 0.0) << 8)
                    | (u64::from(*alpha >= 0.999) << 9)
                    | (u64::from(composed_cm.is_some()) << 10)
                    | (u64::from(*is_fullscreen) << 11)
                    | (u64::from(offset_xy[0].abs() < 0.01 && offset_xy[1].abs() < 0.01) << 12)
                    | (u64::from(transform.is_some()) << 13)
                    | (u64::from(has_sprites) << 14);
                dag_mix_u64(h, flags);
            }
            PlaneDrawItem::Group(g) => {
                dag_mix_u64(h, 2);
                if let Some(t) = g.target.as_deref() {
                    dag_mix_u64(h, 1);
                    dag_mix_str(h, t);
                } else {
                    dag_mix_u64(h, 0);
                }
                let g_filters = g.filters_slice();
                dag_mix_u64(h, g_filters.len() as u64);
                for f in g_filters {
                    if let Some(rs) = f.render_source.as_deref() {
                        dag_mix_u64(h, 1);
                        dag_mix_str(h, rs);
                    } else {
                        dag_mix_u64(h, 0);
                    }
                }
                hash_plane_items_dag_sig(&g.items, h);
                dag_mix_u64(h, 3);
            }
        }
    }
    dag_mix_u64(h, u64::from(has_sprites) | (u64::from(sprite_blend_mask) << 1));
}

fn compute_active_planes_sig(
    plane_items: &HashMap<i32, Vec<PlaneDrawItem>>,
    plane_has_world: &HashSet<i32>,
    plane_has_screen: &HashSet<i32>,
    scratch_pids: &mut Vec<i32>,
) -> u64 {
    scratch_pids.clear();
    for (&pid, items) in plane_items {
        if !items.is_empty() {
            scratch_pids.push(pid);
        }
    }
    scratch_pids.sort_unstable();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    dag_mix_u64(&mut h, scratch_pids.len() as u64);
    for &pid in scratch_pids.iter() {
        dag_mix_u64(&mut h, pid as u32 as u64);
        let ws_bits = u64::from(plane_has_world.contains(&pid))
            | (u64::from(plane_has_screen.contains(&pid)) << 1);
        dag_mix_u64(&mut h, ws_bits);
        if let Some(items) = plane_items.get(&pid) {
            hash_plane_items_dag_sig(items, &mut h);
        }
    }
    h
}

fn compute_plane_masters_sig(
    masters: &HashMap<i32, Arc<PlaneMasterInfo>>,
    reduce_plane_filters: bool,
    scratch_pids: &mut Vec<i32>,
) -> u64 {
    scratch_pids.clear();
    scratch_pids.extend(masters.keys().copied());
    scratch_pids.sort_unstable();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    dag_mix_u64(&mut h, scratch_pids.len() as u64);
    for &pid in scratch_pids.iter() {
        dag_mix_u64(&mut h, pid as u32 as u64);
        if let Some(m) = masters.get(&pid) {
            dag_mix_u64(&mut h, u64::from(m.alpha.to_bits()));
            let flags = u64::from(m.blend_mode)
                | (u64::from(m.transform.is_some()) << 8)
                | (u64::from(m.color.is_some()) << 9)
                | (u64::from(plane_has_active_filters(&m.filters, reduce_plane_filters)) << 10);
            dag_mix_u64(&mut h, flags);
            if let Some(rt) = m.render_target.as_deref() {
                dag_mix_u64(&mut h, 1);
                dag_mix_str(&mut h, rt);
            } else {
                dag_mix_u64(&mut h, 0);
            }
            dag_mix_u64(&mut h, m.filters.len() as u64);
            for f in &m.filters {
                if let Some(ft) = f.filter_type.as_deref() {
                    dag_mix_u64(&mut h, 1);
                    dag_mix_str(&mut h, ft);
                } else {
                    dag_mix_u64(&mut h, 0);
                }
                if let Some(rs) = f.render_source.as_deref() {
                    dag_mix_u64(&mut h, 1);
                    dag_mix_str(&mut h, rs);
                } else {
                    dag_mix_u64(&mut h, 0);
                }
            }
        }
    }
    h
}

/// Compile or O(1)-reuse the multi-plane SS13 DAG topology, execution orders, identity aliases,
/// and register-allocated offscreen texture slots.
///
/// Always clears per-frame execution runtime state (`evaluated`, `rendered_nonempty`,
/// `named_target_*`, `slot_dirty_rect`, etc.) while preserving the cached compiled DAG tables
/// across identical glide frames. Returns `(plan, cache_hit)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compile_or_reuse_plane_dag(
    mp: &mut MultiPlaneScratch,
    plane_items: &HashMap<i32, Vec<PlaneDrawItem>>,
    plane_has_world: &HashSet<i32>,
    plane_has_screen: &HashSet<i32>,
    masters: &HashMap<i32, Arc<PlaneMasterInfo>>,
    view_rev: u64,
    target_size: (u32, u32),
    memory_tier: GpuMemoryTier,
    group_depth_limit: usize,
    has_game_plate: bool,
    preset: GraphicsPreset,
    reduce_plane_filters_setting: bool,
    smooth_lighting: bool,
    gi_enabled: bool,
    has_fog: bool,
    post_enabled: bool,
) -> (CachedPlaneDagPlan, bool) {
    // Always reset per-frame runtime execution tables (even on DAG cache hit!).
    mp.evaluated.clear();
    mp.raw_light = None;
    mp.rendered_nonempty.clear();
    mp.named_target_slots.clear();
    mp.named_target_origins.clear();
    mp.named_target_pivots.clear();
    mp.rendered_sprite_targets.clear();
    mp.slot_dirty_rect.clear();
    mp.pending_scene_composites.clear();

    let reduce_plane_filters =
        reduce_plane_filters_setting || preset == GraphicsPreset::Performance;
    let active_planes_sig = compute_active_planes_sig(
        plane_items,
        plane_has_world,
        plane_has_screen,
        &mut mp.dag_sig_planes,
    );
    let plane_masters_sig =
        compute_plane_masters_sig(masters, reduce_plane_filters, &mut mp.dag_sig_planes);
    let dag_key = PlaneDagCacheKey {
        active_planes_sig,
        plane_masters_sig,
        target_size,
        quality_tier: (
            memory_tier as u8,
            preset as u8,
            reduce_plane_filters,
            smooth_lighting,
            gi_enabled,
            has_fog,
            post_enabled,
            group_depth_limit,
            has_game_plate,
        ),
    };

    if view_rev != 0
        && mp.dag_cache_key.as_ref() == Some(&dag_key)
        && mp.dag_cached_plan.is_some()
    {
        for (name, pid) in &mp.sprite_target_planes {
            mp.target_to_plane.entry(name.clone()).or_insert(*pid);
        }
        mp.dag_cache_hits = mp.dag_cache_hits.wrapping_add(1);
        return (mp.dag_cached_plan.unwrap(), true);
    }

    mp.dag_cache_misses = mp.dag_cache_misses.wrapping_add(1);

    // Retire only the previous frame's sprite targets, which may come from animated appearances.
    for name in &mp.sprite_target_names {
        if !mp
            .target_to_plane
            .get(name)
            .and_then(|id| masters.get(id))
            .is_some_and(|m| m.render_target.as_ref() == Some(name))
        {
            mp.target_to_plane.remove(name);
        }
    }
    mp.all_planes.clear();
    for deps in mp.deps_of.values_mut() {
        deps.clear();
    }
    mp.live.clear();
    mp.bfs.clear();
    mp.referenced_targets.clear();
    mp.in_deg.clear();
    for adj in mp.rev_adj.values_mut() {
        adj.clear();
    }
    mp.rem_consumers.clear();
    mp.ready.clear();
    mp.order.clear();
    mp.placed.clear();
    mp.target_slot_map.clear();
    mp.sprite_target_names.clear();
    mp.referenced_source_names.clear();
    mp.filter_referenced_source_names.clear();
    mp.sprite_target_slots.clear();
    mp.identity_aliases.clear();
    mp.inlined_planes.clear();

    let mut max_depth = 0usize;
    for (&pid, items) in plane_items {
        if !items.is_empty() {
            mp.all_planes.insert(pid);
            max_depth = max_depth.max(max_group_depth(items));
            collect_sprite_targets_in_items(
                pid,
                items,
                &mut mp.target_to_plane,
                &mut mp.sprite_target_names,
            );
        }
    }
    mp.sprite_target_planes.clear();
    for name in &mp.sprite_target_names {
        if let Some(&pid) = mp.target_to_plane.get(name) {
            mp.sprite_target_planes.push((name.clone(), pid));
        }
    }
    mp.all_planes.extend(masters.keys().copied());
    mp.deps_of.retain(|pid, _| mp.all_planes.contains(pid));
    mp.rev_adj.retain(|pid, _| mp.all_planes.contains(pid));

    for &pid in &mp.all_planes {
        let deps = mp.deps_of.entry(pid).or_default();
        if let Some(items) = plane_items.get(&pid) {
            collect_item_source_deps(pid, items, &mp.target_to_plane, deps);
        }
        if let Some(pm) = masters.get(&pid) {
            for f in &pm.filters {
                if let Some(rs) = &f.render_source {
                    if let Some(&src_pid) = mp.target_to_plane.get(rs) {
                        if src_pid != pid && !deps.contains(&src_pid) {
                            deps.push(src_pid);
                        }
                    }
                }
            }
        }
    }

    // 2. Backward reachability BFS from non-empty visible non-star planes.
    for &pid in &mp.all_planes {
        let pm = masters.get(&pid);
        let is_star = pm
            .and_then(|m| m.render_target.as_deref())
            .is_some_and(|rt| rt.starts_with('*'));
        let alpha = pm.map_or(1.0, |m| m.alpha);
        let has_items = plane_items.get(&pid).is_some_and(|v| !v.is_empty());
        if !is_star && alpha > 0.0 && has_items && mp.live.insert(pid) {
            mp.bfs.push_back(pid);
        }
    }
    while let Some(pid) = mp.bfs.pop_front() {
        if let Some(deps) = mp.deps_of.get(&pid) {
            for &dep in deps {
                mp.referenced_targets.insert(dep);
                if mp.live.insert(dep) {
                    mp.bfs.push_back(dep);
                }
            }
        }
    }

    // 2b. Identify the active Z-level's `*Game rendering plate`, lighting plane, and emissive plane.
    //     Compute `active_game_plate` when `want_world_fx || smooth_lighting` so multi-Z maps
    //     deterministically select the active deck's lighting plane even when GI/Fog/Post are off,
    //     while still running GI/Fog/Post passes strictly when `want_world_fx` is true.
    let want_world_fx = gi_enabled || has_fog || post_enabled;
    let active_game_plate: Option<i32> =
        if (want_world_fx || smooth_lighting) && has_game_plate {
            mp.relays.clear();
            for (&pid, items) in plane_items {
                collect_plate_relay_ops(pid, items, &mut mp.relays);
            }
            select_active_game_color_plate(&mp.target_to_plane, &mp.relays, &mp.plate_masters)
                .filter(|pid| mp.live.contains(pid))
        } else {
            None
        };

    let (lighting_plane_id, emissive_plane_id) =
        find_lighting_and_emissive_planes(active_game_plate, mp, masters, plane_items);
    let specular_plane_id = find_specular_plane(mp, masters, lighting_plane_id);
    if gi_enabled || post_enabled {
        for pid in [lighting_plane_id, emissive_plane_id].into_iter().flatten() {
            if Some(pid) != active_game_plate {
                mp.referenced_targets.insert(pid);
            }
        }
    }

    // 3. Topological sort (Kahn) with dependency-freeing tie-breaking.
    toposort_plane_dag(mp, masters);

    // 4. Partition execution order into world vs pure-HUD BEFORE liveness slot assignment.
    let use_world_hud_split = want_world_fx && active_game_plate.is_none();
    let mut world_order = std::mem::take(&mut mp.world);
    let mut hud_order = std::mem::take(&mut mp.hud);
    world_order.clear();
    hud_order.clear();
    world_order.extend(
        mp.order
            .iter()
            .copied()
            .filter(|p| mp.referenced_targets.contains(p)),
    );
    for &pid in &mp.all_planes {
        if !mp.live.contains(&pid) {
            continue;
        }
        let pm = masters.get(&pid);
        let blend = pm.map_or(0, |m| m.blend_mode);
        if pm
            .and_then(|m| m.render_target.as_deref())
            .is_some_and(|rt| rt.starts_with('*'))
        {
            continue;
        }
        if Some(pid) == lighting_plane_id
            && blend <= 1
            && mp.referenced_targets.contains(&pid)
            && mp.deps_of.values().any(|deps| deps.contains(&pid))
        {
            continue;
        }
        if use_world_hud_split
            && blend <= 1
            && plane_has_screen.contains(&pid)
            && !plane_has_world.contains(&pid)
        {
            hud_order.push(pid);
        } else {
            world_order.push(pid);
        }
    }

    // 5. Liveness interval coloring (register allocation) for referenced plane targets.
    let total_exec = world_order.len() + hud_order.len();
    let prod_pos = &mut mp.prod_pos;
    prod_pos.clear();
    for (pos, &pid) in world_order.iter().chain(hud_order.iter()).enumerate() {
        prod_pos.entry(pid).or_insert(pos);
    }
    let last_use = &mut mp.last_use;
    last_use.clear();
    for (pos, &pid) in world_order.iter().chain(hud_order.iter()).enumerate() {
        if prod_pos.get(&pid) != Some(&pos) {
            last_use.insert(pid, pos);
            continue;
        }
        if let Some(deps) = mp.deps_of.get(&pid) {
            for &dep in deps {
                let e = last_use.entry(dep).or_insert(pos);
                if pos > *e {
                    *e = pos;
                }
            }
        }
    }
    if gi_enabled || post_enabled {
        let gi_end = if use_world_hud_split {
            world_order.len()
        } else if let Some(agp) = active_game_plate {
            prod_pos.get(&agp).copied().unwrap_or(total_exec)
        } else {
            total_exec
        };
        for extra_pid in [lighting_plane_id, emissive_plane_id].into_iter().flatten() {
            let e = last_use.entry(extra_pid).or_insert(gi_end);
            if gi_end > *e {
                *e = gi_end;
            }
        }
    }

    // Zero-copy identity relay aliases resolved before interval coloring.
    for (pos, &pid) in world_order.iter().chain(hud_order.iter()).enumerate() {
        if !mp.referenced_targets.contains(&pid)
            || prod_pos.get(&pid) != Some(&pos)
            || (want_world_fx && active_game_plate == Some(pid))
            || (smooth_lighting
                && (lighting_plane_id == Some(pid) || specular_plane_id == Some(pid)))
        {
            continue;
        }
        let pm = masters.get(&pid);
        let pm_ok = pm.is_none_or(|m| {
            m.alpha >= 0.999
                && m.transform.is_none()
                && m.color.is_none()
                && !plane_has_active_filters(&m.filters, reduce_plane_filters)
        });
        if !pm_ok {
            continue;
        }
        let Some(items) = plane_items.get(&pid) else {
            continue;
        };
        if items.is_empty() {
            continue;
        }
        let mut single_src: Option<i32> = None;
        let mut valid = true;
        for item in items {
            let PlaneDrawItem::Relay {
                source_target,
                blend,
                alpha,
                composed_cm,
                offset_xy,
                transform,
                is_fullscreen,
                ..
            } = item
            else {
                valid = false;
                break;
            };
            if mp.sprite_target_names.contains(source_target) {
                valid = false;
                break;
            }
            let src_pid = mp.target_to_plane.get(source_target).copied();
            let src_live = src_pid.is_some_and(|sp| {
                mp.live.contains(&sp)
                    && plane_items.get(&sp).is_some_and(|v| !v.is_empty())
                    && masters.get(&sp).map_or(1.0, |m| m.alpha) > 0.0
            });
            if !src_live {
                continue;
            }
            let sp = src_pid.unwrap();
            if single_src.is_some()
                || sp == pid
                || !mp.referenced_targets.contains(&sp)
                || !prod_pos.get(&sp).is_some_and(|&spos| spos < pos)
                || composed_cm.is_some()
                || *blend > 2
                || *alpha < 0.999
                || !*is_fullscreen
                || offset_xy[0].abs() >= 0.01
                || offset_xy[1].abs() >= 0.01
                || transform.is_some()
            {
                valid = false;
                break;
            }
            single_src = Some(sp);
        }
        if valid {
            if let Some(src_pid) = single_src {
                let root = mp.identity_aliases.get(&src_pid).copied().unwrap_or(src_pid);
                mp.identity_aliases.insert(pid, root);
                let alias_end = last_use.get(&pid).copied().unwrap_or(pos);
                let root_end = last_use.entry(root).or_insert(alias_end);
                if alias_end > *root_end {
                    *root_end = alias_end;
                }
            }
        }
    }

    // Collect referenced source names & filter-referenced sources BEFORE inlining & slot
    // allocation so single-consumer plane inlining never elides any target sampled by a filter.
    for &pid in &mp.live {
        if let Some(items) = plane_items.get(&pid) {
            collect_referenced_source_names_in_items(items, &mut mp.referenced_source_names);
            collect_filter_source_names_in_items(items, &mut mp.filter_referenced_source_names);
        }
        if let Some(pm) = masters.get(&pid) {
            for f in &pm.filters {
                if let Some(rs) = f.render_source.as_deref().filter(|s| !s.is_empty()) {
                    mp.referenced_source_names.insert(rs.to_string());
                    mp.filter_referenced_source_names.insert(rs.to_string());
                }
            }
        }
    }

    // Zero-copy single-consumer plane inlining: when a `*` plane has no post-FX/filters, is
    // not sampled by any filter, and is referenced by exactly one top-level relay whose blend
    // semantics preserve exact pixel output (associative premultiplied src-over, or first live
    // item onto a fresh transparent offscreen `*` plane), inline its draw items directly into
    // the consumer's RenderPass and eliminate the producer's offscreen texture + fullscreen blit!
    {
        fn mark_group_relay_refs(
            items: &[PlaneDrawItem],
            target_to_plane: &HashMap<String, i32>,
            counts: &mut HashMap<i32, (usize, Option<(i32, usize)>)>,
        ) {
            for item in items {
                match item {
                    PlaneDrawItem::Relay { source_target, .. } => {
                        if let Some(&sp) = target_to_plane.get(source_target) {
                            let e = counts.entry(sp).or_insert((0, None));
                            e.0 = e.0.saturating_add(2);
                            e.1 = None;
                        }
                    }
                    PlaneDrawItem::Group(g) => {
                        mark_group_relay_refs(&g.items, target_to_plane, counts);
                    }
                    PlaneDrawItem::Sprites { .. } => {}
                }
            }
        }

        let mut relay_refs: HashMap<i32, (usize, Option<(i32, usize)>)> = HashMap::new();
        for &c_pid in world_order.iter().chain(hud_order.iter()) {
            if mp.identity_aliases.contains_key(&c_pid) {
                continue;
            }
            if let Some(items) = plane_items.get(&c_pid) {
                for (item_idx, item) in items.iter().enumerate() {
                    match item {
                        PlaneDrawItem::Relay { source_target, .. } => {
                            if let Some(&sp) = mp.target_to_plane.get(source_target) {
                                let e = relay_refs.entry(sp).or_insert((0, None));
                                e.0 = e.0.saturating_add(1);
                                if e.0 == 1 {
                                    e.1 = Some((c_pid, item_idx));
                                } else {
                                    e.1 = None;
                                }
                            }
                        }
                        PlaneDrawItem::Group(g) => {
                            mark_group_relay_refs(&g.items, &mp.target_to_plane, &mut relay_refs);
                        }
                        PlaneDrawItem::Sprites { .. } => {}
                    }
                }
            }
        }
        let alias_roots: HashSet<i32> = mp.identity_aliases.values().copied().collect();
        let mut inlined_pure_src_over: HashSet<i32> = HashSet::new();

        for (pos, &src_pid) in world_order.iter().chain(hud_order.iter()).enumerate() {
            if !mp.referenced_targets.contains(&src_pid)
                || prod_pos.get(&src_pid) != Some(&pos)
                || mp.identity_aliases.contains_key(&src_pid)
                || alias_roots.contains(&src_pid)
                || (want_world_fx && active_game_plate == Some(src_pid))
                || ((gi_enabled || post_enabled)
                    && (lighting_plane_id == Some(src_pid) || emissive_plane_id == Some(src_pid)))
                || (smooth_lighting
                    && (lighting_plane_id == Some(src_pid) || specular_plane_id == Some(src_pid)))
            {
                continue;
            }
            let Some(pm) = masters.get(&src_pid) else {
                continue;
            };
            let Some(rt) = pm.render_target.as_deref() else {
                continue;
            };
            if !rt.starts_with('*')
                || mp.sprite_target_names.contains(rt)
                || mp.filter_referenced_source_names.contains(rt)
                || pm.alpha < 0.999
                || pm.transform.is_some()
                || pm.color.is_some()
                || plane_has_active_filters(&pm.filters, reduce_plane_filters)
            {
                continue;
            }
            let Some(&(ref_count, Some((dst_pid, rel_idx)))) = relay_refs.get(&src_pid) else {
                continue;
            };
            if ref_count != 1
                || dst_pid == src_pid
                || mp.identity_aliases.contains_key(&dst_pid)
                || masters.get(&dst_pid).map_or(1.0, |m| m.alpha) <= 0.0
            {
                continue;
            }
            let Some(src_items) = plane_items.get(&src_pid) else {
                continue;
            };
            if src_items.is_empty()
                || src_items
                    .iter()
                    .any(|it| matches!(it, PlaneDrawItem::Group(_)))
            {
                continue;
            }
            let Some(dst_items) = plane_items.get(&dst_pid) else {
                continue;
            };
            let Some(PlaneDrawItem::Relay {
                blend: rel_blend,
                alpha: rel_alpha,
                composed_cm: None,
                offset_xy: rel_off,
                transform: None,
                is_fullscreen: true,
                ..
            }) = dst_items.get(rel_idx)
            else {
                continue;
            };
            if *rel_alpha < 0.999 || rel_off[0].abs() >= 0.01 || rel_off[1].abs() >= 0.01 {
                continue;
            }

            let src_all_src_over = src_items.iter().all(|it| match it {
                PlaneDrawItem::Sprites { blend_bucket, .. } => {
                    (*blend_bucket & !BLEND_BUCKET_FORCE_NEAREST) == 0
                }
                PlaneDrawItem::Relay {
                    source_target,
                    blend,
                    alpha,
                    ..
                } => {
                    if *alpha <= 0.0 {
                        return true;
                    }
                    let sub_pid = mp.target_to_plane.get(source_target).copied();
                    let sub_live = sub_pid.is_some_and(|sp| {
                        mp.live.contains(&sp)
                            && plane_items.get(&sp).is_some_and(|v| !v.is_empty())
                            && masters.get(&sp).map_or(1.0, |m| m.alpha) > 0.0
                    });
                    if !sub_live {
                        return true;
                    }
                    let sp = sub_pid.unwrap();
                    *blend <= 1
                        && (!mp.inlined_planes.contains_key(&sp)
                            || inlined_pure_src_over.contains(&sp))
                }
                PlaneDrawItem::Group(_) => false,
            });

            let dst_is_star = masters
                .get(&dst_pid)
                .and_then(|m| m.render_target.as_deref())
                .is_some_and(|t| t.starts_with('*'));
            let is_first_live_item_in_dst = dst_items[..rel_idx].iter().all(|prev| match prev {
                PlaneDrawItem::Relay {
                    source_target,
                    alpha,
                    ..
                } => {
                    if *alpha <= 0.0 {
                        return true;
                    }
                    !mp.target_to_plane.get(source_target).is_some_and(|&sp| {
                        mp.live.contains(&sp)
                            && plane_items.get(&sp).is_some_and(|v| !v.is_empty())
                            && masters.get(&sp).map_or(1.0, |m| m.alpha) > 0.0
                    })
                }
                _ => false,
            });

            let can_inline = (*rel_blend <= 1 && src_all_src_over)
                || (dst_is_star && is_first_live_item_in_dst && *rel_blend <= 2);
            if can_inline {
                mp.inlined_planes.insert(src_pid, dst_pid);
                if src_all_src_over {
                    inlined_pure_src_over.insert(src_pid);
                }
            }
        }

        // Propagate liveness intervals: any input dependency read by an inlined producer must
        // stay live until the ultimate non-inlined host plane executes!
        if !mp.inlined_planes.is_empty() {
            let inlined_snapshot: Vec<(i32, i32)> =
                mp.inlined_planes.iter().map(|(&s, &d)| (s, d)).collect();
            for (src_pid, mut host_pid) in inlined_snapshot {
                let mut hops = 0u8;
                while let Some(&next_host) = mp.inlined_planes.get(&host_pid) {
                    host_pid = next_host;
                    hops += 1;
                    if hops >= 16 {
                        break;
                    }
                }
                let host_pos = prod_pos.get(&host_pid).copied().unwrap_or(total_exec);
                if let Some(deps) = mp.deps_of.get(&src_pid) {
                    for &dep in deps {
                        let root_dep = mp.identity_aliases.get(&dep).copied().unwrap_or(dep);
                        let e = last_use.entry(root_dep).or_insert(host_pos);
                        if host_pos > *e {
                            *e = host_pos;
                        }
                    }
                }
            }
        }
    }

    let has_raw_light_slot = gi_enabled && smooth_lighting && lighting_plane_id.is_some();
    let slot_budget = PlaneSlotBudget::for_tier(
        memory_tier,
        has_raw_light_slot,
        max_depth.min(group_depth_limit),
    );
    let mut next_slot = assign_referenced_plane_slots(
        mp,
        &world_order,
        &hud_order,
        plane_items,
        masters,
        use_world_hud_split,
        slot_budget,
    );

    next_slot = assign_sprite_target_slots(mp, slot_budget, next_slot);
    let scratch_base = next_slot;
    let (depth_cap, total_slots) =
        slot_budget.finalize(scratch_base, max_depth, group_depth_limit);

    mp.world = world_order;
    mp.hud = hud_order;
    let plan = CachedPlaneDagPlan {
        active_game_plate,
        lighting_plane_id,
        emissive_plane_id,
        specular_plane_id,
        use_world_hud_split,
        scratch_base,
        depth_cap,
        total_slots,
    };
    mp.dag_cache_key = (view_rev != 0).then_some(dag_key);
    mp.dag_cached_plan = (view_rev != 0).then_some(plan);
    (plan, false)
}

/// Per-slot dirty region tracker for the current frame, supporting both single scissor
/// rects and scattered multi-rect filtered group batches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SlotDirty {
    Uninitialized,
    Full,
    Rect([u32; 4]),
    Multi(Vec<[u32; 4]>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ClearPlan {
    HardwareClear,
    NoOp,
    SingleRect([u32; 4]),
    MultiRects(Vec<[u32; 4]>),
}

impl ClearPlan {
    #[inline]
    fn needs_pipe(&self) -> bool {
        matches!(self, Self::SingleRect(_) | Self::MultiRects(_))
    }
}

#[derive(Clone, Copy)]
enum ScissorMode<'a> {
    Full,
    Single([u32; 4]),
    Batch {
        union: [u32; 4],
        rects: &'a [[u32; 4]],
        use_union_draw: bool,
        sum_area: u64,
        max_rect_area: u64,
    },
}

impl<'a> ScissorMode<'a> {
    #[inline]
    fn from_opt(scissor: Option<[u32; 4]>) -> Self {
        match scissor {
            Some(r) => Self::Single(r),
            None => Self::Full,
        }
    }

    #[inline]
    fn single_opt(self) -> Option<[u32; 4]> {
        match self {
            Self::Full => None,
            Self::Single(r) => Some(r),
            Self::Batch { union, .. } => Some(union),
        }
    }
}

#[inline]
fn union_scissor(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    if a[2] == 0 || a[3] == 0 {
        return b;
    }
    if b[2] == 0 || b[3] == 0 {
        return a;
    }
    let x0 = a[0].min(b[0]);
    let y0 = a[1].min(b[1]);
    let x1 = a[0].saturating_add(a[2]).max(b[0].saturating_add(b[2]));
    let y1 = a[1].saturating_add(a[3]).max(b[1].saturating_add(b[3]));
    [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)]
}

#[inline]
fn intersect_scissor(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[0].saturating_add(a[2]).min(b[0].saturating_add(b[2]));
    let y1 = a[1].saturating_add(a[3]).min(b[1].saturating_add(b[3]));
    if x1 <= x0 || y1 <= y0 {
        [0, 0, 0, 0]
    } else {
        [x0, y0, x1 - x0, y1 - y0]
    }
}

#[inline]
fn rects_intersect(a: [u32; 4], b: [u32; 4]) -> bool {
    let ax1 = a[0].saturating_add(a[2]);
    let ay1 = a[1].saturating_add(a[3]);
    let bx1 = b[0].saturating_add(b[2]);
    let by1 = b[1].saturating_add(b[3]);
    a[0] < bx1 && b[0] < ax1 && a[1] < by1 && b[1] < ay1
}

#[inline]
fn inflate_rect(r: [u32; 4], pad: u32, out_w: u32, out_h: u32) -> [u32; 4] {
    if pad == 0 || r[2] == 0 || r[3] == 0 {
        return r;
    }
    let x0 = r[0].saturating_sub(pad);
    let y0 = r[1].saturating_sub(pad);
    let x1 = r[0].saturating_add(r[2]).saturating_add(pad).min(out_w);
    let y1 = r[1].saturating_add(r[3]).saturating_add(pad).min(out_h);
    [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)]
}

#[inline]
fn clamp_scissor_rect(rect: [u32; 4], full_w: u32, full_h: u32) -> Option<[u32; 4]> {
    let x = rect[0].min(full_w);
    let y = rect[1].min(full_h);
    let w = rect[2].min(full_w.saturating_sub(x));
    let h = rect[3].min(full_h.saturating_sub(y));
    (w > 0 && h > 0).then_some([x, y, w, h])
}

#[inline]
fn prepare_slot_clear_mode(
    slot_dirty: &mut Vec<SlotDirty>,
    slot: usize,
    mode: ScissorMode<'_>,
    full_w: u32,
    full_h: u32,
) -> (wgpu::LoadOp<wgpu::Color>, ClearPlan) {
    if slot >= slot_dirty.len() {
        slot_dirty.resize(slot + 1, SlotDirty::Uninitialized);
    }
    let full_area = u64::from(full_w.max(1)).saturating_mul(u64::from(full_h.max(1)));
    let next_dirty = match mode {
        ScissorMode::Full => SlotDirty::Full,
        ScissorMode::Single(r) => SlotDirty::Rect(r),
        ScissorMode::Batch {
            union,
            rects,
            use_union_draw,
            sum_area,
            ..
        } => {
            if use_union_draw {
                SlotDirty::Rect(union)
            } else if sum_area.saturating_mul(4) <= full_area {
                SlotDirty::Multi(rects.to_vec())
            } else {
                SlotDirty::Full
            }
        }
    };
    let prev = std::mem::replace(&mut slot_dirty[slot], next_dirty);
    if matches!(mode, ScissorMode::Full) {
        return (
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            ClearPlan::HardwareClear,
        );
    }
    match prev {
        SlotDirty::Uninitialized | SlotDirty::Full => (
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            ClearPlan::HardwareClear,
        ),
        SlotDirty::Rect(prev_rect) => {
            let Some(clamped) = clamp_scissor_rect(prev_rect, full_w, full_h) else {
                return (wgpu::LoadOp::Load, ClearPlan::NoOp);
            };
            let prev_area = u64::from(clamped[2]).saturating_mul(u64::from(clamped[3]));
            if prev_area.saturating_mul(4) <= full_area {
                (wgpu::LoadOp::Load, ClearPlan::SingleRect(clamped))
            } else {
                (
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    ClearPlan::HardwareClear,
                )
            }
        }
        SlotDirty::Multi(prev_rects) => {
            let mut clamped_rects = Vec::with_capacity(prev_rects.len());
            let mut total_area = 0u64;
            for r in prev_rects {
                if let Some(c) = clamp_scissor_rect(r, full_w, full_h) {
                    total_area = total_area
                        .saturating_add(u64::from(c[2]).saturating_mul(u64::from(c[3])));
                    clamped_rects.push(c);
                }
            }
            if clamped_rects.is_empty() {
                (wgpu::LoadOp::Load, ClearPlan::NoOp)
            } else if total_area.saturating_mul(4) <= full_area {
                (wgpu::LoadOp::Load, ClearPlan::MultiRects(clamped_rects))
            } else {
                (
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    ClearPlan::HardwareClear,
                )
            }
        }
    }
}

/// Decide whether writing `slot` with `scissor` can skip a full-viewport `LoadOp::Clear` by
/// wiping only the previous dirty scissor rect(s) with `fs_clear_transparent` (`BlendState::REPLACE`).
/// Always falls back to `LoadOp::Clear(TRANSPARENT)` on first use each frame or after an unscissored write.
#[inline]
fn prepare_slot_clear(
    slot_dirty: &mut Vec<SlotDirty>,
    slot: usize,
    scissor: Option<[u32; 4]>,
    full_w: u32,
    full_h: u32,
) -> (wgpu::LoadOp<wgpu::Color>, ClearPlan) {
    prepare_slot_clear_mode(slot_dirty, slot, ScissorMode::from_opt(scissor), full_w, full_h)
}

#[inline]
fn apply_clear_plan(
    plan: &ClearPlan,
    clear_pipe: Option<&wgpu::RenderPipeline>,
    rpass: &mut wgpu::RenderPass<'_>,
) -> bool {
    let Some(pipe) = clear_pipe else {
        return false;
    };
    match plan {
        ClearPlan::SingleRect([cx, cy, cw, ch]) => {
            rpass.set_scissor_rect(*cx, *cy, *cw, *ch);
            rpass.set_pipeline(pipe);
            rpass.draw(0..4, 0..1);
            true
        }
        ClearPlan::MultiRects(rects) => {
            rpass.set_pipeline(pipe);
            for &[cx, cy, cw, ch] in rects {
                rpass.set_scissor_rect(cx, cy, cw, ch);
                rpass.draw(0..4, 0..1);
            }
            true
        }
        ClearPlan::HardwareClear | ClearPlan::NoOp => false,
    }
}

#[inline]
fn draw_quad_scissored(
    rpass: &mut wgpu::RenderPass<'_>,
    mode: ScissorMode<'_>,
    had_in_pass_clear: bool,
    out_w: u32,
    out_h: u32,
    draw_calls: &mut usize,
) {
    match mode {
        ScissorMode::Full => {
            if had_in_pass_clear {
                rpass.set_scissor_rect(0, 0, out_w, out_h);
            }
            rpass.draw(0..4, 0..1);
            *draw_calls += 1;
        }
        ScissorMode::Single([sx, sy, sw, sh]) => {
            rpass.set_scissor_rect(sx, sy, sw, sh);
            rpass.draw(0..4, 0..1);
            *draw_calls += 1;
        }
        ScissorMode::Batch {
            union,
            rects,
            use_union_draw,
            ..
        } => {
            if use_union_draw {
                rpass.set_scissor_rect(union[0], union[1], union[2], union[3]);
                rpass.draw(0..4, 0..1);
                *draw_calls += 1;
            } else {
                for &[sx, sy, sw, sh] in rects {
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                    rpass.draw(0..4, 0..1);
                    *draw_calls += 1;
                }
            }
        }
    }
}

#[inline]
fn expand_slot_dirty_mode(slot_dirty: &mut Vec<SlotDirty>, slot: usize, mode: ScissorMode<'_>) {
    if slot >= slot_dirty.len() {
        slot_dirty.resize(slot + 1, SlotDirty::Uninitialized);
    }
    let next = match (std::mem::replace(&mut slot_dirty[slot], SlotDirty::Full), mode) {
        (SlotDirty::Rect(prev), ScissorMode::Single(cur)) => {
            SlotDirty::Rect(union_scissor(prev, cur))
        }
        (SlotDirty::Rect(prev), ScissorMode::Batch { union, .. }) => {
            SlotDirty::Rect(union_scissor(prev, union))
        }
        (SlotDirty::Multi(mut prev), ScissorMode::Single(cur)) => {
            if prev.len() < 64 {
                prev.push(cur);
                SlotDirty::Multi(prev)
            } else {
                let mut u = cur;
                for r in prev {
                    u = union_scissor(u, r);
                }
                SlotDirty::Rect(u)
            }
        }
        (SlotDirty::Multi(mut prev), ScissorMode::Batch { union, rects, use_union_draw, .. }) => {
            if !use_union_draw && prev.len() + rects.len() <= 64 {
                prev.extend_from_slice(rects);
                SlotDirty::Multi(prev)
            } else {
                let mut u = union;
                for r in prev {
                    u = union_scissor(u, r);
                }
                SlotDirty::Rect(u)
            }
        }
        _ => SlotDirty::Full,
    };
    slot_dirty[slot] = next;
}

#[inline]
fn expand_slot_dirty(slot_dirty: &mut Vec<SlotDirty>, slot: usize, scissor: Option<[u32; 4]>) {
    expand_slot_dirty_mode(slot_dirty, slot, ScissorMode::from_opt(scissor));
}

#[inline]
fn mark_slot_full_dirty(slot_dirty: &mut Vec<SlotDirty>, slot: usize) {
    if slot >= slot_dirty.len() {
        slot_dirty.resize(slot + 1, SlotDirty::Uninitialized);
    }
    slot_dirty[slot] = SlotDirty::Full;
}

#[inline]
fn mark_slot_clean(slot_dirty: &mut Vec<SlotDirty>, slot: usize) {
    if slot >= slot_dirty.len() {
        slot_dirty.resize(slot + 1, SlotDirty::Uninitialized);
    }
    slot_dirty[slot] = SlotDirty::Rect([0, 0, 0, 0]);
}

/// Returns `true` iff every filter in `filters` is strictly translation-invariant and local
/// (`drop_shadow`, `blur`, `outline`, `bloom`, `color` with zero alpha offset, or no-op `alpha`
/// without `icon`/`render_source`). NEVER accepts `rays`, `wave`, `ripple`, `angular_blur`,
/// `radial_blur`, `motion_blur`, `displace`, `layer`, or any filter with `icon`/`render_source`.
fn filters_are_translation_invariant(filters: &[AppearanceFilter]) -> bool {
    if filters.is_empty() {
        return false;
    }
    for f in filters {
        if f.icon.as_deref().is_some_and(|s| !s.is_empty())
            || f.render_source.as_deref().is_some_and(|s| !s.is_empty())
        {
            return false;
        }
        match f.filter_type.as_deref() {
            Some("drop_shadow" | "blur" | "outline" | "bloom" | "alpha") => {}
            Some("color") => {
                if let Some(u) = build_color_filter_uniform(f) {
                    if u.cm_offset[3].abs() > 1e-5 {
                        return false;
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

/// Returns `true` if a group with zero visible sprites could still generate non-zero pixels
/// via a generative filter (`rays`, `layer`) or a color matrix with a non-zero alpha offset.
pub(super) fn group_can_generate_on_empty(group: &PlaneGroupItem) -> bool {
    if let Some(run) = &group.composed_cm {
        if run.as_slice().iter().any(|cm| cm.cm_offset[3].abs() > 1e-5) {
            return true;
        }
    }
    for f in group.filters_slice() {
        match f.filter_type.as_deref() {
            Some("rays" | "layer") => return true,
            Some("color") => {
                if build_color_filter_uniform(f).is_some_and(|u| u.cm_offset[3].abs() > 1e-5) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` if `group` is eligible for non-overlapping identical-filter batching.
fn group_is_batchable_filtered(group: &PlaneGroupItem) -> bool {
    if group.target.is_some()
        || group.blend > 2
        || group.composed_cm.is_some()
        || group.transform.is_some()
        || (group.alpha - 1.0).abs() >= 1e-4
        || group.items.is_empty()
    {
        return false;
    }
    if !filters_are_translation_invariant(group.filters_slice()) {
        return false;
    }
    group
        .items
        .iter()
        .all(|it| matches!(it, PlaneDrawItem::Sprites { .. }))
}

struct FilteredGroupBatch {
    /// Absolute indices into the plane's `items` slice belonging to this batch.
    item_indices: Vec<usize>,
    /// Disjoint physical scissor rectangles matching `item_indices` 1:1.
    draw_rects: Vec<[u32; 4]>,
    /// Conservative collision rects (`+4` px pad for half-res `bloom`; equal to `draw_rects` otherwise).
    collision_rects: Vec<[u32; 4]>,
    union_rect: [u32; 4],
    sum_area: u64,
    max_rect_area: u64,
    blend_pipe: u8,
    filters: Arc<[AppearanceFilter]>,
}

/// Greedily partition a contiguous run `items[run_start..run_end]` of batchable filtered
/// `PlaneDrawItem::Group`s into strictly non-overlapping identical-filter batches while
/// preserving exact Painter's Algorithm Z-order across overlapping groups of any filter type.
fn partition_filtered_group_batches(
    items: &[PlaneDrawItem],
    run_start: usize,
    run_end: usize,
    instances: &[SpriteInstanceCompact],
    logical_size: [f32; 2],
    out_w: u32,
    out_h: u32,
    parent_scissor: Option<[u32; 4]>,
) -> Vec<FilteredGroupBatch> {
    let mut batches: Vec<FilteredGroupBatch> = Vec::new();
    for idx in run_start..run_end {
        let PlaneDrawItem::Group(group) = &items[idx] else {
            continue;
        };
        let Some(aabb) = compute_group_logical_aabb(group, instances) else {
            continue;
        };
        let mut draw_rect = logical_aabb_to_scissor_rect(aabb, logical_size, out_w, out_h);
        if let Some(ps) = parent_scissor {
            draw_rect = intersect_scissor(draw_rect, ps);
        }
        // Cull completely offscreen filtered groups immediately!
        if draw_rect[2] == 0 || draw_rect[3] == 0 {
            continue;
        }
        let Some(filters_arc) = group.filters.as_ref() else {
            continue;
        };
        let has_bloom = filters_arc
            .iter()
            .any(|f| f.filter_type.as_deref() == Some("bloom"));
        let collision_rect = if has_bloom {
            inflate_rect(draw_rect, 4, out_w, out_h)
        } else {
            draw_rect
        };
        let blend_pipe = blend_mode_pipeline_index(group.blend);
        let area = u64::from(draw_rect[2]).saturating_mul(u64::from(draw_rect[3]));

        // Backward scan over existing batches in O(B):
        // - Find the earliest compatible batch `b_idx` that has matching `blend_pipe` & `filters`,
        //   disjoint `collision_rects`, AND is not Z-ordered behind any overlapping later batch.
        // - For `BLEND_ADD` (`blend_pipe == 1`), saturating RGBA8 addition is strictly commutative
        //   and associative (`(dst + a) + b == (dst + b) + a`), so an additive group may safely
        //   cross later `BLEND_ADD` batches while still stopping at any overlapping non-additive
        //   (`src-over`) barrier!
        let mut best_b: Option<usize> = None;
        for b_idx in (0..batches.len()).rev() {
            let candidate = &batches[b_idx];
            let both_additive = blend_pipe == 1 && candidate.blend_pipe == 1;
            let same_family = candidate.blend_pipe == blend_pipe
                && (Arc::ptr_eq(&candidate.filters, filters_arc)
                    || candidate.filters.as_ref() == filters_arc.as_ref());

            if both_additive {
                if same_family
                    && !candidate
                        .collision_rects
                        .iter()
                        .any(|&r| rects_intersect(r, collision_rect))
                {
                    best_b = Some(b_idx);
                }
            } else {
                // Non-additive Painter's Z-order invariant: if `idx`'s draw box intersects ANY
                // group in `candidate`, `idx` cannot join `candidate` AND cannot jump before it.
                if candidate
                    .draw_rects
                    .iter()
                    .any(|&r| rects_intersect(r, draw_rect))
                {
                    break;
                }
                if same_family
                    && !candidate
                        .collision_rects
                        .iter()
                        .any(|&r| rects_intersect(r, collision_rect))
                {
                    best_b = Some(b_idx);
                }
            }
        }
        if let Some(b_idx) = best_b {
            let b = &mut batches[b_idx];
            b.item_indices.push(idx);
            b.draw_rects.push(draw_rect);
            b.collision_rects.push(collision_rect);
            b.union_rect = union_scissor(b.union_rect, draw_rect);
            b.sum_area = b.sum_area.saturating_add(area);
            b.max_rect_area = b.max_rect_area.max(area);
        } else {
            batches.push(FilteredGroupBatch {
                item_indices: vec![idx],
                draw_rects: vec![draw_rect],
                collision_rects: vec![collision_rect],
                union_rect: draw_rect,
                sum_area: area,
                max_rect_area: area,
                blend_pipe,
                filters: Arc::clone(filters_arc),
            });
        }
    }
    batches
}

/// Topological sort (Kahn) over `mp.live` with dependency-freeing tie-breaking.
///
/// Prefers ready referenced-target planes before unreferenced final visible planes, and among
/// ready planes chooses the one whose execution immediately frees the most currently live
/// producer slots (maximizing live referenced producers whose remaining consumer count drops
/// to `0`), breaking ties deterministically by `*`-star rank and `plane_id`.
pub(super) fn toposort_plane_dag(
    mp: &mut MultiPlaneScratch,
    masters: &HashMap<i32, Arc<PlaneMasterInfo>>,
) {
    mp.in_deg.clear();
    for adj in mp.rev_adj.values_mut() {
        adj.clear();
    }
    mp.rem_consumers.clear();
    mp.ready.clear();
    mp.order.clear();
    mp.placed.clear();

    for &pid in &mp.live {
        mp.in_deg.insert(pid, 0);
    }
    for &pid in &mp.live {
        if let Some(deps) = mp.deps_of.get(&pid) {
            for &dep in deps {
                if mp.live.contains(&dep) {
                    *mp.in_deg.entry(pid).or_insert(0) += 1;
                    mp.rev_adj.entry(dep).or_default().push(pid);
                }
            }
        }
    }
    for (&dep, consumers) in &mp.rev_adj {
        if !consumers.is_empty() {
            mp.rem_consumers.insert(dep, consumers.len());
        }
    }
    let star_rank = |pid: i32| -> u8 {
        let is_star = masters
            .get(&pid)
            .and_then(|m| m.render_target.as_deref())
            .is_some_and(|rt| rt.starts_with('*'));
        if is_star { 0 } else { 1 }
    };
    for (&pid, &deg) in &mp.in_deg {
        if deg == 0 {
            mp.ready.push(pid);
        }
    }
    while !mp.ready.is_empty() {
        let best_idx = mp
            .ready
            .iter()
            .enumerate()
            .min_by_key(|&(_, &pid)| {
                let non_ref = u8::from(!mp.referenced_targets.contains(&pid));
                let freed = mp.deps_of.get(&pid).map_or(0usize, |deps| {
                    deps.iter()
                        .filter(|&&dep| {
                            mp.referenced_targets.contains(&dep)
                                && mp.rem_consumers.get(&dep).copied() == Some(1)
                        })
                        .count()
                });
                (non_ref, std::cmp::Reverse(freed), star_rank(pid), pid)
            })
            .map(|(idx, _)| idx)
            .unwrap();
        let pid = mp.ready.swap_remove(best_idx);
        mp.order.push(pid);
        if let Some(deps) = mp.deps_of.get(&pid) {
            for &dep in deps {
                if let Some(rem) = mp.rem_consumers.get_mut(&dep) {
                    *rem = rem.saturating_sub(1);
                }
            }
        }
        if let Some(consumers) = mp.rev_adj.get(&pid) {
            for &c in consumers {
                if let Some(d) = mp.in_deg.get_mut(&c) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        mp.ready.push(c);
                    }
                }
            }
        }
    }
    if mp.order.len() < mp.live.len() {
        mp.placed.extend(mp.order.iter().copied());
        for &pid in &mp.all_planes {
            if mp.live.contains(&pid) && !mp.placed.contains(&pid) {
                mp.order.push(pid);
            }
        }
    }
}

/// Assign offscreen texture slots to live referenced core `render_target` planes using
/// liveness interval coloring, recycling slots immediately after their final consumer runs.
///
/// Reclaims slot `0` whenever `!use_world_hud_split` (since `scene_target_key` writes directly
/// to `BgTexKey::Output` instead of `BgTexKey::PlaneTarget(0)`). Returns the next unused slot.
#[allow(clippy::too_many_arguments)]
pub(super) fn assign_referenced_plane_slots(
    mp: &mut MultiPlaneScratch,
    world_order: &[i32],
    hud_order: &[i32],
    plane_items: &HashMap<i32, Vec<PlaneDrawItem>>,
    masters: &HashMap<i32, Arc<PlaneMasterInfo>>,
    use_world_hud_split: bool,
    slot_budget: PlaneSlotBudget,
) -> usize {
    let total_exec = world_order.len() + hud_order.len();
    let mut next_slot = usize::from(use_world_hud_split);
    mp.target_slot_map.clear();
    mp.free_slots.clear();
    mp.live_slots.clear();
    for (pos, &pid) in world_order.iter().chain(hud_order.iter()).enumerate() {
        // Allocate producer slot BEFORE expiring dependencies read at `pos` so a plane
        // never aliases the slot of any input dependency it consumes on the same step!
        if mp.referenced_targets.contains(&pid)
            && mp.prod_pos.get(&pid) == Some(&pos)
            && !mp.identity_aliases.contains_key(&pid)
            && !mp.inlined_planes.contains_key(&pid)
        {
            let has_items = plane_items.get(&pid).is_some_and(|v| !v.is_empty());
            let alpha = masters.get(&pid).map_or(1.0, |m| m.alpha);
            if has_items && alpha > 0.0 {
                let slot = mp.free_slots.pop().or_else(|| {
                    if next_slot < slot_budget.max_plane_slot_end {
                        let s = next_slot;
                        next_slot += 1;
                        Some(s)
                    } else {
                        None
                    }
                });
                if let Some(slot) = slot {
                    mp.target_slot_map.insert(pid, slot);
                    let end_pos = mp
                        .last_use
                        .get(&pid)
                        .copied()
                        .filter(|&e| e >= pos)
                        .unwrap_or(total_exec);
                    mp.live_slots.push((slot, end_pos));
                }
            }
        }
        // Return slots whose final consumer has now executed.
        let mut k = 0;
        while k < mp.live_slots.len() {
            if mp.live_slots[k].1 <= pos {
                let (expired_slot, _) = mp.live_slots.swap_remove(k);
                mp.free_slots.push(expired_slot);
            } else {
                k += 1;
            }
        }
    }
    next_slot
}

/// Assign dedicated offscreen slots to live referenced sprite `render_target`s, prioritizing
/// filter-referenced targets (e.g. `makeHologram()`'s `*HoloScanline` alpha mask) so they are
/// never starved by `max_sprite_slot_end` when multi-Z plane targets fill the tier soft cap.
fn assign_sprite_target_slots(
    mp: &mut MultiPlaneScratch,
    slot_budget: PlaneSlotBudget,
    mut next_slot: usize,
) -> usize {
    let filter_slot_end = slot_budget
        .max_plane_slot_end
        .saturating_sub(slot_budget.reserved_depth * 3)
        .max(slot_budget.max_sprite_slot_end);
    let mut filter_targets: Vec<String> = Vec::new();
    let mut relay_targets: Vec<String> = Vec::new();
    for tname in &mp.sprite_target_names {
        if !mp.referenced_source_names.contains(tname.as_str())
            || !mp
                .target_to_plane
                .get(tname.as_str())
                .is_some_and(|pid| mp.live.contains(pid))
        {
            continue;
        }
        if mp.filter_referenced_source_names.contains(tname.as_str()) {
            filter_targets.push(tname.clone());
        } else {
            relay_targets.push(tname.clone());
        }
    }
    for tname in filter_targets {
        if next_slot >= filter_slot_end {
            break;
        }
        // Reserve deterministic per-target slots without publishing them until actually rendered
        // in the current frame; prevents consumers from sampling stale previous-frame contents.
        mp.sprite_target_slots.insert(tname, next_slot);
        next_slot += 1;
    }
    for tname in relay_targets {
        if next_slot >= slot_budget.max_sprite_slot_end {
            break;
        }
        mp.sprite_target_slots.insert(tname, next_slot);
        next_slot += 1;
    }
    next_slot
}

#[derive(Clone, Copy)]
enum PreparedRelayKind {
    DirectFullscreen,
    Transformed { use_linear_bg: bool },
    PlaneColor,
}

struct PreparedDirectRelay {
    kind: PreparedRelayKind,
    pipe_idx: usize,
    src_key: BgTexKey,
    uniform_offset: u32,
}

#[derive(Clone, Copy)]
struct InlineSpriteTarget {
    src_idx: u32,
    blend_bucket: u8,
    origin_xy: [f32; 2],
}

#[derive(Default)]
pub(super) struct InlineTargetScratch {
    non_inlineable: HashSet<String>,
    pub(super) producer_counts: HashMap<String, usize>,
    candidates: HashMap<String, InlineSpriteTarget>,
    pids: Vec<i32>,
}

fn collect_filter_source_names_in_items(items: &[PlaneDrawItem], out: &mut HashSet<String>) {
    for item in items {
        if let PlaneDrawItem::Group(g) = item {
            for f in g.filters_slice() {
                if let Some(rs) = f.render_source.as_deref().filter(|s| !s.is_empty()) {
                    if !out.contains(rs) {
                        out.insert(rs.to_string());
                    }
                }
            }
            collect_filter_source_names_in_items(&g.items, out);
        }
    }
}

fn count_sprite_target_producers_in_items(
    items: &[PlaneDrawItem],
    counts: &mut HashMap<String, usize>,
) {
    for item in items {
        if let PlaneDrawItem::Group(g) = item {
            if let Some(rt) = g.target.as_deref().filter(|s| !s.is_empty()) {
                if let Some(c) = counts.get_mut(rt) {
                    *c += 1;
                } else {
                    counts.insert(rt.to_string(), 1);
                }
            }
            count_sprite_target_producers_in_items(&g.items, counts);
        }
    }
}

fn validate_inline_relays_in_items(
    items: &[PlaneDrawItem],
    candidates: &mut HashMap<String, InlineSpriteTarget>,
    instances: &[SpriteInstanceCompact],
) {
    for item in items {
        match item {
            PlaneDrawItem::Relay {
                source_target,
                alpha,
                composed_cm,
                transform,
                ..
            } => {
                if *alpha <= 0.0 {
                    continue;
                }
                let Some(&cand) = candidates.get(source_target) else {
                    continue;
                };
                let Some(src_inst) = instances.get(cand.src_idx as usize) else {
                    candidates.remove(source_target);
                    continue;
                };
                let has_clip = src_inst.clip_rect[2] > src_inst.clip_rect[0]
                    && src_inst.clip_rect[3] > src_inst.clip_rect[1];
                if transform.is_some() && has_clip {
                    candidates.remove(source_target);
                    continue;
                }
                if let Some(run) = composed_cm {
                    let src_alpha = f32::from_bits(src_inst.alpha_bits);
                    let existing_stages = if src_inst.cm_index > 0 {
                        ((src_inst.cm_index >> 20) as usize) + 1
                    } else if src_inst.tint_rgba != 0xFFFF_FFFF {
                        1
                    } else {
                        0
                    };
                    let ok = existing_stages + run.as_slice().len() <= 4096
                        && run.as_slice().iter().all(|cm| {
                            // Positive alpha offsets materialize opaque pixels outside the sprite
                            // silhouette on an offscreen texture, whereas zero or negative alpha
                            // offsets (such as TG13 `partially_block_emissives` glass floor alpha
                            // thresholding) clamp transparent pixels back to `a = 0` — provided
                            // RGB offsets are also non-positive so subsequent color stages see
                            // `(0, 0, 0, 0)` just like after premultiplied offscreen round-trip.
                            let alpha_safe = cm.cm_offset[3] <= 1e-5
                                && (cm.cm_offset[3] >= -1e-5
                                    || (cm.cm_offset[0] <= 1e-5
                                        && cm.cm_offset[1] <= 1e-5
                                        && cm.cm_offset[2] <= 1e-5));
                            alpha_safe && (src_alpha >= 0.999 || cm_commutes_with_alpha(cm))
                        });
                    if !ok {
                        candidates.remove(source_target);
                    }
                }
            }
            PlaneDrawItem::Group(g) => {
                validate_inline_relays_in_items(&g.items, candidates, instances);
            }
            PlaneDrawItem::Sprites { .. } => {}
        }
    }
}

fn build_inlined_relay_instance(
    cand: InlineSpriteTarget,
    blend: u8,
    alpha: f32,
    composed_cm: Option<&ColorRun>,
    offset_xy: [f32; 2],
    transform: Option<Affine2D>,
    instances: &mut Vec<SpriteInstanceCompact>,
    cms: &mut Vec<ColorMatrixGpu>,
) -> PlaneDrawItem {
    let mut inst = instances[cand.src_idx as usize];
    let delta = [
        offset_xy[0] - cand.origin_xy[0],
        offset_xy[1] - cand.origin_xy[1],
    ];
    let pivot = [cand.origin_xy[0] + 16.0, cand.origin_xy[1] + 16.0];
    if let Some([ga, gb, gc, gd, ge, gf]) = transform {
        let [sa, sb, sd, se] = inst.affine_abcd;
        let [x, y, w, h] = inst.pos_size;
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let dx = cx - pivot[0];
        let dy = cy - pivot[1];
        let new_cx = pivot[0] + (ga * dx + gb * dy) + delta[0] + gc;
        let new_cy = pivot[1] + (gd * dx + ge * dy) + delta[1] + gf;
        inst.pos_size[0] = new_cx - w * 0.5;
        inst.pos_size[1] = new_cy - h * 0.5;
        inst.affine_abcd = [
            ga * sa + gb * sd,
            ga * sb + gb * se,
            gd * sa + ge * sd,
            gd * sb + ge * se,
        ];
    } else {
        inst.pos_size[0] += delta[0];
        inst.pos_size[1] += delta[1];
        if inst.clip_rect[2] > inst.clip_rect[0] && inst.clip_rect[3] > inst.clip_rect[1] {
            inst.clip_rect[0] += delta[0];
            inst.clip_rect[1] += delta[1];
            inst.clip_rect[2] += delta[0];
            inst.clip_rect[3] += delta[1];
        }
    }
    if let Some(run) = composed_cm {
        let start = (cms.len() as u32) + 1;
        let mut count = 0u32;
        if inst.cm_index > 0 {
            let src_start = ((inst.cm_index & 0xFFFFF) - 1) as usize;
            let src_len = ((inst.cm_index >> 20) as usize) + 1;
            for k in 0..src_len {
                let cm = cms[src_start + k];
                cms.push(cm);
                count += 1;
            }
        } else if inst.tint_rgba != 0xFFFF_FFFF {
            cms.push(tint_rgba_to_cm(inst.tint_rgba));
            count += 1;
        }
        for &cm in run.as_slice() {
            cms.push(cm);
            count += 1;
        }
        if count > 0 {
            inst.tint_rgba = 0xFFFF_FFFF;
            inst.cm_index = start | ((count - 1) << 20);
        }
    }
    let combined_alpha = (f32::from_bits(inst.alpha_bits) * alpha.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    inst.alpha_bits = combined_alpha.to_bits();
    let new_idx = instances.len() as u32;
    instances.push(inst);
    let force_nearest = cand.blend_bucket & BLEND_BUCKET_FORCE_NEAREST;
    PlaneDrawItem::Sprites {
        blend_bucket: blend_mode_pipeline_index(blend) | force_nearest,
        range: new_idx..(new_idx + 1),
    }
}

#[inline]
fn push_coalesced_plane_item(out: &mut Vec<PlaneDrawItem>, item: PlaneDrawItem) {
    if let PlaneDrawItem::Sprites {
        blend_bucket,
        range,
    } = &item
    {
        if range.start >= range.end {
            return;
        }
        if let Some(PlaneDrawItem::Sprites {
            blend_bucket: last_b,
            range: last_r,
        }) = out.last_mut()
        {
            if *last_b == *blend_bucket && last_r.end == range.start {
                last_r.end = range.end;
                return;
            }
        }
    }
    out.push(item);
}

fn rewrite_inlined_items_in_place(
    items: &mut Vec<PlaneDrawItem>,
    inline_targets: &HashMap<String, InlineSpriteTarget>,
    top_level: bool,
    instances: &mut Vec<SpriteInstanceCompact>,
    cms: &mut Vec<ColorMatrixGpu>,
    rewrote: &mut bool,
) {
    let old = std::mem::take(items);
    items.reserve(old.len());
    for item in old {
        match item {
            PlaneDrawItem::Group(mut g) => {
                if top_level {
                    if let Some(tname) = g.target.as_deref() {
                        if inline_targets.contains_key(tname) {
                            *rewrote = true;
                            if !tname.starts_with('*') {
                                for child in g.items {
                                    push_coalesced_plane_item(items, child);
                                }
                            }
                            continue;
                        }
                    }
                }
                rewrite_inlined_items_in_place(
                    &mut g.items,
                    inline_targets,
                    false,
                    instances,
                    cms,
                    rewrote,
                );
                items.push(PlaneDrawItem::Group(g));
            }
            PlaneDrawItem::Relay {
                source_target,
                blend,
                alpha,
                composed_cm,
                offset_xy,
                pivot,
                transform,
                is_fullscreen,
            } => {
                if let Some(&cand) = inline_targets.get(&source_target) {
                    *rewrote = true;
                    if alpha > 0.0 {
                        let inlined = build_inlined_relay_instance(
                            cand,
                            blend,
                            alpha,
                            composed_cm.as_ref(),
                            offset_xy,
                            transform,
                            instances,
                            cms,
                        );
                        push_coalesced_plane_item(items, inlined);
                    }
                } else {
                    items.push(PlaneDrawItem::Relay {
                        source_target,
                        blend,
                        alpha,
                        composed_cm,
                        offset_xy,
                        pivot,
                        transform,
                        is_fullscreen,
                    });
                }
            }
            other => push_coalesced_plane_item(items, other),
        }
    }
}

/// Inline single-sprite `render_target` groups (such as TGStation emissive blockers `[0x...]`
/// and `*space_overlay_target0` starlight tiles) directly into instanced `SpriteInstanceCompact`
/// batches whenever no plane/group filter samples them and every consumer relay can fold its
/// transform/color/alpha/blend bit-exactly.
///
/// Reuses persistent scratch maps/sets and appends rewritten relay instances in-place (coalescing
/// contiguous ranges directly without copying all 10k untouched `scratch_instances`!).
pub(super) fn inline_simple_sprite_targets_impl(
    cached_plane_masters: &HashMap<i32, Arc<PlaneMasterInfo>>,
    plane_items: &mut HashMap<i32, Vec<PlaneDrawItem>>,
    instances: &mut Vec<SpriteInstanceCompact>,
    cms: &mut Vec<ColorMatrixGpu>,
    scratch: &mut InlineTargetScratch,
) -> bool {
    scratch.non_inlineable.clear();
    scratch.producer_counts.clear();
    scratch.candidates.clear();
    scratch.pids.clear();

    for items in plane_items.values() {
        count_sprite_target_producers_in_items(items, &mut scratch.producer_counts);
    }
    // Fast-path: if no plane defines a single-sprite render target group, skip immediately!
    if scratch.producer_counts.is_empty() {
        return false;
    }

    for pm in cached_plane_masters.values() {
        if let Some(rt) = pm.render_target.as_deref().filter(|s| !s.is_empty()) {
            if !scratch.non_inlineable.contains(rt) {
                scratch.non_inlineable.insert(rt.to_string());
            }
        }
        for f in &pm.filters {
            if let Some(rs) = f.render_source.as_deref().filter(|s| !s.is_empty()) {
                if !scratch.non_inlineable.contains(rs) {
                    scratch.non_inlineable.insert(rs.to_string());
                }
            }
        }
    }
    for items in plane_items.values() {
        collect_filter_source_names_in_items(items, &mut scratch.non_inlineable);
    }

    for items in plane_items.values() {
        for item in items {
            let PlaneDrawItem::Group(g) = item else {
                continue;
            };
            let Some(tname) = g.target.as_deref().filter(|s| !s.is_empty()) else {
                continue;
            };
            if scratch.non_inlineable.contains(tname)
                || scratch.producer_counts.get(tname).copied() != Some(1)
            {
                continue;
            }
            let is_star = tname.starts_with('*');
            // Star (`*`) sprite targets are never drawn directly onto their producer plane; they
            // only render into a fresh transparent target (`dst == 0`), where `BLEND_ADD` (2 /
            // pipeline bucket 1) produces identical pixels to src-over (`src + 0 == src`)!
            let max_group_blend = if is_star { 2 } else { 1 };
            let max_base_bucket = if is_star { 1 } else { 0 };
            if !g.filters_slice().is_empty()
                || g.composed_cm.is_some()
                || g.transform.is_some()
                || g.alpha < 0.999
                || g.blend > max_group_blend
                || g.items.len() != 1
            {
                continue;
            }
            if let PlaneDrawItem::Sprites {
                blend_bucket,
                range,
            } = &g.items[0]
            {
                let base_blend = *blend_bucket & !BLEND_BUCKET_FORCE_NEAREST;
                if base_blend <= max_base_bucket && range.end == range.start.saturating_add(1) {
                    scratch.candidates.insert(
                        tname.to_string(),
                        InlineSpriteTarget {
                            src_idx: range.start,
                            blend_bucket: *blend_bucket,
                            origin_xy: g.origin_xy,
                        },
                    );
                }
            }
        }
    }
    if scratch.candidates.is_empty() {
        return false;
    }

    for items in plane_items.values() {
        validate_inline_relays_in_items(items, &mut scratch.candidates, instances);
        if scratch.candidates.is_empty() {
            return false;
        }
    }

    let mut rewrote = false;
    scratch.pids.extend(plane_items.keys().copied());
    scratch.pids.sort_unstable();
    for &pid in &scratch.pids {
        if let Some(items) = plane_items.get_mut(&pid) {
            rewrite_inlined_items_in_place(
                items,
                &scratch.candidates,
                true,
                instances,
                cms,
                &mut rewrote,
            );
        }
    }
    if rewrote {
        // Re-compact adjacent same-`blend_bucket` sprite runs fragmented by appended inlined
        // emissive/starlight instances (e.g. TGStation `*Emissive #0`: 21 draws -> 1 draw!).
        for &pid in &scratch.pids {
            if let Some(items) = plane_items.get_mut(&pid) {
                let needs_compact = items.windows(2).any(|w| {
                    matches!(
                        (&w[0], &w[1]),
                        (
                            PlaneDrawItem::Sprites {
                                blend_bucket: b0,
                                range: r0
                            },
                            PlaneDrawItem::Sprites {
                                blend_bucket: b1,
                                range: r1
                            }
                        ) if b0 == b1 && r0.end != r1.start
                    )
                });
                if !needs_compact {
                    continue;
                }
                let old = std::mem::take(items);
                let mut iter = old.into_iter().peekable();
                while let Some(first) = iter.next() {
                    if let PlaneDrawItem::Sprites {
                        blend_bucket: b,
                        range: r0,
                    } = first
                    {
                        if matches!(iter.peek(), Some(PlaneDrawItem::Sprites { blend_bucket: bj, .. }) if *bj == b)
                        {
                            let new_start = instances.len() as u32;
                            instances.extend_from_within(r0.start as usize..r0.end as usize);
                            while matches!(iter.peek(), Some(PlaneDrawItem::Sprites { blend_bucket: bj, .. }) if *bj == b)
                            {
                                if let Some(PlaneDrawItem::Sprites { range, .. }) = iter.next() {
                                    instances.extend_from_within(
                                        range.start as usize..range.end as usize,
                                    );
                                }
                            }
                            let new_end = instances.len() as u32;
                            items.push(PlaneDrawItem::Sprites {
                                blend_bucket: b,
                                range: new_start..new_end,
                            });
                        } else {
                            items.push(PlaneDrawItem::Sprites {
                                blend_bucket: b,
                                range: r0,
                            });
                        }
                    } else {
                        items.push(first);
                    }
                }
            }
        }
    }
    rewrote
}

#[derive(Default)]
pub(super) struct SpriteBucketScratch {
    cell_last_bucket: FastHashMap<(i32, i32), usize>,
    buckets: Vec<(u8, Vec<u32>)>,
    bucket_count: usize,
    pids: Vec<i32>,
}

/// Compute the conservative 32×32 logical-pixel cell range covered by a sprite instance,
/// matching `vs_sprite_atlas` (`shaders.wgsl`). Returns `None` for oversized (> 16 cells) or
/// non-finite sprites so they act as full Z-order barriers.
#[inline]
fn sprite_instance_cells(inst: &SpriteInstanceCompact) -> Option<(i32, i32, i32, i32)> {
    let [x, y, w, h] = inst.pos_size;
    let [a, b, d, e] = inst.affine_abcd;
    let (mut x0, mut y0, mut x1, mut y1) = if a == 1.0 && b == 0.0 && d == 0.0 && e == 1.0 {
        (x.min(x + w), y.min(y + h), x.max(x + w), y.max(y + h))
    } else {
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let hx = w.abs() * 0.5;
        let hy = h.abs() * 0.5;
        let rx = a.abs() * hx + b.abs() * hy;
        let ry = d.abs() * hx + e.abs() * hy;
        (cx - rx, cy - ry, cx + rx, cy + ry)
    };
    if inst.clip_rect[2] > inst.clip_rect[0] && inst.clip_rect[3] > inst.clip_rect[1] {
        x0 = x0.max(inst.clip_rect[0]);
        y0 = y0.max(inst.clip_rect[1]);
        x1 = x1.min(inst.clip_rect[2]).max(x0);
        y1 = y1.min(inst.clip_rect[3]).max(y0);
    }
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return None;
    }
    const CELL_SIZE: f32 = 32.0;
    const MAX_SPRITE_CELLS: i64 = 16;
    let cx0 = (x0 / CELL_SIZE).floor() as i32;
    let cy0 = (y0 / CELL_SIZE).floor() as i32;
    let cx1 = ((x1 - 5e-4).max(x0) / CELL_SIZE).floor() as i32;
    let cy1 = ((y1 - 5e-4).max(y0) / CELL_SIZE).floor() as i32;
    if cx1 < cx0 || cy1 < cy0 {
        return None;
    }
    let span_x = (cx1 as i64) - (cx0 as i64) + 1;
    let span_y = (cy1 as i64) - (cy0 as i64) + 1;
    if span_x.saturating_mul(span_y) > MAX_SPRITE_CELLS {
        return None;
    }
    Some((cx0, cy0, cx1, cy1))
}

fn coalesce_sprite_items_in_vec(
    items: &mut Vec<PlaneDrawItem>,
    instances: &mut Vec<SpriteInstanceCompact>,
    scratch: &mut SpriteBucketScratch,
) -> bool {
    let mut changed = false;
    // Recurse into any nested groups first.
    for item in items.iter_mut() {
        if let PlaneDrawItem::Group(g) = item {
            if coalesce_sprite_items_in_vec(&mut g.items, instances, scratch) {
                changed = true;
            }
        }
    }

    // Fast path: skip allocation unless there is at least one contiguous run of >= 3 `Sprites` items
    // (i.e., alternating `blend_bucket` transitions such as per-tile `liquid_turf` base + `BLEND_ADD` shine).
    let mut has_candidate_run = false;
    let mut run_len = 0usize;
    for item in items.iter() {
        if matches!(item, PlaneDrawItem::Sprites { .. }) {
            run_len += 1;
            if run_len >= 3 {
                has_candidate_run = true;
                break;
            }
        } else {
            run_len = 0;
        }
    }
    if !has_candidate_run {
        return changed;
    }

    let old = std::mem::take(items);
    items.reserve(old.len());
    let mut i = 0usize;
    while i < old.len() {
        if !matches!(old[i], PlaneDrawItem::Sprites { .. }) {
            items.push(old[i].clone());
            i += 1;
            continue;
        }
        let start = i;
        while i < old.len() && matches!(old[i], PlaneDrawItem::Sprites { .. }) {
            i += 1;
        }
        let count = i - start;
        if count < 3 {
            items.extend_from_slice(&old[start..i]);
            continue;
        }

        scratch.cell_last_bucket.clear();
        for b in scratch.buckets.iter_mut().take(scratch.bucket_count) {
            b.1.clear();
        }
        scratch.bucket_count = 0;
        let mut global_barrier: Option<usize> = None;

        for item in &old[start..i] {
            let PlaneDrawItem::Sprites {
                blend_bucket,
                range,
            } = item
            else {
                unreachable!();
            };
            let bb = *blend_bucket;
            for idx in range.clone() {
                let Some(inst) = instances.get(idx as usize) else {
                    continue;
                };
                let cell_bounds = sprite_instance_cells(inst);
                let min_bucket = match cell_bounds {
                    Some((cx0, cy0, cx1, cy1)) => {
                        let mut blocker = global_barrier;
                        for cy in cy0..=cy1 {
                            for cx in cx0..=cx1 {
                                if let Some(&b_idx) = scratch.cell_last_bucket.get(&(cx, cy)) {
                                    blocker = Some(blocker.map_or(b_idx, |cur| cur.max(b_idx)));
                                }
                            }
                        }
                        blocker.unwrap_or(0)
                    }
                    None => scratch.bucket_count.saturating_sub(1),
                };

                let chosen = (min_bucket..scratch.bucket_count)
                    .find(|&k| scratch.buckets[k].0 == bb);
                let target = match chosen {
                    Some(k) => {
                        scratch.buckets[k].1.push(idx);
                        k
                    }
                    None => {
                        let k = scratch.bucket_count;
                        scratch.bucket_count += 1;
                        if k < scratch.buckets.len() {
                            scratch.buckets[k].0 = bb;
                            scratch.buckets[k].1.clear();
                            scratch.buckets[k].1.push(idx);
                        } else {
                            scratch.buckets.push((bb, vec![idx]));
                        }
                        k
                    }
                };

                match cell_bounds {
                    Some((cx0, cy0, cx1, cy1)) => {
                        for cy in cy0..=cy1 {
                            for cx in cx0..=cx1 {
                                scratch.cell_last_bucket.insert((cx, cy), target);
                            }
                        }
                    }
                    None => {
                        global_barrier = Some(global_barrier.map_or(target, |cur| cur.max(target)));
                    }
                }
            }
        }

        if scratch.bucket_count < count {
            changed = true;
            for k in 0..scratch.bucket_count {
                let bb = scratch.buckets[k].0;
                let new_start = instances.len() as u32;
                let len = scratch.buckets[k].1.len();
                instances.reserve(len);
                for &src_idx in &scratch.buckets[k].1 {
                    let inst = instances[src_idx as usize];
                    instances.push(inst);
                }
                let new_end = instances.len() as u32;
                if new_end > new_start {
                    items.push(PlaneDrawItem::Sprites {
                        blend_bucket: bb,
                        range: new_start..new_end,
                    });
                }
            }
        } else {
            items.extend_from_slice(&old[start..i]);
        }
    }
    changed
}

pub(super) fn coalesce_non_overlapping_sprite_buckets_impl(
    plane_items: &mut HashMap<i32, Vec<PlaneDrawItem>>,
    instances: &mut Vec<SpriteInstanceCompact>,
    scratch: &mut SpriteBucketScratch,
) -> bool {
    scratch.pids.clear();
    scratch.pids.extend(plane_items.keys().copied());
    scratch.pids.sort_unstable();
    let mut changed = false;
    for i in 0..scratch.pids.len() {
        let pid = scratch.pids[i];
        if let Some(items) = plane_items.get_mut(&pid) {
            if coalesce_sprite_items_in_vec(items, instances, scratch) {
                changed = true;
            }
        }
    }
    changed
}

impl WgpuCompositor {
    pub(super) fn inline_simple_sprite_targets(&mut self) {
        let mut scratch = std::mem::take(&mut self.mp_scratch.inline_scratch);
        // Iterate up to 4 fixed-point passes so chained single-sprite targets (such as TG13's
        // 3-step `partially_block_emissives` chain on glass floors: `partial_emissive_block_*` ->
        // `*emissive_block_alpha_down_*` -> `*emissive_block_alpha_up_*` -> `EMISSIVE_PLANE`)
        // collapse completely into 1 batched sprite instance with zero offscreen RenderPasses.
        for _ in 0..4 {
            if !inline_simple_sprite_targets_impl(
                &self.cached_plane_masters,
                &mut self.scratch_plane_items,
                &mut self.scratch_instances,
                &mut self.scratch_cms,
                &mut scratch,
            ) {
                break;
            }
        }
        self.mp_scratch.inline_scratch = scratch;
    }

    pub(super) fn coalesce_non_overlapping_sprite_buckets(&mut self) {
        let mut scratch = std::mem::take(&mut self.mp_scratch.sprite_bucket_scratch);
        coalesce_non_overlapping_sprite_buckets_impl(
            &mut self.scratch_plane_items,
            &mut self.scratch_instances,
            &mut scratch,
        );
        self.mp_scratch.sprite_bucket_scratch = scratch;
    }

    fn ensure_clear_transparent_pipeline(&mut self, device: &wgpu::Device) -> wgpu::RenderPipeline {
        self.world_pipelines
            .entry("fs_clear_transparent")
            .or_insert_with(|| {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("dmrun_clear_transparent_layout"),
                    bind_group_layouts: &[],
                    push_constant_ranges: &[],
                });
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("dmrun_clear_transparent_pipeline"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &self.shader_module,
                        entry_point: Some("vs_quad"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &self.shader_module,
                        entry_point: Some("fs_clear_transparent"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: TARGET_FORMAT,
                            blend: Some(wgpu::BlendState::REPLACE),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleStrip,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                })
            })
            .clone()
    }

    fn flush_pending_scene_composites(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scene_target_key: BgTexKey,
        scene_cleared: &mut bool,
        pending: &mut Vec<(usize, usize, u32)>,
        draw_calls: &mut usize,
    ) {
        if pending.is_empty() {
            return;
        }
        // Re-ensure every pending slot's bind group right before starting the render pass so a
        // mid-frame `post_buf` growth (which clears `cached_post_bgs`) can never cause a missing
        // key or bind an outdated buffer. `post_staging` retains all prior slots `0..cursor`, so
        // the end-of-frame upload populates these offsets in the current `post_buf`.
        for &(src_slot, _, _) in pending.iter() {
            let src_key = BgTexKey::PlaneTarget(src_slot);
            self.ensure_post_bg(device, src_key, src_key);
        }
        let load_op = if *scene_cleared {
            wgpu::LoadOp::Load
        } else {
            *scene_cleared = true;
            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
        };
        let scene_view = self.resolve_bg_tex_view(scene_target_key);
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dmrun_ss13_plane_hw_composite_batch"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: load_op,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        let mut last_pipe: Option<usize> = None;
        for (src_slot, pipe_idx, offset) in pending.drain(..) {
            if last_pipe != Some(pipe_idx) {
                rpass.set_pipeline(&self.plane_composite_pipelines[pipe_idx]);
                last_pipe = Some(pipe_idx);
            }
            let src_key = BgTexKey::PlaneTarget(src_slot);
            let bg = &self.cached_post_bgs[&(src_key, src_key)];
            rpass.set_bind_group(0, bg, &[offset]);
            rpass.draw(0..4, 0..1);
            *draw_calls += 1;
        }
        drop(rpass);
        self.record_render_pass();
    }
    /// Execute the real SS13 multi-plane + `KEEP_TOGETHER` group + 14-filter composition DAG
    /// (`PLANE_MASTER`, `BLEND_MULTIPLY`/`ADD`/`SUBTRACT`/`INSET`, `*` plane & sprite render targets,
    /// positioned/transformed `render_source` relays, and all 14 BYOND filters on BOTH planes and
    /// sprite groups) using cached BindGroups, hardware ROP blending, and disjoint depth-indexed
    /// scratch pools!
    ///
    /// When Radiance Cascades 2D GI or GPU 2D DDA Fog-of-War is enabled, both passes execute
    /// strictly on the **WORLD** plate (`*Game rendering plate` on tg/NovaSector, or all non-HUD
    /// planes on custom worlds) BEFORE HUD / screen overlays are composited onto `output_target`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_multi_plane_ss13(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: Option<&DecodedView>,
        camera: &CameraFollow,
        assets: &AssetManager,
        settings: &RenderSettings,
        logical_size: [f32; 2],
        now_ms: f64,
        extras: Option<&SceneExtras>,
        use_linear: bool,
        gi_enabled: bool,
        has_fog: bool,
        gpu_particles_active: u32,
        post_slot_cursor: &mut usize,
        color_slot_cursor: &mut usize,
        draw_calls: &mut usize,
        sprite_draw_calls: &mut usize,
    ) -> (BgTexKey, bool, f32, bool) {
        self.flushed_post_slots = 0;
        self.flushed_color_slots = 0;
        self.unsubmitted_passes = usize::from(gpu_particles_active > 0);
        self.submitted_passes = 0;

        // 1. Compile or O(1)-reuse the multi-plane DAG topology + slot allocation across glide frames!
        let mut mp = std::mem::take(&mut self.mp_scratch);
        let (plan, _dag_hit) = compile_or_reuse_plane_dag(
            &mut mp,
            &self.scratch_plane_items,
            &self.scratch_plane_has_world,
            &self.scratch_plane_has_screen,
            &self.cached_plane_masters,
            self.incoming_view_rev,
            (self.output_target.width, self.output_target.height),
            self.memory_tier,
            self.max_group_depth,
            self.has_game_plate,
            settings.preset,
            settings.reduce_plane_filters,
            settings.smooth_lighting,
            gi_enabled,
            has_fog,
            settings.post_enabled(),
        );
        let active_game_plate = plan.active_game_plate;
        let lighting_plane_id = plan.lighting_plane_id;
        let emissive_plane_id = plan.emissive_plane_id;
        let specular_plane_id = plan.specular_plane_id;
        let use_world_hud_split = plan.use_world_hud_split;
        let scratch_base = plan.scratch_base;
        let depth_cap = plan.depth_cap;
        let total_slots = plan.total_slots;
        let world_order = std::mem::take(&mut mp.world);
        let hud_order = std::mem::take(&mut mp.hud);
        self.ensure_plane_targets(device, total_slots);

        let scene_target_key = if use_world_hud_split {
            BgTexKey::PlaneTarget(0)
        } else {
            BgTexKey::Output
        };
        let mut scene_cleared = false;
        let mut world_fx_applied = false;
        let mut rc_encode_ms = 0.0f32;
        let mut fog_active = false;

        // 6. Execute world planes (and in tg `*Game rendering plate` mode, apply GI + DDA Fog
        //    directly onto the active game plate before it is relayed beneath HUD planes!).
        self.execute_plane_slice(
            device,
            queue,
            encoder,
            view,
            camera,
            assets,
            settings,
            &world_order,
            scene_target_key,
            &mut scene_cleared,
            active_game_plate,
            lighting_plane_id,
            emissive_plane_id,
            specular_plane_id,
            scratch_base,
            depth_cap,
            logical_size,
            now_ms,
            extras,
            use_linear,
            gi_enabled,
            has_fog,
            &mut mp,
            post_slot_cursor,
            color_slot_cursor,
            draw_calls,
            sprite_draw_calls,
            &mut world_fx_applied,
            &mut rc_encode_ms,
            &mut fog_active,
        );

        // Ensure scene target is cleared to crisp black if zero visible planes drew anything.
        if !scene_cleared {
            let scene_view = self.resolve_bg_tex_view(scene_target_key);
            let _clr = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dmrun_ss13_empty_scene_clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            drop(_clr);
            self.record_render_pass();
        }

        // Draw any synthetic GPU compute particles (from `extras.extra_emitters`) onto the world.
        if gpu_particles_active > 0 {
            let scene_view = self.resolve_bg_tex_view(scene_target_key);
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dmrun_ss13_particles_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if self
                .particles
                .as_ref()
                .is_some_and(|p| p.render_in_pass(&mut rpass))
            {
                *draw_calls += 1;
            }
            drop(rpass);
            self.record_render_pass();
        }

        // 7. Non-tg multi-plane world-only GI & GPU 2D DDA Fog -> `BgTexKey::Output`,
        //    followed by pure HUD planes composited cleanly ON TOP of `BgTexKey::Output`!
        let mut final_key = scene_target_key;
        if use_world_hud_split {
            self.submit_long_frame(
                device,
                queue,
                encoder,
                *post_slot_cursor,
                *color_slot_cursor,
            );
            let mut cur_key = BgTexKey::PlaneTarget(0);
            if gi_enabled {
                let rc_t0 = Instant::now();
                let grid = self.radiance_grid(view, camera, extras, now_ms, settings);
                let dst_key = if has_fog || settings.post_enabled() {
                    BgTexKey::PlaneTarget(scratch_base)
                } else {
                    BgTexKey::Output
                };
                let lighting_slot = mp.raw_light.or_else(|| {
                    lighting_plane_id.and_then(|lp| mp.rendered_nonempty.get(&lp).copied())
                });
                let emissive_slot =
                    emissive_plane_id.and_then(|ep| mp.rendered_nonempty.get(&ep).copied());
                let src_view = resolve_view_from(
                    &self.plane_targets,
                    &self.transient_pool,
                    &self.output_target,
                    cur_key,
                );
                let dst_view = resolve_view_from(
                    &self.plane_targets,
                    &self.transient_pool,
                    &self.output_target,
                    dst_key,
                );
                let lighting_view = lighting_slot.map(|s| &self.plane_targets[s].view);
                let emissive_view = emissive_slot.map(|s| &self.plane_targets[s].view);
                let shader = &self.shader_module;
                let rc_pass = self.radiance_cascades.get_or_insert_with(|| {
                    RadianceCascadesPass::new(device, shader, TARGET_FORMAT)
                });
                let (reused, rc_passes) = rc_pass.execute_with_scene_counted(
                    device,
                    queue,
                    encoder,
                    &grid,
                    src_view,
                    dst_view,
                    lighting_view,
                    emissive_view,
                    true,
                    logical_size,
                    settings.gi_intensity,
                );
                self.reuse_static_gi = reused;
                self.record_passes(rc_passes);
                self.rc_grid.cached = Some(grid);
                *draw_calls += 1;
                cur_key = dst_key;
                rc_encode_ms = rc_t0.elapsed().as_secs_f32() * 1000.0;
                world_fx_applied = true;
            }
            if settings.post_enabled() {
                let dst = if has_fog {
                    BgTexKey::PlaneTarget(scratch_base + 1)
                } else {
                    BgTexKey::Output
                };
                self.world_post(
                    device,
                    queue,
                    encoder,
                    settings,
                    logical_size,
                    cur_key,
                    emissive_plane_id.and_then(|p| mp.rendered_nonempty.get(&p).copied()),
                    dst,
                    post_slot_cursor,
                    draw_calls,
                );
                cur_key = dst;
                world_fx_applied = true;
            }
            if has_fog && self.cached_fog_grid.is_some() {
                let eye_tile = camera.eye_grid_pos(now_ms);
                let q_cam = self
                    .raster_motion(camera.camera_offset_at(now_ms, self.anim.world_time()))
                    .camera;
                if self.encode_two_pass_fog(
                    device,
                    queue,
                    encoder,
                    cur_key,
                    BgTexKey::Output,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    logical_size,
                    q_cam,
                    eye_tile,
                    post_slot_cursor,
                    draw_calls,
                ) {
                    cur_key = BgTexKey::Output;
                    fog_active = true;
                    world_fx_applied = true;
                }
            }
            if cur_key != BgTexKey::Output {
                let offset = self.stage_post_slot(
                    device,
                    queue,
                    post_slot_cursor,
                    PostUniformRaw {
                        logical_size,
                        offset_xy: [0.0, 0.0],
                        p0: [COMPOSITE_MODE_DIRECT_COPY, 1.0, 0.0, 0.0],
                        p1: [0.0; 4],
                        color: [1.0; 4],
                    },
                );
                self.ensure_post_bg(device, cur_key, cur_key);
                let bg = &self.cached_post_bgs[&(cur_key, cur_key)];
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dmrun_ss13_world_to_output_copy"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.output_target.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&self.composite_pipeline);
                rpass.set_bind_group(0, bg, &[offset]);
                rpass.draw(0..4, 0..1);
                drop(rpass);
                *draw_calls += 1;
                self.record_render_pass();
            }
            final_key = BgTexKey::Output;

            if !hud_order.is_empty() {
                mp.slot_dirty_rect.clear();
                let mut hud_cleared = true;
                let mut unused_fx = false;
                let mut unused_rc = 0.0;
                let mut unused_fog = false;
                self.execute_plane_slice(
                    device,
                    queue,
                    encoder,
                    view,
                    camera,
                    assets,
                    settings,
                    &hud_order,
                    BgTexKey::Output,
                    &mut hud_cleared,
                    None,
                    None,
                    None,
                    None,
                    scratch_base,
                    depth_cap,
                    logical_size,
                    now_ms,
                    extras,
                    use_linear,
                    false,
                    false,
                    &mut mp,
                    post_slot_cursor,
                    color_slot_cursor,
                    draw_calls,
                    sprite_draw_calls,
                    &mut unused_fx,
                    &mut unused_rc,
                    &mut unused_fog,
                );
            }
        } else if (gi_enabled || has_fog || settings.post_enabled()) && active_game_plate.is_some() {
            // Active game plate path writes directly into `BgTexKey::Output`; prevent fallback
            // passes from running on top of HUD even if the plate had zero items this frame.
            world_fx_applied = true;
        }

        mp.world = world_order;
        mp.hud = hud_order;
        self.mp_scratch = mp;
        (final_key, world_fx_applied, rc_encode_ms, fog_active)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_plane_slice(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: Option<&DecodedView>,
        camera: &CameraFollow,
        assets: &AssetManager,
        settings: &RenderSettings,
        plane_slice: &[i32],
        scene_target_key: BgTexKey,
        scene_cleared: &mut bool,
        active_game_plate: Option<i32>,
        lighting_plane_id: Option<i32>,
        emissive_plane_id: Option<i32>,
        specular_plane_id: Option<i32>,
        scratch_base: usize,
        depth_cap: usize,
        logical_size: [f32; 2],
        now_ms: f64,
        extras: Option<&SceneExtras>,
        use_linear: bool,
        gi_enabled: bool,
        has_fog: bool,
        mp: &mut MultiPlaneScratch,
        post_slot_cursor: &mut usize,
        color_slot_cursor: &mut usize,
        draw_calls: &mut usize,
        sprite_draw_calls: &mut usize,
        world_fx_applied: &mut bool,
        rc_encode_ms: &mut f32,
        fog_active: &mut bool,
    ) {
        let want_world_fx = gi_enabled || has_fog || settings.post_enabled();
        let reduce_plane_filters =
            settings.reduce_plane_filters || settings.preset == GraphicsPreset::Performance;
        let mut pending_composites = std::mem::take(&mut mp.pending_scene_composites);
        pending_composites.clear();
        let order_len = plane_slice.len();
        let mut idx = 0usize;
        while idx < order_len {
            if self.should_submit_long_frame() {
                self.flush_pending_scene_composites(
                    device,
                    encoder,
                    scene_target_key,
                    scene_cleared,
                    &mut pending_composites,
                    draw_calls,
                );
                self.submit_long_frame(
                    device,
                    queue,
                    encoder,
                    *post_slot_cursor,
                    *color_slot_cursor,
                );
            }
            let pid = plane_slice[idx];
            let is_simple = |p: i32| -> bool {
                if (want_world_fx && active_game_plate == Some(p))
                    || mp.referenced_targets.contains(&p)
                    || (settings.smooth_lighting
                        && (lighting_plane_id == Some(p) || specular_plane_id == Some(p)))
                {
                    return false;
                }
                let pm = self.cached_plane_masters.get(&p);
                if let Some(m) = pm {
                    if m.render_target
                        .as_deref()
                        .is_some_and(|rt| rt.starts_with('*'))
                        || m.blend_mode >= 2
                        || m.alpha < 0.999
                        || m.transform.is_some()
                        || m.color.is_some()
                        || plane_has_active_filters(&m.filters, reduce_plane_filters)
                    {
                        return false;
                    }
                }
                self.scratch_plane_items.get(&p).is_some_and(|items| {
                    !items.is_empty()
                        && items
                            .iter()
                            .all(|it| matches!(it, PlaneDrawItem::Sprites { .. }))
                })
            };

            if is_simple(pid) {
                let start_idx = idx;
                while idx < order_len && is_simple(plane_slice[idx]) {
                    idx += 1;
                }
                self.flush_pending_scene_composites(
                    device,
                    encoder,
                    scene_target_key,
                    scene_cleared,
                    &mut pending_composites,
                    draw_calls,
                );
                let load_op = if *scene_cleared {
                    wgpu::LoadOp::Load
                } else {
                    *scene_cleared = true;
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                };
                let scene_view = self.resolve_bg_tex_view(scene_target_key);
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dmrun_ss13_coalesced_world_planes"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: scene_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_bind_group(0, &self.atlas_scene_bg, &[]);
                let mut cur_linear: Option<bool> = None;

                let mut pending_run: Option<(u8, Range<u32>)> = None;
                for &spid in &plane_slice[start_idx..idx] {
                    if let Some(items) = self.scratch_plane_items.get(&spid) {
                        for item in items {
                            if let PlaneDrawItem::Sprites {
                                blend_bucket,
                                range,
                            } = item
                            {
                                match pending_run.as_mut() {
                                    Some((pb, pr))
                                        if *pb == *blend_bucket && pr.end == range.start =>
                                    {
                                        pr.end = range.end;
                                    }
                                    Some((pb, pr)) => {
                                        let force_nearest = (*pb & BLEND_BUCKET_FORCE_NEAREST) != 0;
                                        let pipe_idx = (*pb & !BLEND_BUCKET_FORCE_NEAREST) as usize;
                                        let want_linear = use_linear && !force_nearest;
                                        if cur_linear != Some(want_linear) {
                                            rpass.set_bind_group(
                                                1,
                                                self.mega_atlas.bind_group(want_linear),
                                                &[],
                                            );
                                            cur_linear = Some(want_linear);
                                        }
                                        rpass.set_pipeline(&self.atlas_pipelines[pipe_idx]);
                                        rpass.draw(0..6, pr.clone());
                                        *draw_calls += 1;
                                        *sprite_draw_calls += 1;
                                        pending_run = Some((*blend_bucket, range.clone()));
                                    }
                                    None => {
                                        pending_run = Some((*blend_bucket, range.clone()));
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((pb, pr)) = pending_run {
                    let force_nearest = (pb & BLEND_BUCKET_FORCE_NEAREST) != 0;
                    let pipe_idx = (pb & !BLEND_BUCKET_FORCE_NEAREST) as usize;
                    let want_linear = use_linear && !force_nearest;
                    if cur_linear != Some(want_linear) {
                        rpass.set_bind_group(1, self.mega_atlas.bind_group(want_linear), &[]);
                    }
                    rpass.set_pipeline(&self.atlas_pipelines[pipe_idx]);
                    rpass.draw(0..6, pr);
                    *draw_calls += 1;
                    *sprite_draw_calls += 1;
                }
                drop(rpass);
                self.record_render_pass();
                continue;
            }

            idx += 1;
            let pm = self.cached_plane_masters.get(&pid).cloned();
            let mut pm_alpha = pm.as_ref().map_or(1.0, |m| m.alpha);
            if pm_alpha <= 0.0 {
                // Even when a plane master is muted (`alpha == 0`), populate any live `*` sprite
                // render targets hosted on it (e.g. `makeHologram()`'s `*HoloScanline` overlay)
                // so consumers on visible planes still find their alpha mask populated.
                let has_pending_star = self.scratch_plane_items.get(&pid).is_some_and(|items| {
                    items.iter().any(|it| {
                        matches!(it, PlaneDrawItem::Group(g) if g.target.as_deref().is_some_and(|t| {
                            t.starts_with('*')
                                && mp.sprite_target_slots.contains_key(t)
                                && !mp.rendered_sprite_targets.contains(t)
                        }))
                    })
                });
                if has_pending_star {
                    if pending_composites.iter().any(|&(s, _, _)| s >= scratch_base) {
                        self.flush_pending_scene_composites(
                            device,
                            encoder,
                            scene_target_key,
                            scene_cleared,
                            &mut pending_composites,
                            draw_calls,
                        );
                    }
                    let plane_items = self
                        .scratch_plane_items
                        .get_mut(&pid)
                        .map(std::mem::take)
                        .unwrap_or_default();
                    let depth_base = scratch_base + 2;
                    let mut dummy_cleared = false;
                    for item in &plane_items {
                        if let PlaneDrawItem::Group(group) = item {
                            if group.target.as_deref().is_some_and(|t| {
                                t.starts_with('*')
                                    && mp.sprite_target_slots.contains_key(t)
                                    && !mp.rendered_sprite_targets.contains(t)
                            }) {
                                self.submit_long_frame(
                                    device,
                                    queue,
                                    encoder,
                                    *post_slot_cursor,
                                    *color_slot_cursor,
                                );
                                self.execute_group_item(
                                    device,
                                    queue,
                                    encoder,
                                    assets,
                                    group,
                                    depth_base,
                                    &mut dummy_cleared,
                                    0,
                                    scratch_base,
                                    depth_cap,
                                    logical_size,
                                    use_linear,
                                    mp,
                                    post_slot_cursor,
                                    color_slot_cursor,
                                    draw_calls,
                                    sprite_draw_calls,
                                );
                            }
                        }
                    }
                    self.scratch_plane_items.insert(pid, plane_items);
                }
                continue;
            }
            let replay = mp.referenced_targets.contains(&pid) && !mp.evaluated.insert(pid);
            let (plane_cur, pm_alpha) = if replay {
                let Some(&slot) = mp.rendered_nonempty.get(&pid) else {
                    continue;
                };
                (slot, 1.)
            } else if mp.inlined_planes.contains_key(&pid) {
                continue;
            } else if let Some(&root_pid) = mp.identity_aliases.get(&pid) {
                if let Some(&slot) = mp.rendered_nonempty.get(&root_pid) {
                    mp.rendered_nonempty.insert(pid, slot);
                    if let Some(rt) = pm
                        .as_ref()
                        .and_then(|m| m.render_target.as_ref())
                        .filter(|name| mp.sprite_target_names.contains(*name))
                    {
                        mp.named_target_slots.insert(rt.clone(), slot);
                        mp.named_target_origins.insert(rt.clone(), [0.0, 0.0]);
                        mp.named_target_pivots.remove(rt);
                    }
                }
                continue;
            } else {
                let plane_items = self
                    .scratch_plane_items
                    .get_mut(&pid)
                    .map(std::mem::take)
                    .unwrap_or_default();
                if plane_items.is_empty() {
                    continue;
                }

                // Fast-cull check: if a plane has a non-inverse `alpha` filter referencing an unrendered
                // `render_source` (and no `icon=` mask), skip rendering the plane completely!
                let mut masked_empty = false;
                if let Some(master) = &pm {
                    for f in &master.filters {
                        if f.filter_type.as_deref() == Some("alpha") && f.icon.is_none() {
                            if let Some(rs) = f.render_source.as_deref() {
                                let inverse = (f.flags.unwrap_or(0) & 1) != 0;
                                let resolved = resolve_named_target_slot(mp, rs);
                                if resolved.is_none() && !inverse {
                                    masked_empty = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if masked_empty {
                    self.scratch_plane_items.insert(pid, plane_items);
                    continue;
                }

                let is_active_game_plate = want_world_fx && active_game_plate == Some(pid);
                let ded_slot = mp.target_slot_map.get(&pid).copied();
                let has_post = pm.as_ref().is_some_and(|m| {
                    plane_has_active_filters(&m.filters, reduce_plane_filters)
                        || m.transform.is_some()
                        || m.color.is_some()
                });

                // Expand any single-consumer `*` planes inlined into `pid` into reusable scratch
                // storage so their sprites/relays merge directly into `pid`'s RenderPass!
                let has_inlined_inputs = mp.inlined_planes.values().any(|&dst| dst == pid);
                let mut expanded_opt: Option<Vec<PlaneDrawItem>> = None;
                if has_inlined_inputs {
                    fn expand_items_rec(
                        src: &[PlaneDrawItem],
                        host_pid: i32,
                        plane_items_map: &HashMap<i32, Vec<PlaneDrawItem>>,
                        target_to_plane: &HashMap<String, i32>,
                        inlined_planes: &HashMap<i32, i32>,
                        depth: u8,
                        out: &mut Vec<PlaneDrawItem>,
                    ) {
                        for item in src {
                            if depth < 16 {
                                if let PlaneDrawItem::Relay { source_target, .. } = item {
                                    if let Some(&sp) = target_to_plane.get(source_target) {
                                        if inlined_planes.get(&sp) == Some(&host_pid) {
                                            if let Some(sub_items) = plane_items_map.get(&sp) {
                                                expand_items_rec(
                                                    sub_items,
                                                    sp,
                                                    plane_items_map,
                                                    target_to_plane,
                                                    inlined_planes,
                                                    depth + 1,
                                                    out,
                                                );
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                            push_coalesced_plane_item(out, item.clone());
                        }
                    }
                    let mut buf = std::mem::take(&mut mp.expanded_items);
                    buf.clear();
                    expand_items_rec(
                        &plane_items,
                        pid,
                        &self.scratch_plane_items,
                        &mp.target_to_plane,
                        &mp.inlined_planes,
                        0,
                        &mut buf,
                    );
                    expanded_opt = Some(buf);
                }
                let exec_items: &[PlaneDrawItem] =
                    expanded_opt.as_deref().unwrap_or(plane_items.as_slice());

                // Direct-to-scene fast paths for final non-referenced, non-post visible planes:
                // 1) Pure direct fullscreen relays -> append to `pending_composites` batch.
                // 2) Mixed Sprites + Relays (e.g. root plane with inlined `*HUD`/`*Ghost`!) ->
                //    render straight onto `scene_target_key` in 1 RenderPass without a scratch target!
                let can_direct_scene = ded_slot.is_none()
                    && !mp.referenced_targets.contains(&pid)
                    && !is_active_game_plate
                    && !has_post
                    && pm_alpha >= 0.999
                    && pm.as_ref().map_or(0, |m| m.blend_mode) <= 1
                    && !(lighting_plane_id == Some(pid) && settings.smooth_lighting)
                    && !(specular_plane_id == Some(pid) && settings.smooth_lighting);
                let scene_still_empty = !*scene_cleared && pending_composites.is_empty();
                let direct_relays_to_scene = can_direct_scene
                    && exec_items.iter().all(|it| {
                        if let PlaneDrawItem::Relay {
                            source_target,
                            blend,
                            composed_cm: None,
                            offset_xy,
                            transform: None,
                            is_fullscreen: true,
                            ..
                        } = it
                        {
                            let src_origin = mp
                                .named_target_origins
                                .get(source_target)
                                .copied()
                                .unwrap_or([0.0, 0.0]);
                            (scene_still_empty || *blend <= 1)
                                && (offset_xy[0] - src_origin[0]).abs() < 0.01
                                && (offset_xy[1] - src_origin[1]).abs() < 0.01
                        } else {
                            false
                        }
                    });
                if direct_relays_to_scene {
                    for item in exec_items {
                        if let PlaneDrawItem::Relay {
                            source_target,
                            blend,
                            alpha,
                            ..
                        } = item
                        {
                            if *alpha <= 0.0 {
                                continue;
                            }
                            let Some(src_slot) = resolve_named_target_slot(mp, source_target)
                            else {
                                continue;
                            };
                            let pipe_idx = blend_mode_pipeline_index(*blend) as usize;
                            let offset = self.stage_post_slot(
                                device,
                                queue,
                                post_slot_cursor,
                                PostUniformRaw {
                                    logical_size,
                                    offset_xy: [0.0, 0.0],
                                    p0: [COMPOSITE_MODE_DIRECT_COPY, *alpha, 0.0, 0.0],
                                    p1: [0.0; 4],
                                    color: [1.0; 4],
                                },
                            );
                            pending_composites.push((src_slot, pipe_idx, offset));
                        }
                    }
                    if let Some(buf) = expanded_opt {
                        mp.expanded_items = buf;
                    }
                    self.scratch_plane_items.insert(pid, plane_items);
                    continue;
                }
                let direct_mixed_to_scene = can_direct_scene
                    && exec_items.iter().all(|it| match it {
                        PlaneDrawItem::Group(_) => false,
                        PlaneDrawItem::Sprites { blend_bucket, .. } => {
                            scene_still_empty
                                || (*blend_bucket & !BLEND_BUCKET_FORCE_NEAREST) == 0
                        }
                        PlaneDrawItem::Relay { blend, .. } => scene_still_empty || *blend <= 1,
                    });
                if direct_mixed_to_scene {
                    self.flush_pending_scene_composites(
                        device,
                        encoder,
                        scene_target_key,
                        scene_cleared,
                        &mut pending_composites,
                        draw_calls,
                    );
                    self.execute_plane_items_into_target(
                        device,
                        queue,
                        encoder,
                        assets,
                        exec_items,
                        scene_target_key,
                        scene_cleared,
                        0,
                        scratch_base,
                        depth_cap,
                        logical_size,
                        use_linear,
                        None,
                        mp,
                        post_slot_cursor,
                        color_slot_cursor,
                        draw_calls,
                        sprite_draw_calls,
                    );
                    if let Some(buf) = expanded_opt {
                        mp.expanded_items = buf;
                    }
                    self.scratch_plane_items.insert(pid, plane_items);
                    continue;
                }

                // Flush batched scene composites before evaluating any plane that could overwrite
                // a queued scratch slot (`>= scratch_base`) or recycled dedicated slot (`ded_slot`).
                if pending_composites
                    .iter()
                    .any(|&(s, _, _)| s >= scratch_base || Some(s) == ded_slot)
                {
                    self.flush_pending_scene_composites(
                        device,
                        encoder,
                        scene_target_key,
                        scene_cleared,
                        &mut pending_composites,
                        draw_calls,
                    );
                }
                let direct_to_ded = ded_slot.is_some()
                    && pm_alpha >= 0.999
                    && !(lighting_plane_id == Some(pid) && settings.smooth_lighting)
                    && !(specular_plane_id == Some(pid) && settings.smooth_lighting)
                    && !has_post
                    && !(is_active_game_plate
                        && (gi_enabled || has_fog || settings.post_enabled()));

                let depth_base = scratch_base + 2;
                let initial_slot = if direct_to_ded {
                    ded_slot.unwrap()
                } else {
                    depth_base
                };

                let rendered = self.execute_plane_items(
                    device,
                    queue,
                    encoder,
                    assets,
                    exec_items,
                    initial_slot,
                    0,
                    scratch_base,
                    depth_cap,
                    logical_size,
                    use_linear,
                    None,
                    mp,
                    post_slot_cursor,
                    color_slot_cursor,
                    draw_calls,
                    sprite_draw_calls,
                );
                if let Some(buf) = expanded_opt {
                    mp.expanded_items = buf;
                }
                // Put items back into scratch map to preserve Vec allocations across frames.
                self.scratch_plane_items.insert(pid, plane_items);

                if !rendered {
                    continue;
                }

                let mut plane_cur = initial_slot;
                let is_lighting_plane =
                    lighting_plane_id == Some(pid) && settings.smooth_lighting;
                let is_smooth_specular =
                    specular_plane_id == Some(pid) && settings.smooth_lighting;
                if is_lighting_plane || is_smooth_specular {
                    let src = BgTexKey::PlaneTarget(initial_slot);
                    let mut u = PostUniformRaw {
                        logical_size,
                        offset_xy: [0.; 2],
                        p0: [COMPOSITE_MODE_DIRECT_COPY, 1., 0., 0.],
                        p1: [0.; 4],
                        color: [1.; 4],
                    };
                    // Legacy GPU peak extraction needs the original unsmoothed
                    // light field only when smooth_lighting overwrites it; otherwise
                    // GI reuses `ded_slot` directly with zero extra fullscreen copy.
                    if is_lighting_plane && gi_enabled && settings.smooth_lighting {
                        let raw = scratch_base + 2 + (depth_cap + 1) * 3;
                        let pipe = self.composite_pipeline.clone();
                        self.draw_fx(
                            device,
                            queue,
                            encoder,
                            &pipe,
                            src,
                            src,
                            BgTexKey::PlaneTarget(raw),
                            u,
                            false,
                            post_slot_cursor,
                            draw_calls,
                        );
                        mark_slot_full_dirty(&mut mp.slot_dirty_rect, raw);
                        mp.raw_light = Some(raw);
                    }
                    if settings.smooth_lighting {
                        let walls = self.cached_fog_grid.is_some();
                        if walls {
                            self.sync_fog_texture(device, queue);
                        }
                        u.p0[0] = u8::from(walls) as f32;
                        u.offset_xy = self
                            .raster_motion(camera.camera_offset_at(now_ms, self.anim.world_time()))
                            .camera;
                        let dst = depth_base + 1;
                        let pipe = self.world_pipe(device, "fs_smooth_light");
                        self.draw_fx(
                            device,
                            queue,
                            encoder,
                            &pipe,
                            src,
                            if walls { BgTexKey::Fog } else { src },
                            BgTexKey::PlaneTarget(dst),
                            u,
                            true,
                            post_slot_cursor,
                            draw_calls,
                        );
                        mark_slot_full_dirty(&mut mp.slot_dirty_rect, dst);
                        plane_cur = dst;
                    }
                }
                if let Some(master) = &pm {
                    let plane_cm = master.color.map(|m| ColorMatrixGpu::from_byond_matrix(&m));
                    if plane_has_active_filters(&master.filters, reduce_plane_filters)
                        || plane_cm.is_some()
                    {
                        let filter_final_ded = ded_slot.filter(|&ds| {
                            ds != plane_cur
                                && master.transform.is_none()
                                && pm_alpha >= 0.999
                                && !(is_active_game_plate
                                    && (gi_enabled || has_fog || settings.post_enabled()))
                                && !master.filters.iter().any(|f| {
                                    f.render_source
                                        .as_deref()
                                        .and_then(|rs| resolve_named_target_slot(mp, rs))
                                        == Some(ds)
                                })
                        });
                        let Some(filtered_slot) = self.execute_filter_chain(
                            device,
                            queue,
                            encoder,
                            assets,
                            plane_cur,
                            depth_base,
                            scratch_base,
                            &master.filters,
                            plane_cm,
                            true,
                            reduce_plane_filters,
                            None,
                            ScissorMode::Full,
                            filter_final_ded,
                            logical_size,
                            mp,
                            post_slot_cursor,
                            color_slot_cursor,
                            draw_calls,
                        ) else {
                            continue;
                        };
                        plane_cur = filtered_slot;
                    }
                }

                if let Some(master) = pm.as_ref().filter(|m| m.transform.is_some()) {
                    let tr_final_ded = ded_slot.filter(|&ds| {
                        ds != plane_cur
                            && !(is_active_game_plate
                                && (gi_enabled || has_fog || settings.post_enabled()))
                    });
                    let dst = tr_final_ded.unwrap_or_else(|| {
                        if plane_cur == depth_base {
                            depth_base + 1
                        } else {
                            depth_base
                        }
                    });
                    // BYOND smooths plane transforms even when scene AA is off.
                    // PIXEL_SCALE explicitly requests nearest-neighbor sampling.
                    let smooth = !master.pixel_scale;
                    let u = build_transformed_relay_uniform_aa(
                        logical_size,
                        [0.; 2],
                        logical_size.map(|v| v * 0.5),
                        master.transform,
                        pm_alpha,
                        use_linear && smooth,
                    );
                    self.ensure_transformed_relay_pipeline(device, 0);
                    let pipe = self.transformed_relay_pipelines[0]
                        .as_ref()
                        .unwrap()
                        .clone();
                    let key = BgTexKey::PlaneTarget(plane_cur);
                    self.draw_fx(
                        device,
                        queue,
                        encoder,
                        &pipe,
                        key,
                        key,
                        BgTexKey::PlaneTarget(dst),
                        u,
                        smooth,
                        post_slot_cursor,
                        draw_calls,
                    );
                    mark_slot_full_dirty(&mut mp.slot_dirty_rect, dst);
                    plane_cur = dst;
                    pm_alpha = 1.;
                }

                // World-only Radiance Cascades 2D GI & GPU 2D DDA Fog-of-War on tg's `*Game rendering plate`:
                // Runs strictly BEFORE the game plate is snapshotted and relayed beneath HUD / screen planes!
                if is_active_game_plate && (gi_enabled || has_fog || settings.post_enabled()) {
                    let will_post = settings.post_enabled();
                    let will_fog = has_fog && self.cached_fog_grid.is_some();
                    if gi_enabled {
                        let rc_t0 = Instant::now();
                        let grid = self.radiance_grid(view, camera, extras, now_ms, settings);
                        let alt_slot = if !will_post && !will_fog && pm_alpha >= 0.999 {
                            ded_slot
                                .filter(|&ds| ds != plane_cur)
                                .unwrap_or_else(|| {
                                    if plane_cur == depth_base {
                                        depth_base + 1
                                    } else {
                                        depth_base
                                    }
                                })
                        } else if plane_cur == depth_base {
                            depth_base + 1
                        } else {
                            depth_base
                        };
                        let lighting_slot = mp.raw_light.or_else(|| {
                            lighting_plane_id.and_then(|lp| mp.rendered_nonempty.get(&lp).copied())
                        });
                        let emissive_slot =
                            emissive_plane_id.and_then(|ep| mp.rendered_nonempty.get(&ep).copied());
                        let src_view = &self.plane_targets[plane_cur].view;
                        let dst_view = &self.plane_targets[alt_slot].view;
                        let lighting_view = lighting_slot.map(|s| &self.plane_targets[s].view);
                        let emissive_view = emissive_slot.map(|s| &self.plane_targets[s].view);
                        let shader = &self.shader_module;
                        let rc_pass = self.radiance_cascades.get_or_insert_with(|| {
                            RadianceCascadesPass::new(device, shader, TARGET_FORMAT)
                        });
                        let (reused, rc_passes) = rc_pass.execute_with_scene_counted(
                            device,
                            queue,
                            encoder,
                            &grid,
                            src_view,
                            dst_view,
                            lighting_view,
                            emissive_view,
                            true,
                            logical_size,
                            settings.gi_intensity,
                        );
                        self.reuse_static_gi = reused;
                        self.record_passes(rc_passes);
                        self.rc_grid.cached = Some(grid);
                        mark_slot_full_dirty(&mut mp.slot_dirty_rect, alt_slot);
                        plane_cur = alt_slot;
                        *draw_calls += 1;
                        *rc_encode_ms = rc_t0.elapsed().as_secs_f32() * 1000.0;
                        *world_fx_applied = true;
                    }
                    if will_post {
                        let dst = if !will_fog && pm_alpha >= 0.999 {
                            ded_slot
                                .filter(|&ds| ds != plane_cur)
                                .unwrap_or_else(|| {
                                    if plane_cur == depth_base {
                                        depth_base + 1
                                    } else {
                                        depth_base
                                    }
                                })
                        } else if plane_cur == depth_base {
                            depth_base + 1
                        } else {
                            depth_base
                        };
                        self.world_post(
                            device,
                            queue,
                            encoder,
                            settings,
                            logical_size,
                            BgTexKey::PlaneTarget(plane_cur),
                            emissive_plane_id.and_then(|p| mp.rendered_nonempty.get(&p).copied()),
                            BgTexKey::PlaneTarget(dst),
                            post_slot_cursor,
                            draw_calls,
                        );
                        mark_slot_full_dirty(&mut mp.slot_dirty_rect, dst);
                        plane_cur = dst;
                        *world_fx_applied = true;
                    }
                    if will_fog {
                        let eye_tile = camera.eye_grid_pos(now_ms);
                        let q_cam = self
                            .raster_motion(camera.camera_offset_at(now_ms, self.anim.world_time()))
                            .camera;
                        let alt_slot = if pm_alpha >= 0.999 {
                            ded_slot
                                .filter(|&ds| ds != plane_cur)
                                .unwrap_or_else(|| {
                                    if plane_cur == depth_base {
                                        depth_base + 1
                                    } else {
                                        depth_base
                                    }
                                })
                        } else if plane_cur == depth_base {
                            depth_base + 1
                        } else {
                            depth_base
                        };
                        if self.encode_two_pass_fog(
                            device,
                            queue,
                            encoder,
                            BgTexKey::PlaneTarget(plane_cur),
                            BgTexKey::PlaneTarget(alt_slot),
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            logical_size,
                            q_cam,
                            eye_tile,
                            post_slot_cursor,
                            draw_calls,
                        ) {
                            mark_slot_full_dirty(&mut mp.slot_dirty_rect, alt_slot);
                            plane_cur = alt_slot;
                            *fog_active = true;
                            *world_fx_applied = true;
                        }
                    }
                }

                // Snapshot into `ded_slot` if this plane is referenced as a `render_target`.
                if let Some(ds) = ded_slot {
                    if plane_cur != ds {
                        let offset = self.stage_post_slot(
                            device,
                            queue,
                            post_slot_cursor,
                            PostUniformRaw {
                                logical_size,
                                offset_xy: [0.0, 0.0],
                                p0: [COMPOSITE_MODE_DIRECT_COPY, pm_alpha, 0.0, 0.0],
                                p1: [0.0; 4],
                                color: [1.0; 4],
                            },
                        );
                        let src_key = BgTexKey::PlaneTarget(plane_cur);
                        self.ensure_post_bg(device, src_key, src_key);
                        let bg = &self.cached_post_bgs[&(src_key, src_key)];
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_ss13_target_snapshot"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.plane_targets[ds].view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(&self.composite_pipeline);
                        rpass.set_bind_group(0, bg, &[offset]);
                        rpass.draw(0..4, 0..1);
                        drop(rpass);
                        *draw_calls += 1;
                        self.record_render_pass();
                        mark_slot_full_dirty(&mut mp.slot_dirty_rect, ds);
                    }
                    mp.rendered_nonempty.insert(pid, ds);
                    // Unambiguous plane names resolve via rendered_nonempty.
                    if let Some(rt) = pm
                        .as_ref()
                        .and_then(|m| m.render_target.as_ref())
                        .filter(|name| mp.sprite_target_names.contains(*name))
                    {
                        mp.named_target_slots.insert(rt.clone(), ds);
                        mp.named_target_origins.insert(rt.clone(), [0.0, 0.0]);
                        mp.named_target_pivots.remove(rt);
                    }
                }

                if mp.referenced_targets.contains(&pid) {
                    continue;
                }
                (plane_cur, pm_alpha)
            };
            // Queue visible non-star plane composite onto `scene_target_key` so consecutive
            // pre-evaluated / distinct-slot planes merge into a single hardware-ROP RenderPass.
            {
                let blend_mode = pm.as_ref().map_or(0, |m| m.blend_mode);
                let pipe_idx = blend_mode_pipeline_index(blend_mode) as usize;
                let offset = self.stage_post_slot(
                    device,
                    queue,
                    post_slot_cursor,
                    PostUniformRaw {
                        logical_size,
                        offset_xy: [0.0, 0.0],
                        p0: [COMPOSITE_MODE_DIRECT_COPY, pm_alpha, 0.0, 0.0],
                        p1: [0.0; 4],
                        color: [1.0; 4],
                    },
                );
                pending_composites.push((plane_cur, pipe_idx, offset));
            }
        }
        self.flush_pending_scene_composites(
            device,
            encoder,
            scene_target_key,
            scene_cleared,
            &mut pending_composites,
            draw_calls,
        );
        mp.pending_scene_composites = pending_composites;
    }

    /// Recursively execute `PlaneDrawItem`s (`Sprites`, positioned/transformed `Relay`s, and nested
    /// `KEEP_TOGETHER`/filtered/targeted `Group`s) into `dst_slot`. Returns `true` if anything drew.
    #[allow(clippy::too_many_arguments)]
    fn execute_plane_items(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        assets: &AssetManager,
        items: &[PlaneDrawItem],
        dst_slot: usize,
        depth: usize,
        scratch_base: usize,
        depth_cap: usize,
        logical_size: [f32; 2],
        use_linear: bool,
        scissor: Option<[u32; 4]>,
        mp: &mut MultiPlaneScratch,
        post_slot_cursor: &mut usize,
        color_slot_cursor: &mut usize,
        draw_calls: &mut usize,
        sprite_draw_calls: &mut usize,
    ) -> bool {
        let mut dst_cleared = false;
        self.execute_plane_items_into(
            device,
            queue,
            encoder,
            assets,
            items,
            dst_slot,
            &mut dst_cleared,
            depth,
            scratch_base,
            depth_cap,
            logical_size,
            use_linear,
            scissor,
            mp,
            post_slot_cursor,
            color_slot_cursor,
            draw_calls,
            sprite_draw_calls,
        );
        dst_cleared
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_plane_items_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        assets: &AssetManager,
        items: &[PlaneDrawItem],
        dst_slot: usize,
        dst_cleared_in: &mut bool,
        depth: usize,
        scratch_base: usize,
        depth_cap: usize,
        logical_size: [f32; 2],
        use_linear: bool,
        scissor: Option<[u32; 4]>,
        mp: &mut MultiPlaneScratch,
        post_slot_cursor: &mut usize,
        color_slot_cursor: &mut usize,
        draw_calls: &mut usize,
        sprite_draw_calls: &mut usize,
    ) {
        self.execute_plane_items_into_target(
            device,
            queue,
            encoder,
            assets,
            items,
            BgTexKey::PlaneTarget(dst_slot),
            dst_cleared_in,
            depth,
            scratch_base,
            depth_cap,
            logical_size,
            use_linear,
            scissor,
            mp,
            post_slot_cursor,
            color_slot_cursor,
            draw_calls,
            sprite_draw_calls,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_plane_items_into_target(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        assets: &AssetManager,
        items: &[PlaneDrawItem],
        dst_key: BgTexKey,
        dst_cleared_in: &mut bool,
        depth: usize,
        scratch_base: usize,
        depth_cap: usize,
        logical_size: [f32; 2],
        use_linear: bool,
        scissor: Option<[u32; 4]>,
        mp: &mut MultiPlaneScratch,
        post_slot_cursor: &mut usize,
        color_slot_cursor: &mut usize,
        draw_calls: &mut usize,
        sprite_draw_calls: &mut usize,
    ) {
        let mut dst_cleared = *dst_cleared_in;
        let dst_slot_opt = match dst_key {
            BgTexKey::PlaneTarget(s) => Some(s),
            _ => None,
        };
        let depth_base = scratch_base + 2;
        let relay_cm_slot = depth_base + depth.min(depth_cap) * 3 + 2;

        // Pass 0: Pre-render `*`-star sprite target producers on this plane (e.g. `GLOB.starlight_objects[1]`
        // on `LIGHTING_PLANE` with `screen = true`, producing `*space_overlay_target0`) BEFORE same-plane
        // consumers (`GLOB.starlight_overlays[1]` with `screen = false`) read from them. Eliminates
        // same-plane read-before-write & previous-frame slot-churn flicker during smooth-camera glides.
        if let Some(dst_slot) = dst_slot_opt {
            for item in items {
                if let PlaneDrawItem::Group(group) = item {
                    if group
                        .target
                        .as_deref()
                        .is_some_and(|t| t.starts_with('*') && !mp.rendered_sprite_targets.contains(t))
                    {
                        self.submit_long_frame(
                            device,
                            queue,
                            encoder,
                            *post_slot_cursor,
                            *color_slot_cursor,
                        );
                        self.execute_group_item(
                            device,
                            queue,
                            encoder,
                            assets,
                            group,
                            dst_slot,
                            &mut dst_cleared,
                            depth,
                            scratch_base,
                            depth_cap,
                            logical_size,
                            use_linear,
                            mp,
                            post_slot_cursor,
                            color_slot_cursor,
                            draw_calls,
                            sprite_draw_calls,
                        );
                    }
                }
            }
        }

        let out_w = self.output_target.width.max(1);
        let out_h = self.output_target.height.max(1);
        let item_count = items.len();
        let mut i = 0usize;

        let can_merge_item = |item: &PlaneDrawItem, mp: &MultiPlaneScratch| -> bool {
            match item {
                PlaneDrawItem::Sprites { .. }
                | PlaneDrawItem::Relay {
                    composed_cm: None, ..
                } => true,
                PlaneDrawItem::Relay {
                    source_target,
                    composed_cm: Some(run),
                    offset_xy,
                    transform: None,
                    is_fullscreen: true,
                    ..
                } if run.as_slice().len() == 1 => {
                    let Some(src_slot) = resolve_named_target_slot(mp, source_target) else {
                        return true; // dead relay: skip cleanly inside merged scan
                    };
                    if BgTexKey::PlaneTarget(src_slot) == dst_key {
                        return false;
                    }
                    let src_origin = mp
                        .named_target_origins
                        .get(source_target)
                        .copied()
                        .unwrap_or([0.0, 0.0]);
                    (offset_xy[0] - src_origin[0]).abs() < 0.01
                        && (offset_xy[1] - src_origin[1]).abs() < 0.01
                }
                _ => false,
            }
        };

        while i < item_count {
            self.submit_long_frame(
                device,
                queue,
                encoder,
                *post_slot_cursor,
                *color_slot_cursor,
            );
            if can_merge_item(&items[i], mp) {
                // Merge consecutive `Sprites`, direct (`composed_cm: None`) `Relay`s, AND
                // single-matrix direct-fullscreen `Relay`s targeting `dst_key` into ONE RenderPass!
                let start = i;
                let mut has_direct_relay = false;
                let mut has_sprite = false;
                while i < item_count && can_merge_item(&items[i], mp) {
                    match &items[i] {
                        PlaneDrawItem::Sprites { .. } => has_sprite = true,
                        PlaneDrawItem::Relay { .. } => has_direct_relay = true,
                        PlaneDrawItem::Group(_) => unreachable!(),
                    }
                    i += 1;
                }

                // Pre-stage uniforms, pipelines, and bind groups for any direct/cm relays in this run.
                let mut prepared_relays: Vec<(usize, PreparedDirectRelay)> = Vec::new();
                if has_direct_relay {
                    for (rel_idx, item) in items[start..i].iter().enumerate() {
                        let PlaneDrawItem::Relay {
                            source_target,
                            blend,
                            alpha,
                            composed_cm,
                            offset_xy,
                            pivot,
                            transform,
                            is_fullscreen,
                        } = item
                        else {
                            continue;
                        };
                        if *alpha <= 0.0 {
                            continue;
                        }
                        let Some(src_slot) = resolve_named_target_slot(mp, source_target) else {
                            continue;
                        };
                        let src_key = BgTexKey::PlaneTarget(src_slot);
                        let pipe_idx = blend_mode_pipeline_index(*blend) as usize;
                        if let Some(run) = composed_cm {
                            let cm_off = self.stage_plane_color_slot_alpha(
                                device,
                                queue,
                                color_slot_cursor,
                                run.as_slice()[0],
                                false,
                                false,
                                *alpha,
                            );
                            self.ensure_plane_color_blend_pipeline(device, pipe_idx);
                            prepared_relays.push((
                                start + rel_idx,
                                PreparedDirectRelay {
                                    kind: PreparedRelayKind::PlaneColor,
                                    pipe_idx,
                                    src_key,
                                    uniform_offset: cm_off,
                                },
                            ));
                            continue;
                        }
                        let src_origin = mp
                            .named_target_origins
                            .get(source_target)
                            .copied()
                            .unwrap_or([0.0, 0.0]);
                        let delta = [offset_xy[0] - src_origin[0], offset_xy[1] - src_origin[1]];
                        let direct_fullscreen = *is_fullscreen
                            && delta[0].abs() < 0.01
                            && delta[1].abs() < 0.01
                            && transform.is_none();
                        let (uniform_offset, kind) = if direct_fullscreen {
                            let offset = self.stage_post_slot(
                                device,
                                queue,
                                post_slot_cursor,
                                PostUniformRaw {
                                    logical_size,
                                    offset_xy: [0.0, 0.0],
                                    p0: [COMPOSITE_MODE_DIRECT_COPY, *alpha, 0.0, 0.0],
                                    p1: [0.0; 4],
                                    color: [1.0; 4],
                                },
                            );
                            (offset, PreparedRelayKind::DirectFullscreen)
                        } else {
                            let eff_pivot = mp
                                .named_target_pivots
                                .get(source_target)
                                .copied()
                                .unwrap_or(*pivot);
                            let u = build_transformed_relay_uniform_aa(
                                logical_size,
                                delta,
                                eff_pivot,
                                *transform,
                                *alpha,
                                use_linear,
                            );
                            let offset = self.stage_post_slot(device, queue, post_slot_cursor, u);
                            self.ensure_transformed_relay_pipeline(device, pipe_idx);
                            (
                                offset,
                                PreparedRelayKind::Transformed {
                                    use_linear_bg: use_linear,
                                },
                            )
                        };
                        prepared_relays.push((
                            start + rel_idx,
                            PreparedDirectRelay {
                                kind,
                                pipe_idx,
                                src_key,
                                uniform_offset,
                            },
                        ));
                    }
                }

                if !has_sprite && prepared_relays.is_empty() {
                    continue;
                }

                // Populate BindGroups strictly AFTER all `stage_*_slot` calls in this batch so a
                // mid-batch `post_buf` / `plane_color_buf` grow can never evict an earlier BG.
                for (_, rel) in &prepared_relays {
                    match rel.kind {
                        PreparedRelayKind::DirectFullscreen => {
                            self.ensure_post_bg(device, rel.src_key, rel.src_key);
                        }
                        PreparedRelayKind::Transformed { use_linear_bg } => {
                            if use_linear_bg {
                                self.ensure_post_bg_linear(device, rel.src_key, rel.src_key);
                            } else {
                                self.ensure_post_bg(device, rel.src_key, rel.src_key);
                            }
                        }
                        PreparedRelayKind::PlaneColor => {
                            self.ensure_plane_color_bg(device, rel.src_key);
                        }
                    }
                }

                let eff_scissor = if prepared_relays.is_empty() {
                    scissor
                } else {
                    None
                };
                let (load_op, clear_plan) = if let Some(dst_slot) = dst_slot_opt {
                    if dst_cleared {
                        expand_slot_dirty(&mut mp.slot_dirty_rect, dst_slot, eff_scissor);
                        (wgpu::LoadOp::Load, ClearPlan::NoOp)
                    } else {
                        dst_cleared = true;
                        prepare_slot_clear(
                            &mut mp.slot_dirty_rect,
                            dst_slot,
                            eff_scissor,
                            out_w,
                            out_h,
                        )
                    }
                } else if dst_cleared {
                    (wgpu::LoadOp::Load, ClearPlan::NoOp)
                } else {
                    dst_cleared = true;
                    (wgpu::LoadOp::Clear(wgpu::Color::BLACK), ClearPlan::HardwareClear)
                };
                let clear_pipe = clear_plan
                    .needs_pipe()
                    .then(|| self.ensure_clear_transparent_pipeline(device));

                let dst_view = self.resolve_bg_tex_view(dst_key);
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dmrun_ss13_plane_sprites"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: dst_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                let did_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                if let Some([sx, sy, sw, sh]) = eff_scissor {
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                } else if did_clear {
                    rpass.set_scissor_rect(0, 0, out_w, out_h);
                }

                let mut atlas_bg_bound = false;
                let mut cur_linear: Option<bool> = None;
                let mut cur_pipe_idx: Option<usize> = None;
                let mut relay_cursor = 0usize;
                for (offset_idx, item) in items[start..i].iter().enumerate() {
                    let abs_idx = start + offset_idx;
                    match item {
                        PlaneDrawItem::Sprites {
                            blend_bucket,
                            range,
                        } => {
                            if !atlas_bg_bound {
                                rpass.set_bind_group(0, &self.atlas_scene_bg, &[]);
                                atlas_bg_bound = true;
                            }
                            let force_nearest = (*blend_bucket & BLEND_BUCKET_FORCE_NEAREST) != 0;
                            let pipe_idx = (*blend_bucket & !BLEND_BUCKET_FORCE_NEAREST) as usize;
                            let want_linear = use_linear && !force_nearest;
                            if cur_linear != Some(want_linear) {
                                rpass.set_bind_group(
                                    1,
                                    self.mega_atlas.bind_group(want_linear),
                                    &[],
                                );
                                cur_linear = Some(want_linear);
                            }
                            if cur_pipe_idx != Some(pipe_idx) {
                                rpass.set_pipeline(&self.atlas_pipelines[pipe_idx]);
                                cur_pipe_idx = Some(pipe_idx);
                            }
                            rpass.draw(0..6, range.clone());
                            *draw_calls += 1;
                            *sprite_draw_calls += 1;
                        }
                        PlaneDrawItem::Relay { .. } => {
                            if let Some((_, rel)) = prepared_relays
                                .get(relay_cursor)
                                .filter(|(idx, _)| *idx == abs_idx)
                            {
                                relay_cursor += 1;
                                atlas_bg_bound = false;
                                cur_linear = None;
                                cur_pipe_idx = None;
                                match rel.kind {
                                    PreparedRelayKind::DirectFullscreen => {
                                        let bg = &self.cached_post_bgs[&(rel.src_key, rel.src_key)];
                                        rpass.set_pipeline(
                                            &self.plane_composite_pipelines[rel.pipe_idx],
                                        );
                                        rpass.set_bind_group(0, bg, &[rel.uniform_offset]);
                                    }
                                    PreparedRelayKind::Transformed { use_linear_bg } => {
                                        let bg = if use_linear_bg {
                                            &self.cached_post_linear_bgs
                                                [&(rel.src_key, rel.src_key)]
                                        } else {
                                            &self.cached_post_bgs[&(rel.src_key, rel.src_key)]
                                        };
                                        rpass.set_pipeline(
                                            self.transformed_relay_pipelines[rel.pipe_idx]
                                                .as_ref()
                                                .expect("transformed_relay_pipeline ensured"),
                                        );
                                        rpass.set_bind_group(0, bg, &[rel.uniform_offset]);
                                    }
                                    PreparedRelayKind::PlaneColor => {
                                        let bg = &self.cached_plane_color_bgs[&rel.src_key];
                                        rpass.set_pipeline(
                                            self.plane_color_blend_pipelines[rel.pipe_idx]
                                                .as_ref()
                                                .expect("plane_color_blend_pipeline ensured"),
                                        );
                                        rpass.set_bind_group(0, bg, &[rel.uniform_offset]);
                                    }
                                }
                                rpass.draw(0..4, 0..1);
                                *draw_calls += 1;
                            }
                        }
                        PlaneDrawItem::Group(_) => unreachable!(),
                    }
                }
                drop(rpass);
                self.record_render_pass();
                continue;
            }
            match &items[i] {
                PlaneDrawItem::Sprites { .. }
                | PlaneDrawItem::Relay {
                    composed_cm: None, ..
                } => unreachable!(),
                PlaneDrawItem::Relay {
                    source_target,
                    blend,
                    alpha,
                    composed_cm: Some(run),
                    offset_xy,
                    pivot,
                    transform,
                    is_fullscreen,
                } => {
                    i += 1;
                    if *alpha <= 0.0 {
                        continue;
                    }
                    let Some(src_slot) = resolve_named_target_slot(mp, source_target) else {
                        continue;
                    };
                    let src_origin = mp
                        .named_target_origins
                        .get(source_target)
                        .copied()
                        .unwrap_or([0.0, 0.0]);

                    let delta = [offset_xy[0] - src_origin[0], offset_xy[1] - src_origin[1]];
                    let direct_fullscreen = *is_fullscreen
                        && delta[0].abs() < 0.01
                        && delta[1].abs() < 0.01
                        && transform.is_none();
                    let pipe_idx = blend_mode_pipeline_index(*blend) as usize;

                    let run_slice = run.as_slice();
                    let mut eff_src_slot = src_slot;
                    let mut wrote_directly = false;
                    for (idx, &cm_gpu) in run_slice.iter().enumerate() {
                        self.submit_long_frame(
                            device,
                            queue,
                            encoder,
                            *post_slot_cursor,
                            *color_slot_cursor,
                        );
                        let is_last = idx + 1 == run_slice.len();
                        let direct_last =
                            direct_fullscreen && is_last && BgTexKey::PlaneTarget(eff_src_slot) != dst_key;
                        if direct_last {
                            wrote_directly = true;
                            let cm_off = self.stage_plane_color_slot_alpha(
                                device,
                                queue,
                                color_slot_cursor,
                                cm_gpu,
                                idx != 0,
                                false,
                                *alpha,
                            );
                            let src_key = BgTexKey::PlaneTarget(eff_src_slot);
                            self.ensure_plane_color_bg(device, src_key);
                            let use_replace =
                                !dst_cleared && dst_slot_opt.is_some() && *alpha >= 0.999 && *blend <= 2;
                            if !use_replace {
                                self.ensure_plane_color_blend_pipeline(device, pipe_idx);
                            }
                            let load_op = if dst_cleared {
                                if let Some(ds) = dst_slot_opt {
                                    expand_slot_dirty(&mut mp.slot_dirty_rect, ds, None);
                                }
                                wgpu::LoadOp::Load
                            } else {
                                dst_cleared = true;
                                if let Some(ds) = dst_slot_opt {
                                    mark_slot_full_dirty(&mut mp.slot_dirty_rect, ds);
                                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                                } else {
                                    wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                                }
                            };
                            let dst_view = self.resolve_bg_tex_view(dst_key);
                            let cm_bg = &self.cached_plane_color_bgs[&src_key];
                            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("dmrun_ss13_relay_color_matrix_blend"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: dst_view,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: load_op,
                                        store: wgpu::StoreOp::Store,
                                    },
                                })],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                            });
                            if use_replace {
                                rpass.set_pipeline(&self.plane_color_pipeline);
                            } else {
                                rpass.set_pipeline(
                                    self.plane_color_blend_pipelines[pipe_idx]
                                        .as_ref()
                                        .expect("plane_color_blend_pipeline ensured"),
                                );
                            }
                            rpass.set_bind_group(0, cm_bg, &[cm_off]);
                            rpass.draw(0..4, 0..1);
                            drop(rpass);
                            *draw_calls += 1;
                            self.record_render_pass();
                            break;
                        }
                        let dst = if eff_src_slot == relay_cm_slot {
                            scratch_base
                        } else {
                            relay_cm_slot
                        };
                        let cm_off = self.stage_plane_color_slot(
                            device,
                            queue,
                            color_slot_cursor,
                            cm_gpu,
                            idx != 0,
                            !is_last,
                        );
                        let src_key = BgTexKey::PlaneTarget(eff_src_slot);
                        self.ensure_plane_color_bg(device, src_key);
                        let cm_bg = &self.cached_plane_color_bgs[&src_key];
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_ss13_relay_color_matrix"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.plane_targets[dst].view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(&self.plane_color_pipeline);
                        rpass.set_bind_group(0, cm_bg, &[cm_off]);
                        rpass.draw(0..4, 0..1);
                        drop(rpass);
                        *draw_calls += 1;
                        self.record_render_pass();
                        mark_slot_full_dirty(&mut mp.slot_dirty_rect, dst);
                        eff_src_slot = dst;
                    }
                    if wrote_directly {
                        continue;
                    }

                    let src_key = BgTexKey::PlaneTarget(eff_src_slot);
                    let load_op = if dst_cleared {
                        if let Some(ds) = dst_slot_opt {
                            expand_slot_dirty(&mut mp.slot_dirty_rect, ds, None);
                        }
                        wgpu::LoadOp::Load
                    } else {
                        dst_cleared = true;
                        if let Some(ds) = dst_slot_opt {
                            mark_slot_full_dirty(&mut mp.slot_dirty_rect, ds);
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                        } else {
                            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                        }
                    };

                    if direct_fullscreen {
                        let offset = self.stage_post_slot(
                            device,
                            queue,
                            post_slot_cursor,
                            PostUniformRaw {
                                logical_size,
                                offset_xy: [0.0, 0.0],
                                p0: [COMPOSITE_MODE_DIRECT_COPY, *alpha, 0.0, 0.0],
                                p1: [0.0; 4],
                                color: [1.0; 4],
                            },
                        );
                        self.ensure_post_bg(device, src_key, src_key);
                        let dst_view = self.resolve_bg_tex_view(dst_key);
                        let bg = &self.cached_post_bgs[&(src_key, src_key)];
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_ss13_relay_hw_composite"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: dst_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: load_op,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(&self.plane_composite_pipelines[pipe_idx]);
                        rpass.set_bind_group(0, bg, &[offset]);
                        rpass.draw(0..4, 0..1);
                        drop(rpass);
                        *draw_calls += 1;
                        self.record_render_pass();
                    } else {
                        let eff_pivot = mp
                            .named_target_pivots
                            .get(source_target)
                            .copied()
                            .unwrap_or(*pivot);
                        let u = build_transformed_relay_uniform_aa(
                            logical_size,
                            delta,
                            eff_pivot,
                            *transform,
                            *alpha,
                            use_linear,
                        );
                        let offset = self.stage_post_slot(device, queue, post_slot_cursor, u);
                        self.ensure_transformed_relay_pipeline(device, pipe_idx);
                        let bg = if use_linear {
                            self.ensure_post_bg_linear(device, src_key, src_key);
                            &self.cached_post_linear_bgs[&(src_key, src_key)]
                        } else {
                            self.ensure_post_bg(device, src_key, src_key);
                            &self.cached_post_bgs[&(src_key, src_key)]
                        };
                        let dst_view = self.resolve_bg_tex_view(dst_key);
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_ss13_relay_transformed_composite"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: dst_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: load_op,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(
                            self.transformed_relay_pipelines[pipe_idx]
                                .as_ref()
                                .expect("transformed_relay_pipeline ensured"),
                        );
                        rpass.set_bind_group(0, bg, &[offset]);
                        rpass.draw(0..4, 0..1);
                        drop(rpass);
                        *draw_calls += 1;
                        self.record_render_pass();
                    }
                }
                PlaneDrawItem::Group(group) => {
                    let Some(dst_slot) = dst_slot_opt else {
                        i += 1;
                        continue;
                    };
                    if group_is_batchable_filtered(group) {
                        let run_start = i;
                        i += 1;
                        while i < item_count {
                            if let PlaneDrawItem::Group(next_g) = &items[i] {
                                if group_is_batchable_filtered(next_g) {
                                    i += 1;
                                    continue;
                                }
                            }
                            break;
                        }
                        if i - run_start >= 2 {
                            let batches = partition_filtered_group_batches(
                                items,
                                run_start,
                                i,
                                &self.scratch_instances,
                                logical_size,
                                out_w,
                                out_h,
                                scissor,
                            );
                            for batch in batches {
                                self.submit_long_frame(
                                    device,
                                    queue,
                                    encoder,
                                    *post_slot_cursor,
                                    *color_slot_cursor,
                                );
                                if batch.item_indices.len() == 1 {
                                    if let PlaneDrawItem::Group(solo) =
                                        &items[batch.item_indices[0]]
                                    {
                                        self.execute_group_item(
                                            device,
                                            queue,
                                            encoder,
                                            assets,
                                            solo,
                                            dst_slot,
                                            &mut dst_cleared,
                                            depth,
                                            scratch_base,
                                            depth_cap,
                                            logical_size,
                                            use_linear,
                                            mp,
                                            post_slot_cursor,
                                            color_slot_cursor,
                                            draw_calls,
                                            sprite_draw_calls,
                                        );
                                    }
                                } else {
                                    self.execute_filtered_group_batch(
                                        device,
                                        queue,
                                        encoder,
                                        assets,
                                        items,
                                        &batch,
                                        dst_slot,
                                        &mut dst_cleared,
                                        depth,
                                        scratch_base,
                                        depth_cap,
                                        logical_size,
                                        use_linear,
                                        mp,
                                        post_slot_cursor,
                                        color_slot_cursor,
                                        draw_calls,
                                        sprite_draw_calls,
                                    );
                                }
                            }
                            continue;
                        }
                        // Single batchable group (run length == 1): run standard path.
                        self.execute_group_item(
                            device,
                            queue,
                            encoder,
                            assets,
                            group,
                            dst_slot,
                            &mut dst_cleared,
                            depth,
                            scratch_base,
                            depth_cap,
                            logical_size,
                            use_linear,
                            mp,
                            post_slot_cursor,
                            color_slot_cursor,
                            draw_calls,
                            sprite_draw_calls,
                        );
                        continue;
                    }
                    i += 1;
                    if group.target.as_deref().is_some_and(|t| {
                        t.starts_with('*') && mp.rendered_sprite_targets.contains(t)
                    }) {
                        continue;
                    }
                    self.execute_group_item(
                        device,
                        queue,
                        encoder,
                        assets,
                        group,
                        dst_slot,
                        &mut dst_cleared,
                        depth,
                        scratch_base,
                        depth_cap,
                        logical_size,
                        use_linear,
                        mp,
                        post_slot_cursor,
                        color_slot_cursor,
                        draw_calls,
                        sprite_draw_calls,
                    );
                }
            }
        }
        *dst_cleared_in = dst_cleared;
    }

    /// Execute a strictly non-overlapping batch of identical translation-invariant filtered
    /// leaf-sprite groups in ONE shared pass sequence:
    /// 1. Render ALL sprites of ALL groups in the batch into `child_base` in 1 RenderPass
    ///    (coalescing adjacent contiguous sprite ranges into single instanced draw calls!).
    /// 2. Run `execute_filter_chain` ONCE for the entire batch using `ScissorMode::Batch`
    ///    (1 union draw if tightly clustered, or per-rect scissor draws inside 1 RenderPass
    ///    if scattered so software rasterizers like WARP shade zero empty screen!).
    /// 3. Composite the finished filtered batch into `dst_slot` in 1 RenderPass!
    #[allow(clippy::too_many_arguments)]
    fn execute_filtered_group_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        assets: &AssetManager,
        items: &[PlaneDrawItem],
        batch: &FilteredGroupBatch,
        dst_slot: usize,
        dst_cleared: &mut bool,
        depth: usize,
        scratch_base: usize,
        depth_cap: usize,
        logical_size: [f32; 2],
        use_linear: bool,
        mp: &mut MultiPlaneScratch,
        post_slot_cursor: &mut usize,
        color_slot_cursor: &mut usize,
        draw_calls: &mut usize,
        sprite_draw_calls: &mut usize,
    ) {
        let out_w = self.output_target.width.max(1);
        let out_h = self.output_target.height.max(1);
        let depth_base = scratch_base + 2;
        let child_depth = depth + 1;
        let child_base = depth_base + child_depth * 3;
        if child_depth > depth_cap || child_base + 2 >= self.plane_targets.len() {
            for &idx in &batch.item_indices {
                if let PlaneDrawItem::Group(g) = &items[idx] {
                    self.execute_group_item(
                        device,
                        queue,
                        encoder,
                        assets,
                        g,
                        dst_slot,
                        dst_cleared,
                        depth,
                        scratch_base,
                        depth_cap,
                        logical_size,
                        use_linear,
                        mp,
                        post_slot_cursor,
                        color_slot_cursor,
                        draw_calls,
                        sprite_draw_calls,
                    );
                }
            }
            return;
        }

        let union_area =
            u64::from(batch.union_rect[2]).saturating_mul(u64::from(batch.union_rect[3]));
        let use_union_draw = union_area <= batch.sum_area.saturating_mul(2);
        let scissor_mode = ScissorMode::Batch {
            union: batch.union_rect,
            rects: &batch.draw_rects,
            use_union_draw,
            sum_area: batch.sum_area,
            max_rect_area: batch.max_rect_area,
        };

        // Stage 1: Render ALL leaf sprites of all groups in this batch into `child_base` in 1 pass!
        let (load_op, clear_plan) = prepare_slot_clear_mode(
            &mut mp.slot_dirty_rect,
            child_base,
            scissor_mode,
            out_w,
            out_h,
        );
        let clear_pipe = clear_plan
            .needs_pipe()
            .then(|| self.ensure_clear_transparent_pipeline(device));
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dmrun_ss13_batch_group_sprites"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.plane_targets[child_base].view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let _ = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
            rpass.set_scissor_rect(
                batch.union_rect[0],
                batch.union_rect[1],
                batch.union_rect[2],
                batch.union_rect[3],
            );
            rpass.set_bind_group(0, &self.atlas_scene_bg, &[]);
            let mut cur_linear: Option<bool> = None;
            let mut cur_pipe: Option<usize> = None;
            let mut pending_draw: Option<(u8, Range<u32>)> = None;

            let flush_sprite = |rpass: &mut wgpu::RenderPass<'_>,
                                cur_linear: &mut Option<bool>,
                                cur_pipe: &mut Option<usize>,
                                draw_calls: &mut usize,
                                sprite_draw_calls: &mut usize,
                                blend_bucket: u8,
                                range: Range<u32>,
                                mega_atlas: &GpuMegaAtlas,
                                atlas_pipelines: &[wgpu::RenderPipeline; 5]| {
                let force_nearest = (blend_bucket & BLEND_BUCKET_FORCE_NEAREST) != 0;
                let pipe_idx = (blend_bucket & !BLEND_BUCKET_FORCE_NEAREST) as usize;
                let want_linear = use_linear && !force_nearest;
                if *cur_linear != Some(want_linear) {
                    rpass.set_bind_group(1, mega_atlas.bind_group(want_linear), &[]);
                    *cur_linear = Some(want_linear);
                }
                if *cur_pipe != Some(pipe_idx) {
                    rpass.set_pipeline(&atlas_pipelines[pipe_idx]);
                    *cur_pipe = Some(pipe_idx);
                }
                rpass.draw(0..6, range);
                *draw_calls += 1;
                *sprite_draw_calls += 1;
            };

            for &idx in &batch.item_indices {
                let PlaneDrawItem::Group(group) = &items[idx] else {
                    continue;
                };
                for item in &group.items {
                    if let PlaneDrawItem::Sprites {
                        blend_bucket,
                        range,
                    } = item
                    {
                        if let Some((pb, ref mut pr)) = pending_draw {
                            if pb == *blend_bucket && pr.end == range.start {
                                pr.end = range.end;
                                continue;
                            }
                            let (fb, fr) = pending_draw.take().unwrap();
                            flush_sprite(
                                &mut rpass,
                                &mut cur_linear,
                                &mut cur_pipe,
                                draw_calls,
                                sprite_draw_calls,
                                fb,
                                fr,
                                &self.mega_atlas,
                                &self.atlas_pipelines,
                            );
                        }
                        pending_draw = Some((*blend_bucket, range.clone()));
                    }
                }
            }
            if let Some((fb, fr)) = pending_draw {
                flush_sprite(
                    &mut rpass,
                    &mut cur_linear,
                    &mut cur_pipe,
                    draw_calls,
                    sprite_draw_calls,
                    fb,
                    fr,
                    &self.mega_atlas,
                    &self.atlas_pipelines,
                );
            }
        }
        self.record_render_pass();

        // Stage 2: Execute the shared translation-invariant filter chain ONCE for the entire batch!
        let Some(filtered_slot) = self.execute_filter_chain(
            device,
            queue,
            encoder,
            assets,
            child_base,
            child_base,
            scratch_base,
            &batch.filters,
            None,
            false,
            false,
            None,
            scissor_mode,
            None,
            logical_size,
            mp,
            post_slot_cursor,
            color_slot_cursor,
            draw_calls,
        ) else {
            return;
        };

        // Stage 3: Composite the finished filtered batch into `dst_slot` in 1 RenderPass!
        let src_key = BgTexKey::PlaneTarget(filtered_slot);
        let pipe_idx = batch.blend_pipe as usize;
        let (comp_load_op, comp_clear_plan) = if *dst_cleared {
            expand_slot_dirty_mode(&mut mp.slot_dirty_rect, dst_slot, scissor_mode);
            (wgpu::LoadOp::Load, ClearPlan::NoOp)
        } else {
            *dst_cleared = true;
            prepare_slot_clear_mode(
                &mut mp.slot_dirty_rect,
                dst_slot,
                scissor_mode,
                out_w,
                out_h,
            )
        };
        let comp_clear_pipe = comp_clear_plan
            .needs_pipe()
            .then(|| self.ensure_clear_transparent_pipeline(device));
        let offset = self.stage_post_slot(
            device,
            queue,
            post_slot_cursor,
            PostUniformRaw {
                logical_size,
                offset_xy: [0.0, 0.0],
                p0: [COMPOSITE_MODE_DIRECT_COPY, 1.0, 0.0, 0.0],
                p1: [0.0; 4],
                color: [1.0; 4],
            },
        );
        self.ensure_post_bg(device, src_key, src_key);
        let bg = &self.cached_post_bgs[&(src_key, src_key)];
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dmrun_ss13_batch_group_hw_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.plane_targets[dst_slot].view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: comp_load_op,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let had_clear = apply_clear_plan(&comp_clear_plan, comp_clear_pipe.as_ref(), &mut rpass);
            rpass.set_pipeline(&self.plane_composite_pipelines[pipe_idx]);
            rpass.set_bind_group(0, bg, &[offset]);
            draw_quad_scissored(&mut rpass, scissor_mode, had_clear, out_w, out_h, draw_calls);
        }
        self.record_render_pass();
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_group_item(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        assets: &AssetManager,
        group: &PlaneGroupItem,
        dst_slot: usize,
        dst_cleared: &mut bool,
        depth: usize,
        scratch_base: usize,
        depth_cap: usize,
        logical_size: [f32; 2],
        use_linear: bool,
        mp: &mut MultiPlaneScratch,
        post_slot_cursor: &mut usize,
        color_slot_cursor: &mut usize,
        draw_calls: &mut usize,
        sprite_draw_calls: &mut usize,
    ) {
        if group.alpha <= 0.0 {
            return;
        }
        // Cull degenerate zero-area/singular transforms when the group does not produce
        // a named render_target and carries no generative (`rays` / `layer`) filter.
        if group.target.is_none() {
            if let Some(tr) = group.transform {
                let det = tr[0] * tr[4] - tr[1] * tr[3];
                let has_generative_filter = group.filters_slice().iter().any(|f| {
                    matches!(f.filter_type.as_deref(), Some("rays") | Some("layer"))
                });
                if (!det.is_finite() || det.abs() < 1e-6) && !has_generative_filter {
                    return;
                }
            }
        }
        // Compute tight padded physical scissor rect for this `KEEP_TOGETHER` / filtered group:
        // cuts per-sprite filtered group GPU fragment work by 50x-200x and culls offscreen groups!
        let out_w = self.output_target.width.max(1);
        let out_h = self.output_target.height.max(1);
        let group_scissor: Option<[u32; 4]> =
            compute_group_logical_aabb(group, &self.scratch_instances)
                .map(|aabb| logical_aabb_to_scissor_rect(aabb, logical_size, out_w, out_h));
        if let Some([_, _, sw, sh]) = group_scissor {
            if (sw == 0 || sh == 0) && group.target.is_none() {
                return;
            }
        }
        let active_scissor = group_scissor.filter(|&[_, _, sw, sh]| sw > 0 && sh > 0);
        let depth_base = scratch_base + 2;
        let child_depth = depth + 1;
        let child_base = depth_base + child_depth * 3;
        // Graceful fallback when `plane_targets` cap limits nested group recursion depth:
        // inline non-star group items directly into `dst_slot` instead of aliasing or overflowing.
        if child_depth > depth_cap || child_base + 2 >= self.plane_targets.len() {
            if group.target.as_deref().is_some_and(|t| t.starts_with('*')) {
                return;
            }
            self.execute_plane_items_into(
                device,
                queue,
                encoder,
                assets,
                &group.items,
                dst_slot,
                dst_cleared,
                depth,
                scratch_base,
                depth_cap,
                logical_size,
                use_linear,
                active_scissor,
                mp,
                post_slot_cursor,
                color_slot_cursor,
                draw_calls,
                sprite_draw_calls,
            );
            return;
        }
        let rendered = self.execute_plane_items(
            device,
            queue,
            encoder,
            assets,
            &group.items,
            child_base,
            child_depth,
            scratch_base,
            depth_cap,
            logical_size,
            use_linear,
            active_scissor,
            mp,
            post_slot_cursor,
            color_slot_cursor,
            draw_calls,
            sprite_draw_calls,
        );
        if !rendered && !group_can_generate_on_empty(group) {
            return;
        }
        // If a filter like `rays` / `layer` operates on an empty group, ensure cleared.
        if !rendered {
            let _clr = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dmrun_ss13_empty_group_clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.plane_targets[child_base].view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            drop(_clr);
            self.record_render_pass();
            mark_slot_clean(&mut mp.slot_dirty_rect, child_base);
        }

        let mut grp_cur = child_base;
        let grp_s0 = child_base;
        let grp_s1 = child_base + 1;
        let next_grp_alt = |c: usize| -> usize { if c == grp_s0 { grp_s1 } else { grp_s0 } };
        let mut group_alpha_applied = false;
        let mut group_transform_applied = false;

        // BYOND & Web appearance evaluation order:
        //   1. Render group items (already in `grp_cur = child_base`)
        //   2. Apply appearance color matrix (`group.composed_cm`)
        //   3. If `group.filters` is non-empty: apply `group.alpha` and `group.transform`
        //      BEFORE filters so filters run in final transformed space, anchored at
        //      `Some(filter_origin)` (`group.pivot`) instead of viewport center.
        if let Some(run) = &group.composed_cm {
            for (idx, &cm_gpu) in run.as_slice().iter().enumerate() {
                self.submit_long_frame(
                    device,
                    queue,
                    encoder,
                    *post_slot_cursor,
                    *color_slot_cursor,
                );
                let alt = next_grp_alt(grp_cur);
                let offset = self.stage_plane_color_slot(
                    device,
                    queue,
                    color_slot_cursor,
                    cm_gpu,
                    idx != 0,
                    idx + 1 < run.as_slice().len(),
                );
                let src_key = BgTexKey::PlaneTarget(grp_cur);
                self.ensure_plane_color_bg(device, src_key);
                let (load_op, clear_plan) = prepare_slot_clear(
                    &mut mp.slot_dirty_rect,
                    alt,
                    active_scissor,
                    out_w,
                    out_h,
                );
                let clear_pipe = clear_plan
                    .needs_pipe()
                    .then(|| self.ensure_clear_transparent_pipeline(device));
                let bg = &self.cached_plane_color_bgs[&src_key];
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dmrun_group_color_matrix"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.plane_targets[alt].view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                let _ = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                rpass.set_pipeline(&self.plane_color_pipeline);
                if let Some([sx, sy, sw, sh]) = active_scissor {
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                }
                rpass.set_bind_group(0, bg, &[offset]);
                rpass.draw(0..4, 0..1);
                drop(rpass);
                *draw_calls += 1;
                self.record_render_pass();
                grp_cur = alt;
            }
        }

        if !group.filters_slice().is_empty() {
            if group.transform.is_some() || group.alpha < 0.999 {
                let alt = next_grp_alt(grp_cur);
                let src_key = BgTexKey::PlaneTarget(grp_cur);
                let use_tr = group.transform.is_some();
                let offset = if use_tr {
                    self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_transformed_relay_uniform_aa(
                            logical_size,
                            [0.0, 0.0],
                            group.pivot,
                            group.transform,
                            group.alpha,
                            use_linear,
                        ),
                    )
                } else {
                    self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        PostUniformRaw {
                            logical_size,
                            offset_xy: [0.0, 0.0],
                            p0: [COMPOSITE_MODE_DIRECT_COPY, group.alpha, 0.0, 0.0],
                            p1: [0.0; 4],
                            color: [1.0; 4],
                        },
                    )
                };
                if use_tr {
                    self.ensure_transformed_relay_pipeline(device, 0);
                }
                let (load_op, clear_plan) = prepare_slot_clear(
                    &mut mp.slot_dirty_rect,
                    alt,
                    active_scissor,
                    out_w,
                    out_h,
                );
                let clear_pipe = clear_plan
                    .needs_pipe()
                    .then(|| self.ensure_clear_transparent_pipeline(device));
                let bg = if use_tr && use_linear {
                    self.ensure_post_bg_linear(device, src_key, src_key);
                    &self.cached_post_linear_bgs[&(src_key, src_key)]
                } else {
                    self.ensure_post_bg(device, src_key, src_key);
                    &self.cached_post_bgs[&(src_key, src_key)]
                };
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dmrun_group_pre_filter_transform"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.plane_targets[alt].view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                let _ = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                if use_tr {
                    rpass.set_pipeline(
                        self.transformed_relay_pipelines[0]
                            .as_ref()
                            .expect("transformed_relay_pipeline[0] ensured"),
                    );
                } else {
                    rpass.set_pipeline(&self.composite_pipeline);
                }
                if let Some([sx, sy, sw, sh]) = active_scissor {
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                }
                rpass.set_bind_group(0, bg, &[offset]);
                rpass.draw(0..4, 0..1);
                drop(rpass);
                *draw_calls += 1;
                self.record_render_pass();
                grp_cur = alt;
                group_alpha_applied = true;
                group_transform_applied = true;
            }

            let filter_origin = match group.transform {
                Some(tr) if group_transform_applied => {
                    [group.pivot[0] + tr[2], group.pivot[1] + tr[5]]
                }
                _ => group.pivot,
            };
            let Some(filtered_slot) = self.execute_filter_chain(
                device,
                queue,
                encoder,
                assets,
                grp_cur,
                child_base,
                scratch_base,
                group.filters_slice(),
                None,
                false,
                false,
                Some(filter_origin),
                ScissorMode::from_opt(active_scissor),
                None,
                logical_size,
                mp,
                post_slot_cursor,
                color_slot_cursor,
                draw_calls,
            ) else {
                return;
            };
            grp_cur = filtered_slot;
        }

        let final_alpha = if group_alpha_applied {
            1.0
        } else {
            group.alpha
        };
        let final_transform = if group_transform_applied {
            None
        } else {
            group.transform
        };

        // Publish to dedicated sprite render target slot if `render_target` is set!
        let mut is_star_target = false;
        if let Some(tname) = &group.target {
            is_star_target = tname.starts_with('*');
            if let Some(&tslot) = mp.sprite_target_slots.get(tname) {
                let src_key = BgTexKey::PlaneTarget(grp_cur);
                let use_tr = final_transform.is_some();
                let offset = if use_tr {
                    self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_transformed_relay_uniform_aa(
                            logical_size,
                            [0.0, 0.0],
                            group.pivot,
                            final_transform,
                            final_alpha,
                            use_linear,
                        ),
                    )
                } else {
                    self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        PostUniformRaw {
                            logical_size,
                            offset_xy: [0.0, 0.0],
                            p0: [COMPOSITE_MODE_DIRECT_COPY, final_alpha, 0.0, 0.0],
                            p1: [0.0; 4],
                            color: [1.0; 4],
                        },
                    )
                };
                if use_tr {
                    self.ensure_transformed_relay_pipeline(device, 0);
                }
                let (load_op_t, clear_plan_t) = prepare_slot_clear(
                    &mut mp.slot_dirty_rect,
                    tslot,
                    active_scissor,
                    out_w,
                    out_h,
                );
                let clear_pipe_t = clear_plan_t
                    .needs_pipe()
                    .then(|| self.ensure_clear_transparent_pipeline(device));
                let bg = if use_tr && use_linear {
                    self.ensure_post_bg_linear(device, src_key, src_key);
                    &self.cached_post_linear_bgs[&(src_key, src_key)]
                } else {
                    self.ensure_post_bg(device, src_key, src_key);
                    &self.cached_post_bgs[&(src_key, src_key)]
                };
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dmrun_ss13_sprite_target_snapshot"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.plane_targets[tslot].view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op_t,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                let _ = apply_clear_plan(&clear_plan_t, clear_pipe_t.as_ref(), &mut rpass);
                if use_tr {
                    rpass.set_pipeline(
                        self.transformed_relay_pipelines[0]
                            .as_ref()
                            .expect("transformed_relay_pipeline[0] ensured"),
                    );
                } else {
                    rpass.set_pipeline(&self.composite_pipeline);
                }
                if let Some([sx, sy, sw, sh]) = active_scissor {
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                }
                rpass.set_bind_group(0, bg, &[offset]);
                rpass.draw(0..4, 0..1);
                drop(rpass);
                *draw_calls += 1;
                self.record_render_pass();
                mp.named_target_slots.insert(tname.clone(), tslot);
                mp.named_target_origins
                    .insert(tname.clone(), group.origin_xy);
                let published_pivot = match group.transform {
                    Some(tr) => [group.pivot[0] + tr[2], group.pivot[1] + tr[5]],
                    None => group.pivot,
                };
                mp.named_target_pivots
                    .insert(tname.clone(), published_pivot);
                if is_star_target {
                    mp.rendered_sprite_targets.insert(tname.clone());
                }
            }
        }

        if is_star_target {
            return;
        }

        // Composite the finished `KEEP_TOGETHER` / filtered group into `dst_slot`!
        let src_key = BgTexKey::PlaneTarget(grp_cur);
        let pipe_idx = blend_mode_pipeline_index(group.blend) as usize;
        let (load_op, clear_plan) = if *dst_cleared {
            expand_slot_dirty(&mut mp.slot_dirty_rect, dst_slot, active_scissor);
            (wgpu::LoadOp::Load, ClearPlan::NoOp)
        } else {
            *dst_cleared = true;
            prepare_slot_clear(
                &mut mp.slot_dirty_rect,
                dst_slot,
                active_scissor,
                out_w,
                out_h,
            )
        };
        let clear_pipe = clear_plan
            .needs_pipe()
            .then(|| self.ensure_clear_transparent_pipeline(device));

        if final_transform.is_some() {
            let offset = self.stage_post_slot(
                device,
                queue,
                post_slot_cursor,
                build_transformed_relay_uniform_aa(
                    logical_size,
                    [0.0, 0.0],
                    group.pivot,
                    final_transform,
                    final_alpha,
                    use_linear,
                ),
            );
            self.ensure_transformed_relay_pipeline(device, pipe_idx);
            let bg = if use_linear {
                self.ensure_post_bg_linear(device, src_key, src_key);
                &self.cached_post_linear_bgs[&(src_key, src_key)]
            } else {
                self.ensure_post_bg(device, src_key, src_key);
                &self.cached_post_bgs[&(src_key, src_key)]
            };
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dmrun_ss13_group_transformed_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.plane_targets[dst_slot].view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let _ = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
            rpass.set_pipeline(
                self.transformed_relay_pipelines[pipe_idx]
                    .as_ref()
                    .expect("transformed_relay_pipeline ensured"),
            );
            if let Some([sx, sy, sw, sh]) = active_scissor {
                rpass.set_scissor_rect(sx, sy, sw, sh);
            }
            rpass.set_bind_group(0, bg, &[offset]);
            rpass.draw(0..4, 0..1);
            drop(rpass);
            *draw_calls += 1;
            self.record_render_pass();
        } else {
            let offset = self.stage_post_slot(
                device,
                queue,
                post_slot_cursor,
                PostUniformRaw {
                    logical_size,
                    offset_xy: [0.0, 0.0],
                    p0: [COMPOSITE_MODE_DIRECT_COPY, final_alpha, 0.0, 0.0],
                    p1: [0.0; 4],
                    color: [1.0; 4],
                },
            );
            self.ensure_post_bg(device, src_key, src_key);
            let bg = &self.cached_post_bgs[&(src_key, src_key)];
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dmrun_ss13_group_hw_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.plane_targets[dst_slot].view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let _ = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
            rpass.set_pipeline(&self.plane_composite_pipelines[pipe_idx]);
            if let Some([sx, sy, sw, sh]) = active_scissor {
                rpass.set_scissor_rect(sx, sy, sw, sh);
            }
            rpass.set_bind_group(0, bg, &[offset]);
            rpass.draw(0..4, 0..1);
            drop(rpass);
            *draw_calls += 1;
            self.record_render_pass();
        }
    }

    /// Execute ALL 14 BYOND appearance filters + optional trailing 4×5 color matrix on a plane or
    /// `KEEP_TOGETHER`/sprite surface using disjoint 2-slot ping-pong (`level_base..level_base+2`)
    /// plus 2 shared non-recursive filter scratch slots (`filter_scratch_base..filter_scratch_base+2`).
    /// `filter_origin` is `Some(group.pivot)` for sprite/group filters (anchoring spatial filters
    /// on the sprite center instead of viewport center) and `None` for plane masters.
    /// Returns `Some(final_slot)` or `None` if an `alpha` mask culled the surface to empty.
    #[allow(clippy::too_many_arguments)]
    fn execute_filter_chain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        assets: &AssetManager,
        initial_slot: usize,
        level_base: usize,
        filter_scratch_base: usize,
        filters: &[AppearanceFilter],
        leading_cm: Option<ColorMatrixGpu>,
        is_plane: bool,
        reduce_plane_filters: bool,
        filter_origin: Option<[f32; 2]>,
        scissor: ScissorMode<'_>,
        final_dst_override: Option<usize>,
        logical_size: [f32; 2],
        mp: &mut MultiPlaneScratch,
        post_slot_cursor: &mut usize,
        color_slot_cursor: &mut usize,
        draw_calls: &mut usize,
    ) -> Option<usize> {
        let out_w = self.output_target.width.max(1);
        let out_h = self.output_target.height.max(1);
        let mut cur = initial_slot;
        let s0 = level_base;
        let s1 = level_base + 1;
        let s2 = filter_scratch_base;
        let s3 = filter_scratch_base + 1;
        let next_alt = |c: usize| -> usize { if c == s0 { s1 } else { s0 } };
        let origin_shift = filter_origin_shift(logical_size, filter_origin);
        let texels_per_pixel = (out_w as f32 / logical_size[0].max(1.0))
            .min(out_h as f32 / logical_size[1].max(1.0));

        // Look ahead to the next effective pass. Skipped cosmetic passes and
        // malformed colors must not discard a straight-RGBA intermediate.
        let mut passes = filters
            .iter()
            .filter_map(|f| {
                let kind = f.filter_type.as_deref()?;
                if is_plane && should_skip_plane_filter(kind, reduce_plane_filters) {
                    return None;
                }
                let color = if kind == "color" {
                    Some(build_color_filter_uniform(f)?)
                } else {
                    None
                };
                Some((kind, f, color))
            })
            .peekable();
        let mut straight = false;
        if let Some(cm_gpu) = leading_cm {
            let src_key = BgTexKey::PlaneTarget(cur);
            if passes.peek().is_some_and(|(_, _, color)| color.is_some()) {
                // Fuse `leading_cm` + immediately following `"color"` filter into 1 pass!
                let (_, _, Some(mut u2)) = passes.next().unwrap() else {
                    unreachable!()
                };
                straight = passes.peek().is_some_and(|(_, _, color)| color.is_some());
                let mut u1 = ColorFilterUniformRaw::from_gpu_matrix(cm_gpu, 0);
                u1.params[1] = 0.0;
                u1.params[2] = 1.0;
                u2.params[1] = 1.0;
                u2.params[2] = u8::from(straight) as f32;
                let dst = if passes.peek().is_none() {
                    final_dst_override.unwrap_or_else(|| next_alt(cur))
                } else {
                    next_alt(cur)
                };
                let offset =
                    self.stage_color_filter_pair_slot(device, queue, color_slot_cursor, u1, u2);
                self.ensure_color_filter_pipeline(device);
                self.ensure_color_filter_bg(device, src_key);
                let (load_op, clear_plan) =
                    prepare_slot_clear_mode(&mut mp.slot_dirty_rect, dst, scissor, out_w, out_h);
                let clear_pipe = clear_plan
                    .needs_pipe()
                    .then(|| self.ensure_clear_transparent_pipeline(device));
                let bg = &self.cached_color_filter_bgs[&src_key];
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dmrun_filter_leading_cm_color_pair"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.plane_targets[dst].view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                rpass.set_pipeline(
                    self.color_filter_pipeline
                        .as_ref()
                        .expect("color_filter_pipeline ensured"),
                );
                rpass.set_bind_group(0, bg, &[offset]);
                draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                drop(rpass);
                self.record_render_pass();
                cur = dst;
            } else {
                let dst = if passes.peek().is_none() {
                    final_dst_override.unwrap_or_else(|| next_alt(cur))
                } else {
                    next_alt(cur)
                };
                let offset = self.stage_plane_color_slot(
                    device,
                    queue,
                    color_slot_cursor,
                    cm_gpu,
                    false,
                    false,
                );
                self.ensure_plane_color_bg(device, src_key);
                let (load_op, clear_plan) =
                    prepare_slot_clear_mode(&mut mp.slot_dirty_rect, dst, scissor, out_w, out_h);
                let clear_pipe = clear_plan
                    .needs_pipe()
                    .then(|| self.ensure_clear_transparent_pipeline(device));
                let bg = &self.cached_plane_color_bgs[&src_key];
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dmrun_filter_leading_cm"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.plane_targets[dst].view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                rpass.set_pipeline(&self.plane_color_pipeline);
                rpass.set_bind_group(0, bg, &[offset]);
                draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                drop(rpass);
                self.record_render_pass();
                cur = dst;
            }
        }

        while let Some((kind, f, color)) = passes.next() {
            self.submit_long_frame(
                device,
                queue,
                encoder,
                *post_slot_cursor,
                *color_slot_cursor,
            );
            let straight_in = straight;
            straight = false;
            let alt = if passes.peek().is_none() {
                final_dst_override.unwrap_or_else(|| next_alt(cur))
            } else {
                next_alt(cur)
            };
            match kind {
                "alpha" => {
                    let flags = f.flags.unwrap_or(0);
                    let inverse = (flags & 1) != 0;
                    let (mask_res, mask_shift): (Option<(BgTexKey, [f32; 2])>, [f32; 2]) =
                        if let Some(rs) = f.render_source.as_deref().filter(|s| !s.is_empty()) {
                            let shift = mp
                                .named_target_pivots
                                .get(rs)
                                .copied()
                                .map_or([0.0, 0.0], |src_pivot| {
                                    sprite_source_filter_shift(
                                        logical_size,
                                        filter_origin,
                                        src_pivot,
                                    )
                                });
                            (
                                resolve_named_target_slot(mp, rs)
                                    .map(|slot| (BgTexKey::PlaneTarget(slot), logical_size)),
                                shift,
                            )
                        } else if let Some(icon) = f.icon.as_deref().filter(|s| !s.is_empty()) {
                            (
                                self.ensure_filter_icon_texture(device, queue, assets, icon),
                                origin_shift,
                            )
                        } else {
                            continue;
                        };
                    let Some((mask_key, mask_size)) = mask_res else {
                        if !inverse {
                            return None;
                        }
                        continue;
                    };
                    let offset = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_alpha_mask_uniform(logical_size, f, mask_size, mask_shift),
                    );
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_post_bg(device, src_key, mask_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg = &self.cached_post_bgs[&(src_key, mask_key)];
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dmrun_filter_alpha"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.plane_targets[alt].view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                    rpass.set_pipeline(&self.alpha_mask_pipeline);
                    rpass.set_bind_group(0, bg, &[offset]);
                    draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                    drop(rpass);
                    self.record_render_pass();
                    cur = alt;
                }
                "color" => {
                    let Some(mut u1) = color else {
                        continue;
                    };
                    u1.params[1] = u8::from(straight_in) as f32;
                    let (offset, dst) = if passes.peek().is_some_and(|(_, _, c)| c.is_some()) {
                        // Fuse two consecutive `"color"` filter passes into 1 single pass!
                        let (_, _, Some(mut u2)) = passes.next().unwrap() else {
                            unreachable!()
                        };
                        straight = passes.peek().is_some_and(|(_, _, c)| c.is_some());
                        u1.params[2] = 1.0;
                        u2.params[1] = 1.0;
                        u2.params[2] = u8::from(straight) as f32;
                        let dst = if passes.peek().is_none() {
                            final_dst_override.unwrap_or(alt)
                        } else {
                            alt
                        };
                        (
                            self.stage_color_filter_pair_slot(
                                device,
                                queue,
                                color_slot_cursor,
                                u1,
                                u2,
                            ),
                            dst,
                        )
                    } else {
                        straight = false;
                        u1.params[2] = 0.0;
                        (
                            self.stage_color_filter_slot(device, queue, color_slot_cursor, u1),
                            alt,
                        )
                    };
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_color_filter_pipeline(device);
                    self.ensure_color_filter_bg(device, src_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        dst,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg = &self.cached_color_filter_bgs[&src_key];
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dmrun_filter_color"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.plane_targets[dst].view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                    rpass.set_pipeline(
                        self.color_filter_pipeline
                            .as_ref()
                            .expect("color_filter_pipeline ensured"),
                    );
                    rpass.set_bind_group(0, bg, &[offset]);
                    draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                    drop(rpass);
                    self.record_render_pass();
                    cur = dst;
                }
                "blur" => {
                    let blur_size = f.size.unwrap_or(1.0);
                    if should_use_half_res_blur(scissor.single_opt(), blur_size) {
                        let (hw, hh) = self.ensure_filter_half_targets(device, logical_size);
                        let down_ratio = (hw as f32 / logical_size[0].max(1.0))
                            .min(hh as f32 / logical_size[1].max(1.0))
                            .clamp(0.15, 1.0);
                        let half_kernel = compute_gaussian_kernel(blur_size * down_ratio);
                        let src_key = BgTexKey::PlaneTarget(cur);
                        let half0_key = BgTexKey::FilterHalf(0);
                        let half1_key = BgTexKey::FilterHalf(1);

                        // Pass 0: Bilinear downsample full-res `cur` -> `half[0]`
                        let off_down = self.stage_post_slot(
                            device,
                            queue,
                            post_slot_cursor,
                            PostUniformRaw {
                                logical_size,
                                offset_xy: [0.0, 0.0],
                                p0: [-1.0, 1.0, 0.0, 0.0],
                                p1: [0.0; 4],
                                color: [1.0; 4],
                            },
                        );
                        self.ensure_post_bg_linear(device, src_key, src_key);
                        let bg_down = &self.cached_post_linear_bgs[&(src_key, src_key)];
                        {
                            let half0_view = &self
                                .filter_half_targets
                                .as_ref()
                                .expect("filter_half_targets ensured")[0]
                                .view;
                            let mut rpass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("dmrun_filter_blur_half_down"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: half0_view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                            rpass.set_pipeline(&self.composite_pipeline);
                            rpass.set_bind_group(0, bg_down, &[off_down]);
                            rpass.draw(0..4, 0..1);
                            *draw_calls += 1;
                        }
                        self.record_render_pass();

                        // Pass 1 & 2: Separable H/V Gaussian blur on compact half targets (`half[0]` -> `half[1]` -> `half[0]`)
                        if half_kernel.radius > 0 {
                            self.ensure_blur_pipeline(device);
                            let off_h = self.stage_post_slot(
                                device,
                                queue,
                                post_slot_cursor,
                                build_blur_uniform([hw as f32, hh as f32], half_kernel, 0),
                            );
                            self.ensure_post_bg(device, half0_key, half0_key);
                            let bg_h = &self.cached_post_bgs[&(half0_key, half0_key)];
                            {
                                let half1_view = &self
                                    .filter_half_targets
                                    .as_ref()
                                    .expect("filter_half_targets ensured")[1]
                                    .view;
                                let mut rpass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("dmrun_filter_blur_half_h"),
                                        color_attachments: &[Some(
                                            wgpu::RenderPassColorAttachment {
                                                view: half1_view,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(
                                                        wgpu::Color::TRANSPARENT,
                                                    ),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            },
                                        )],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                rpass.set_pipeline(
                                    self.blur_pipeline
                                        .as_ref()
                                        .expect("blur_pipeline ensured"),
                                );
                                rpass.set_bind_group(0, bg_h, &[off_h]);
                                rpass.draw(0..4, 0..1);
                                *draw_calls += 1;
                            }
                            self.record_render_pass();

                            let off_v = self.stage_post_slot(
                                device,
                                queue,
                                post_slot_cursor,
                                build_blur_uniform([hw as f32, hh as f32], half_kernel, 1),
                            );
                            self.ensure_post_bg(device, half1_key, half1_key);
                            let bg_v = &self.cached_post_bgs[&(half1_key, half1_key)];
                            {
                                let half0_view = &self
                                    .filter_half_targets
                                    .as_ref()
                                    .expect("filter_half_targets ensured")[0]
                                    .view;
                                let mut rpass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("dmrun_filter_blur_half_v"),
                                        color_attachments: &[Some(
                                            wgpu::RenderPassColorAttachment {
                                                view: half0_view,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(
                                                        wgpu::Color::TRANSPARENT,
                                                    ),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            },
                                        )],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                rpass.set_pipeline(
                                    self.blur_pipeline
                                        .as_ref()
                                        .expect("blur_pipeline ensured"),
                                );
                                rpass.set_bind_group(0, bg_v, &[off_v]);
                                rpass.draw(0..4, 0..1);
                                *draw_calls += 1;
                            }
                            self.record_render_pass();
                        }

                        // Pass 3: Bilinear upsample `half[0]` -> full-res `alt`
                        let off_up = self.stage_post_slot(
                            device,
                            queue,
                            post_slot_cursor,
                            PostUniformRaw {
                                logical_size,
                                offset_xy: [0.0, 0.0],
                                p0: [-1.0, 1.0, 0.0, 0.0],
                                p1: [0.0; 4],
                                color: [1.0; 4],
                            },
                        );
                        self.ensure_post_bg_linear(device, half0_key, half0_key);
                        let (load_op_u, clear_plan_u) = prepare_slot_clear_mode(
                            &mut mp.slot_dirty_rect,
                            alt,
                            ScissorMode::Full,
                            out_w,
                            out_h,
                        );
                        let clear_pipe_u = clear_plan_u
                            .needs_pipe()
                            .then(|| self.ensure_clear_transparent_pipeline(device));
                        let bg_up = &self.cached_post_linear_bgs[&(half0_key, half0_key)];
                        {
                            let mut rpass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("dmrun_filter_blur_half_up"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: &self.plane_targets[alt].view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: load_op_u,
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                            let had_clear_u =
                                apply_clear_plan(&clear_plan_u, clear_pipe_u.as_ref(), &mut rpass);
                            rpass.set_pipeline(&self.composite_pipeline);
                            rpass.set_bind_group(0, bg_up, &[off_up]);
                            draw_quad_scissored(
                                &mut rpass,
                                ScissorMode::Full,
                                had_clear_u,
                                out_w,
                                out_h,
                                draw_calls,
                            );
                        }
                        self.record_render_pass();
                        cur = alt;
                        continue;
                    }
                    let kernel =
                        compute_gaussian_kernel(blur_size * texels_per_pixel.min(1.0));
                    if kernel.radius == 0 {
                        continue;
                    }
                    self.ensure_blur_pipeline(device);
                    // Pass 1: Horizontal (`cur` -> `s2`)
                    let off_h = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_blur_uniform(logical_size, kernel, 0),
                    );
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_post_bg(device, src_key, src_key);
                    let (load_op_h, clear_plan_h) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        s2,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe_h = clear_plan_h
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg_h = &self.cached_post_bgs[&(src_key, src_key)];
                    {
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_filter_blur_h"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.plane_targets[s2].view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: load_op_h,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        let had_clear_h =
                            apply_clear_plan(&clear_plan_h, clear_pipe_h.as_ref(), &mut rpass);
                        rpass.set_pipeline(
                            self.blur_pipeline.as_ref().expect("blur_pipeline ensured"),
                        );
                        rpass.set_bind_group(0, bg_h, &[off_h]);
                        draw_quad_scissored(
                            &mut rpass,
                            scissor,
                            had_clear_h,
                            out_w,
                            out_h,
                            draw_calls,
                        );
                    }
                    self.record_render_pass();
                    // Pass 2: Vertical (`s2` -> `alt`)
                    let off_v = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_blur_uniform(logical_size, kernel, 1),
                    );
                    let s2_key = BgTexKey::PlaneTarget(s2);
                    self.ensure_post_bg(device, s2_key, s2_key);
                    let (load_op_v, clear_plan_v) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe_v = clear_plan_v
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg_v = &self.cached_post_bgs[&(s2_key, s2_key)];
                    {
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_filter_blur_v"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.plane_targets[alt].view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: load_op_v,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        let had_clear_v =
                            apply_clear_plan(&clear_plan_v, clear_pipe_v.as_ref(), &mut rpass);
                        rpass.set_pipeline(
                            self.blur_pipeline.as_ref().expect("blur_pipeline ensured"),
                        );
                        rpass.set_bind_group(0, bg_v, &[off_v]);
                        draw_quad_scissored(
                            &mut rpass,
                            scissor,
                            had_clear_v,
                            out_w,
                            out_h,
                            draw_calls,
                        );
                    }
                    self.record_render_pass();
                    cur = alt;
                }
                "drop_shadow" => {
                    let size = f.size.unwrap_or(1.0);
                    let dilate_r = f.offset.unwrap_or(0.0).max(0.0).round().min(12.0) as u32;
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_drop_shadow_pipeline(device);

                    // Compact half-logical-res fast path for full-plane soft/dilated drop shadows
                    // (and large scissored dilated targets): runs dilation & separable Gaussian blur
                    // on `filter_half_targets`, cutting shadow texel fetches by 16x-64x and preventing
                    // Windows 2s GPU TDR timeouts while matching logical-pixel radius across HiDPI!
                    let half_res_check = match scissor {
                        ScissorMode::Full => None,
                        ScissorMode::Single(r) => Some(r),
                        ScissorMode::Batch { max_rect_area, .. } => {
                            let side = (max_rect_area as f64).sqrt().ceil().max(1.0) as u32;
                            Some([0, 0, side, side])
                        }
                    };
                    if should_use_half_res_drop_shadow(
                        half_res_check,
                        out_w,
                        out_h,
                        size.abs(),
                        dilate_r,
                    ) {
                        let (hw, hh) = self.ensure_filter_half_targets(device, logical_size);
                        let down_ratio = (hw as f32 / logical_size[0].max(1.0))
                            .min(hh as f32 / logical_size[1].max(1.0))
                            .clamp(0.15, 1.0);
                        let half_kernel = drop_shadow_kernel(size, down_ratio);
                        let half0_key = BgTexKey::FilterHalf(0);
                        let half1_key = BgTexKey::FilterHalf(1);
                        let blur_out_key = if dilate_r > 0 {
                            // Step 0: Linearly downsample full-res `src_key` alpha into `half[0]`.
                            let identity_kernel = crate::render::filters::GaussianKernelParams {
                                radius: 0,
                                ratio: 0.0,
                                total_weight: 1.0,
                            };
                            let mut u_down = build_drop_shadow_uniform(
                                logical_size,
                                f,
                                identity_kernel,
                                3,
                                None,
                            );
                            u_down.p1[1] = 1.0 / (hw.max(1) as f32);
                            u_down.p1[2] = if out_h > hh.saturating_mul(2) {
                                0.25 / (hh.max(1) as f32)
                            } else {
                                0.0
                            };
                            let off_down =
                                self.stage_post_slot(device, queue, post_slot_cursor, u_down);
                            self.ensure_post_bg_linear(device, src_key, src_key);
                            let bg_down = &self.cached_post_linear_bgs[&(src_key, src_key)];
                            {
                                let half0_view = &self
                                    .filter_half_targets
                                    .as_ref()
                                    .expect("filter_half_targets ensured")[0]
                                    .view;
                                let mut rpass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("dmrun_filter_shadow_half_downsample"),
                                        color_attachments: &[Some(
                                            wgpu::RenderPassColorAttachment {
                                                view: half0_view,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(
                                                        wgpu::Color::TRANSPARENT,
                                                    ),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            },
                                        )],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                rpass.set_pipeline(
                                    self.drop_shadow_pipeline
                                        .as_ref()
                                        .expect("drop_shadow_pipeline ensured"),
                                );
                                rpass.set_bind_group(0, bg_down, &[off_down]);
                                rpass.draw(0..4, 0..1);
                                *draw_calls += 1;
                            }
                            self.record_render_pass();

                            // Step 1: Circular alpha dilation on compact `half[0]` -> `half[1]`,
                            // scaled by `down_ratio` and clamped to <= 6 px (TDR-proof!).
                            let half_dilate_r = ((dilate_r as f32) * down_ratio)
                                .round()
                                .clamp(1.0, FULL_RES_MAX_DROP_SHADOW_DILATE_R as f32)
                                as u32;
                            let off_dil = self.stage_post_slot(
                                device,
                                queue,
                                post_slot_cursor,
                                build_drop_shadow_uniform(
                                    [hw as f32, hh as f32],
                                    f,
                                    half_kernel,
                                    0,
                                    Some(half_dilate_r),
                                ),
                            );
                            self.ensure_post_bg(device, half0_key, half0_key);
                            let bg_dil = &self.cached_post_bgs[&(half0_key, half0_key)];
                            {
                                let half1_view = &self
                                    .filter_half_targets
                                    .as_ref()
                                    .expect("filter_half_targets ensured")[1]
                                    .view;
                                let mut rpass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("dmrun_filter_shadow_half_dilate"),
                                        color_attachments: &[Some(
                                            wgpu::RenderPassColorAttachment {
                                                view: half1_view,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(
                                                        wgpu::Color::TRANSPARENT,
                                                    ),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            },
                                        )],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                rpass.set_pipeline(
                                    self.drop_shadow_pipeline
                                        .as_ref()
                                        .expect("drop_shadow_pipeline ensured"),
                                );
                                rpass.set_bind_group(0, bg_dil, &[off_dil]);
                                rpass.draw(0..4, 0..1);
                                *draw_calls += 1;
                            }
                            self.record_render_pass();

                            // Step 2: Optional separable H/V blur on `half[1]` -> `half[0]` -> `half[1]`.
                            if half_kernel.radius > 0 {
                                self.ensure_blur_pipeline(device);
                                let off_bh = self.stage_post_slot(
                                    device,
                                    queue,
                                    post_slot_cursor,
                                    build_blur_uniform([hw as f32, hh as f32], half_kernel, 0),
                                );
                                self.ensure_post_bg(device, half1_key, half1_key);
                                let bg_bh = &self.cached_post_bgs[&(half1_key, half1_key)];
                                {
                                    let half0_view = &self
                                        .filter_half_targets
                                        .as_ref()
                                        .expect("filter_half_targets ensured")[0]
                                        .view;
                                    let mut rpass =
                                        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                            label: Some("dmrun_filter_shadow_half_dil_blur_h"),
                                            color_attachments: &[Some(
                                                wgpu::RenderPassColorAttachment {
                                                    view: half0_view,
                                                    resolve_target: None,
                                                    ops: wgpu::Operations {
                                                        load: wgpu::LoadOp::Clear(
                                                            wgpu::Color::TRANSPARENT,
                                                        ),
                                                        store: wgpu::StoreOp::Store,
                                                    },
                                                },
                                            )],
                                            depth_stencil_attachment: None,
                                            timestamp_writes: None,
                                            occlusion_query_set: None,
                                        });
                                    rpass.set_pipeline(
                                        self.blur_pipeline
                                            .as_ref()
                                            .expect("blur_pipeline ensured"),
                                    );
                                    rpass.set_bind_group(0, bg_bh, &[off_bh]);
                                    rpass.draw(0..4, 0..1);
                                    *draw_calls += 1;
                                }
                                self.record_render_pass();

                                let off_bv = self.stage_post_slot(
                                    device,
                                    queue,
                                    post_slot_cursor,
                                    build_blur_uniform([hw as f32, hh as f32], half_kernel, 1),
                                );
                                self.ensure_post_bg(device, half0_key, half0_key);
                                let bg_bv = &self.cached_post_bgs[&(half0_key, half0_key)];
                                {
                                    let half1_view = &self
                                        .filter_half_targets
                                        .as_ref()
                                        .expect("filter_half_targets ensured")[1]
                                        .view;
                                    let mut rpass =
                                        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                            label: Some("dmrun_filter_shadow_half_dil_blur_v"),
                                            color_attachments: &[Some(
                                                wgpu::RenderPassColorAttachment {
                                                    view: half1_view,
                                                    resolve_target: None,
                                                    ops: wgpu::Operations {
                                                        load: wgpu::LoadOp::Clear(
                                                            wgpu::Color::TRANSPARENT,
                                                        ),
                                                        store: wgpu::StoreOp::Store,
                                                    },
                                                },
                                            )],
                                            depth_stencil_attachment: None,
                                            timestamp_writes: None,
                                            occlusion_query_set: None,
                                        });
                                    rpass.set_pipeline(
                                        self.blur_pipeline
                                            .as_ref()
                                            .expect("blur_pipeline ensured"),
                                    );
                                    rpass.set_bind_group(0, bg_bv, &[off_bv]);
                                    rpass.draw(0..4, 0..1);
                                    *draw_calls += 1;
                                }
                                self.record_render_pass();
                            }
                            half1_key
                        } else {
                            let mut u_h =
                                build_drop_shadow_uniform(logical_size, f, half_kernel, 3, None);
                            u_h.p1[1] = 1.0 / (hw.max(1) as f32);
                            u_h.p1[2] = if out_h > hh.saturating_mul(2) {
                                0.25 / (hh.max(1) as f32)
                            } else {
                                0.0
                            };
                            let off_h =
                                self.stage_post_slot(device, queue, post_slot_cursor, u_h);
                            self.ensure_post_bg_linear(device, src_key, src_key);
                            let bg_h = &self.cached_post_linear_bgs[&(src_key, src_key)];
                            {
                                let half0_view = &self
                                    .filter_half_targets
                                    .as_ref()
                                    .expect("filter_half_targets ensured")[0]
                                    .view;
                                let mut rpass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("dmrun_filter_shadow_half_h"),
                                        color_attachments: &[Some(
                                            wgpu::RenderPassColorAttachment {
                                                view: half0_view,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(
                                                        wgpu::Color::TRANSPARENT,
                                                    ),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            },
                                        )],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                rpass.set_pipeline(
                                    self.drop_shadow_pipeline
                                        .as_ref()
                                        .expect("drop_shadow_pipeline ensured"),
                                );
                                rpass.set_bind_group(0, bg_h, &[off_h]);
                                rpass.draw(0..4, 0..1);
                                *draw_calls += 1;
                            }
                            self.record_render_pass();

                            if half_kernel.radius > 0 {
                                self.ensure_blur_pipeline(device);
                                let off_v = self.stage_post_slot(
                                    device,
                                    queue,
                                    post_slot_cursor,
                                    build_blur_uniform([hw as f32, hh as f32], half_kernel, 1),
                                );
                                self.ensure_post_bg(device, half0_key, half0_key);
                                let bg_v = &self.cached_post_bgs[&(half0_key, half0_key)];
                                let half1_view = &self
                                    .filter_half_targets
                                    .as_ref()
                                    .expect("filter_half_targets ensured")[1]
                                    .view;
                                let mut rpass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("dmrun_filter_shadow_half_v"),
                                        color_attachments: &[Some(
                                            wgpu::RenderPassColorAttachment {
                                                view: half1_view,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(
                                                        wgpu::Color::TRANSPARENT,
                                                    ),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            },
                                        )],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                rpass.set_pipeline(
                                    self.blur_pipeline
                                        .as_ref()
                                        .expect("blur_pipeline ensured"),
                                );
                                rpass.set_bind_group(0, bg_v, &[off_v]);
                                rpass.draw(0..4, 0..1);
                                drop(rpass);
                                *draw_calls += 1;
                                self.record_render_pass();
                                half1_key
                            } else {
                                half0_key
                            }
                        };

                        let off_comp = self.stage_post_slot(
                            device,
                            queue,
                            post_slot_cursor,
                            build_drop_shadow_uniform(logical_size, f, half_kernel, 4, None),
                        );
                        self.ensure_post_bg_linear(device, blur_out_key, src_key);
                        let (load_op_c, clear_plan_c) = prepare_slot_clear_mode(
                            &mut mp.slot_dirty_rect,
                            alt,
                            scissor,
                            out_w,
                            out_h,
                        );
                        let clear_pipe_c = clear_plan_c
                            .needs_pipe()
                            .then(|| self.ensure_clear_transparent_pipeline(device));
                        let bg_c = &self.cached_post_linear_bgs[&(blur_out_key, src_key)];
                        {
                            let mut rpass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("dmrun_filter_shadow_half_comp"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: &self.plane_targets[alt].view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: load_op_c,
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                            let had_clear_c =
                                apply_clear_plan(&clear_plan_c, clear_pipe_c.as_ref(), &mut rpass);
                            rpass.set_pipeline(
                                self.drop_shadow_pipeline
                                    .as_ref()
                                    .expect("drop_shadow_pipeline ensured"),
                            );
                            rpass.set_bind_group(0, bg_c, &[off_comp]);
                            draw_quad_scissored(
                                &mut rpass,
                                scissor,
                                had_clear_c,
                                out_w,
                                out_h,
                                draw_calls,
                            );
                        }
                        self.record_render_pass();
                        cur = alt;
                        continue;
                    }

                    let kernel = drop_shadow_kernel(size, texels_per_pixel);
                    // Clamp full-res dilation radius strictly to <= 6 px (matching WGSL `mode == 0`)
                    // so worst-case dilation never exceeds Windows' 2s GPU TDR timeout.
                    let full_dilate_r = dilate_r.min(FULL_RES_MAX_DROP_SHADOW_DILATE_R);

                    // Optional Pass 0: Circular alpha dilation (`cur` -> `s2`)
                    let blur_in = if full_dilate_r > 0 {
                        let off_d = self.stage_post_slot(
                            device,
                            queue,
                            post_slot_cursor,
                            build_drop_shadow_uniform(
                                logical_size,
                                f,
                                kernel,
                                0,
                                Some(full_dilate_r),
                            ),
                        );
                        self.ensure_post_bg(device, src_key, src_key);
                        let (load_op_d, clear_plan_d) = prepare_slot_clear_mode(
                            &mut mp.slot_dirty_rect,
                            s2,
                            scissor,
                            out_w,
                            out_h,
                        );
                        let clear_pipe_d = clear_plan_d
                            .needs_pipe()
                            .then(|| self.ensure_clear_transparent_pipeline(device));
                        let bg_d = &self.cached_post_bgs[&(src_key, src_key)];
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_filter_shadow_dilate"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.plane_targets[s2].view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: load_op_d,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        let had_clear_d =
                            apply_clear_plan(&clear_plan_d, clear_pipe_d.as_ref(), &mut rpass);
                        rpass.set_pipeline(
                            self.drop_shadow_pipeline
                                .as_ref()
                                .expect("drop_shadow_pipeline ensured"),
                        );
                        rpass.set_bind_group(0, bg_d, &[off_d]);
                        draw_quad_scissored(
                            &mut rpass,
                            scissor,
                            had_clear_d,
                            out_w,
                            out_h,
                            draw_calls,
                        );
                        drop(rpass);
                        self.record_render_pass();
                        BgTexKey::PlaneTarget(s2)
                    } else {
                        src_key
                    };

                    // Pass 1: Horizontal alpha blur (`blur_in` -> `s3`)
                    let off_h = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_drop_shadow_uniform(logical_size, f, kernel, 1, None),
                    );
                    self.ensure_post_bg(device, blur_in, src_key);
                    let (load_op_h, clear_plan_h) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        s3,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe_h = clear_plan_h
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg_h = &self.cached_post_bgs[&(blur_in, src_key)];
                    {
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_filter_shadow_h"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.plane_targets[s3].view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: load_op_h,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        let had_clear_h =
                            apply_clear_plan(&clear_plan_h, clear_pipe_h.as_ref(), &mut rpass);
                        rpass.set_pipeline(
                            self.drop_shadow_pipeline
                                .as_ref()
                                .expect("drop_shadow_pipeline ensured"),
                        );
                        rpass.set_bind_group(0, bg_h, &[off_h]);
                        draw_quad_scissored(
                            &mut rpass,
                            scissor,
                            had_clear_h,
                            out_w,
                            out_h,
                            draw_calls,
                        );
                    }
                    self.record_render_pass();

                    // Pass 2: Vertical alpha blur + offset + composite behind `aux = cur` (`s3`, `cur` -> `alt`)
                    let off_v = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_drop_shadow_uniform(logical_size, f, kernel, 2, None),
                    );
                    let s3_key = BgTexKey::PlaneTarget(s3);
                    self.ensure_post_bg(device, s3_key, src_key);
                    let (load_op_v, clear_plan_v) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe_v = clear_plan_v
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg_v = &self.cached_post_bgs[&(s3_key, src_key)];
                    {
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_filter_shadow_v_comp"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.plane_targets[alt].view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: load_op_v,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        let had_clear_v =
                            apply_clear_plan(&clear_plan_v, clear_pipe_v.as_ref(), &mut rpass);
                        rpass.set_pipeline(
                            self.drop_shadow_pipeline
                                .as_ref()
                                .expect("drop_shadow_pipeline ensured"),
                        );
                        rpass.set_bind_group(0, bg_v, &[off_v]);
                        draw_quad_scissored(
                            &mut rpass,
                            scissor,
                            had_clear_v,
                            out_w,
                            out_h,
                            draw_calls,
                        );
                    }
                    self.record_render_pass();
                    cur = alt;
                }
                "outline" => {
                    if f.size.is_some_and(|s| !s.is_finite() || s <= 0.0) {
                        continue;
                    }
                    let offset = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_outline_uniform(logical_size, f),
                    );
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_outline_pipeline(device);
                    self.ensure_post_bg(device, src_key, src_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg = &self.cached_post_bgs[&(src_key, src_key)];
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dmrun_filter_outline"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.plane_targets[alt].view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                    rpass.set_pipeline(
                        self.outline_pipeline
                            .as_ref()
                            .expect("outline_pipeline ensured"),
                    );
                    rpass.set_bind_group(0, bg, &[offset]);
                    draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                    drop(rpass);
                    self.record_render_pass();
                    cur = alt;
                }
                "bloom" => {
                    if f.alpha.is_some_and(|a| a <= 0.) {
                        continue;
                    }
                    let thresh = parse_bloom_threshold(f);
                    let (hw, hh) = self.ensure_filter_half_targets(device, logical_size);
                    let down_ratio = (hw as f32 / logical_size[0].max(1.0))
                        .min(hh as f32 / logical_size[1].max(1.0))
                        .clamp(0.15, 1.0);
                    let extract_r = f.offset.unwrap_or(0.0).max(0.).round().min(12.0);
                    let kernel = compute_gaussian_kernel(f.size.unwrap_or(1.0) * 0.5 * down_ratio);
                    let glow_alpha = (f.alpha.unwrap_or(255.0) / 255.0).clamp(0.0, 1.0);
                    let glow_only = (f.flags.unwrap_or(0) & 1) != 0;
                    let src_key = BgTexKey::PlaneTarget(cur);
                    let half0_key = BgTexKey::FilterHalf(0);
                    let half1_key = BgTexKey::FilterHalf(1);
                    let scale_rect_to_half = |[sx, sy, sw, sh]: [u32; 4]| -> Option<[u32; 4]> {
                        let rx = hw as f32 / out_w as f32;
                        let ry = hh as f32 / out_h as f32;
                        let hx0 = ((sx as f32) * rx).floor().max(0.0) as u32;
                        let hy0 = ((sy as f32) * ry).floor().max(0.0) as u32;
                        let hx1 = ((((sx + sw) as f32) * rx).ceil() as u32)
                            .saturating_add(1)
                            .min(hw);
                        let hy1 = ((((sy + sh) as f32) * ry).ceil() as u32)
                            .saturating_add(1)
                            .min(hh);
                        let hx0 = hx0.saturating_sub(1).min(hx1);
                        let hy0 = hy0.saturating_sub(1).min(hy1);
                        let hsw = hx1.saturating_sub(hx0);
                        let hsh = hy1.saturating_sub(hy0);
                        (hsw > 0 && hsh > 0).then_some([hx0, hy0, hsw, hsh])
                    };
                    let mut half_rects_storage: Vec<[u32; 4]> = Vec::new();
                    let half_mode = match scissor {
                        ScissorMode::Full => ScissorMode::Full,
                        ScissorMode::Single(r) => ScissorMode::from_opt(scale_rect_to_half(r)),
                        ScissorMode::Batch {
                            rects,
                            use_union_draw,
                            ..
                        } => {
                            half_rects_storage.reserve(rects.len());
                            let mut h_union = [0u32; 4];
                            let mut h_sum = 0u64;
                            let mut h_max = 0u64;
                            for &r in rects {
                                if let Some(hr) = scale_rect_to_half(r) {
                                    let area = u64::from(hr[2]).saturating_mul(u64::from(hr[3]));
                                    h_union = union_scissor(h_union, hr);
                                    h_sum = h_sum.saturating_add(area);
                                    h_max = h_max.max(area);
                                    half_rects_storage.push(hr);
                                }
                            }
                            if half_rects_storage.is_empty() {
                                ScissorMode::Full
                            } else {
                                ScissorMode::Batch {
                                    union: h_union,
                                    rects: &half_rects_storage,
                                    use_union_draw,
                                    sum_area: h_sum,
                                    max_rect_area: h_max,
                                }
                            }
                        }
                    };
                    self.ensure_bloom_extract_pipeline(device);
                    self.ensure_bloom_composite_pipeline(device);
                    if kernel.radius > 0 {
                        self.ensure_blur_pipeline(device);
                    }

                    // Pass 0: Threshold + circular extract into half-res target (`cur` -> `half[0]`)
                    let off_ext = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        PostUniformRaw {
                            logical_size,
                            offset_xy: [0.0, 0.0],
                            p0: [thresh[0], thresh[1], thresh[2], extract_r],
                            p1: [0.0; 4],
                            color: [1.0; 4],
                        },
                    );
                    self.ensure_post_bg(device, src_key, src_key);
                    let bg_ext = &self.cached_post_bgs[&(src_key, src_key)];
                    {
                        let half_view = &self
                            .filter_half_targets
                            .as_ref()
                            .expect("filter_half_targets ensured")[0]
                            .view;
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_filter_bloom_extract"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: half_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(
                            self.bloom_extract_pipeline
                                .as_ref()
                                .expect("bloom_extract_pipeline ensured"),
                        );
                        rpass.set_bind_group(0, bg_ext, &[off_ext]);
                        draw_quad_scissored(&mut rpass, half_mode, false, hw, hh, draw_calls);
                    }
                    self.record_render_pass();

                    // Pass 1 & 2: Separable Gaussian blur on compact half-res targets (`half[0]` -> `half[1]` -> `half[0]`)
                    if kernel.radius > 0 {
                        let off_h = self.stage_post_slot(
                            device,
                            queue,
                            post_slot_cursor,
                            build_blur_uniform([hw as f32, hh as f32], kernel, 0),
                        );
                        self.ensure_post_bg(device, half0_key, half0_key);
                        let bg_h = &self.cached_post_bgs[&(half0_key, half0_key)];
                        {
                            let half1_view = &self
                                .filter_half_targets
                                .as_ref()
                                .expect("filter_half_targets ensured")[1]
                                .view;
                            let mut rpass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("dmrun_filter_bloom_h"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: half1_view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                            rpass.set_pipeline(
                                self.blur_pipeline.as_ref().expect("blur_pipeline ensured"),
                            );
                            rpass.set_bind_group(0, bg_h, &[off_h]);
                            draw_quad_scissored(&mut rpass, half_mode, false, hw, hh, draw_calls);
                        }
                        self.record_render_pass();
                        let off_v = self.stage_post_slot(
                            device,
                            queue,
                            post_slot_cursor,
                            build_blur_uniform([hw as f32, hh as f32], kernel, 1),
                        );
                        self.ensure_post_bg(device, half1_key, half1_key);
                        let bg_v = &self.cached_post_bgs[&(half1_key, half1_key)];
                        {
                            let half0_view = &self
                                .filter_half_targets
                                .as_ref()
                                .expect("filter_half_targets ensured")[0]
                                .view;
                            let mut rpass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("dmrun_filter_bloom_v"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: half0_view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                            rpass.set_pipeline(
                                self.blur_pipeline.as_ref().expect("blur_pipeline ensured"),
                            );
                            rpass.set_bind_group(0, bg_v, &[off_v]);
                            draw_quad_scissored(&mut rpass, half_mode, false, hw, hh, draw_calls);
                        }
                        self.record_render_pass();
                    }

                    // Pass 3: Additive bilinear-upsampled bloom composite (`half[0]` over `aux = cur` -> `alt`)
                    let off_comp = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        PostUniformRaw {
                            logical_size,
                            offset_xy: [0.0, 0.0],
                            p0: [glow_alpha, if glow_only { 1.0 } else { 0.0 }, 0.0, 0.0],
                            p1: [0.0; 4],
                            color: [1.0; 4],
                        },
                    );
                    self.ensure_post_bg_linear(device, half0_key, src_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg_c = &self.cached_post_linear_bgs[&(half0_key, src_key)];
                    {
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("dmrun_filter_bloom_comp"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.plane_targets[alt].view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: load_op,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        let had_clear =
                            apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                        rpass.set_pipeline(
                            self.bloom_composite_pipeline
                                .as_ref()
                                .expect("bloom_composite_pipeline ensured"),
                        );
                        rpass.set_bind_group(0, bg_c, &[off_comp]);
                        draw_quad_scissored(
                            &mut rpass,
                            scissor,
                            had_clear,
                            out_w,
                            out_h,
                            draw_calls,
                        );
                    }
                    self.record_render_pass();
                    cur = alt;
                }
                "displace" => {
                    let (mask_res, mask_shift): (Option<(BgTexKey, [f32; 2])>, [f32; 2]) =
                        if let Some(rs) = f.render_source.as_deref().filter(|s| !s.is_empty()) {
                            let shift = mp
                                .named_target_pivots
                                .get(rs)
                                .copied()
                                .map_or([0.0, 0.0], |src_pivot| {
                                    sprite_source_filter_shift(
                                        logical_size,
                                        filter_origin,
                                        src_pivot,
                                    )
                                });
                            (
                                resolve_named_target_slot(mp, rs)
                                    .map(|slot| (BgTexKey::PlaneTarget(slot), logical_size)),
                                shift,
                            )
                        } else if let Some(icon) = f.icon.as_deref().filter(|s| !s.is_empty()) {
                            (
                                self.ensure_filter_icon_texture(device, queue, assets, icon),
                                origin_shift,
                            )
                        } else {
                            (None, [0.0, 0.0])
                        };
                    let Some((mask_key, mask_size)) = mask_res else {
                        continue;
                    };
                    let offset = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_displace_uniform(logical_size, f, mask_size, mask_shift),
                    );
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_displace_pipeline(device);
                    self.ensure_post_bg_linear(device, src_key, mask_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg = &self.cached_post_linear_bgs[&(src_key, mask_key)];
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dmrun_filter_displace"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.plane_targets[alt].view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                    rpass.set_pipeline(
                        self.displace_pipeline
                            .as_ref()
                            .expect("displace_pipeline ensured"),
                    );
                    rpass.set_bind_group(0, bg, &[offset]);
                    draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                    drop(rpass);
                    self.record_render_pass();
                    cur = alt;
                }
                "wave" => {
                    let offset = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_wave_uniform(logical_size, f, origin_shift),
                    );
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_wave_pipeline(device);
                    self.ensure_post_bg_linear(device, src_key, src_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg = &self.cached_post_linear_bgs[&(src_key, src_key)];
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dmrun_filter_wave"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.plane_targets[alt].view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                    rpass.set_pipeline(self.wave_pipeline.as_ref().expect("wave_pipeline ensured"));
                    rpass.set_bind_group(0, bg, &[offset]);
                    draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                    drop(rpass);
                    self.record_render_pass();
                    cur = alt;
                }
                "ripple" => {
                    let offset = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_ripple_uniform(logical_size, f, origin_shift),
                    );
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_ripple_pipeline(device);
                    self.ensure_post_bg_linear(device, src_key, src_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg = &self.cached_post_linear_bgs[&(src_key, src_key)];
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dmrun_filter_ripple"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.plane_targets[alt].view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                    rpass.set_pipeline(
                        self.ripple_pipeline
                            .as_ref()
                            .expect("ripple_pipeline ensured"),
                    );
                    rpass.set_bind_group(0, bg, &[offset]);
                    draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                    drop(rpass);
                    self.record_render_pass();
                    cur = alt;
                }
                "rays" => {
                    let offset = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_rays_uniform(logical_size, f, is_plane, origin_shift),
                    );
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_rays_pipeline(device);
                    self.ensure_post_bg(device, src_key, src_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg = &self.cached_post_bgs[&(src_key, src_key)];
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dmrun_filter_rays"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.plane_targets[alt].view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                    rpass.set_pipeline(self.rays_pipeline.as_ref().expect("rays_pipeline ensured"));
                    rpass.set_bind_group(0, bg, &[offset]);
                    draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                    drop(rpass);
                    self.record_render_pass();
                    cur = alt;
                }
                "layer" => {
                    let (layer_res, layer_shift): (Option<(BgTexKey, [f32; 2])>, [f32; 2]) =
                        if let Some(rs) = f.render_source.as_deref().filter(|s| !s.is_empty()) {
                            let shift = mp
                                .named_target_pivots
                                .get(rs)
                                .copied()
                                .map_or([0.0, 0.0], |src_pivot| {
                                    sprite_source_layer_shift(
                                        logical_size,
                                        filter_origin,
                                        src_pivot,
                                        f.transform,
                                    )
                                });
                            (
                                resolve_named_target_slot(mp, rs)
                                    .map(|slot| (BgTexKey::PlaneTarget(slot), logical_size)),
                                shift,
                            )
                        } else if let Some(icon) = f.icon.as_deref().filter(|s| !s.is_empty()) {
                            (
                                self.ensure_filter_icon_texture(device, queue, assets, icon),
                                origin_shift,
                            )
                        } else {
                            (None, [0.0, 0.0])
                        };
                    let Some((layer_key, layer_size)) = layer_res else {
                        continue;
                    };
                    let offset = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_layer_filter_uniform(logical_size, f, layer_size, layer_shift),
                    );
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_layer_filter_pipeline(device);
                    self.ensure_post_bg_linear(device, src_key, layer_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg = &self.cached_post_linear_bgs[&(src_key, layer_key)];
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dmrun_filter_layer"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.plane_targets[alt].view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                    rpass.set_pipeline(
                        self.layer_filter_pipeline
                            .as_ref()
                            .expect("layer_filter_pipeline ensured"),
                    );
                    rpass.set_bind_group(0, bg, &[offset]);
                    draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                    drop(rpass);
                    self.record_render_pass();
                    cur = alt;
                }
                "angular_blur" | "radial_blur" | "motion_blur" => {
                    let mode = match kind {
                        "angular_blur" => 0,
                        "radial_blur" => 1,
                        _ => 2,
                    };
                    let offset = self.stage_post_slot(
                        device,
                        queue,
                        post_slot_cursor,
                        build_directional_blur_uniform(logical_size, f, mode, origin_shift),
                    );
                    let src_key = BgTexKey::PlaneTarget(cur);
                    self.ensure_directional_blur_pipeline(device);
                    self.ensure_post_bg_linear(device, src_key, src_key);
                    let (load_op, clear_plan) = prepare_slot_clear_mode(
                        &mut mp.slot_dirty_rect,
                        alt,
                        scissor,
                        out_w,
                        out_h,
                    );
                    let clear_pipe = clear_plan
                        .needs_pipe()
                        .then(|| self.ensure_clear_transparent_pipeline(device));
                    let bg = &self.cached_post_linear_bgs[&(src_key, src_key)];
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dmrun_filter_dir_blur"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.plane_targets[alt].view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    let had_clear = apply_clear_plan(&clear_plan, clear_pipe.as_ref(), &mut rpass);
                    rpass.set_pipeline(
                        self.directional_blur_pipeline
                            .as_ref()
                            .expect("directional_blur_pipeline ensured"),
                    );
                    rpass.set_bind_group(0, bg, &[offset]);
                    draw_quad_scissored(&mut rpass, scissor, had_clear, out_w, out_h, draw_calls);
                    drop(rpass);
                    self.record_render_pass();
                    cur = alt;
                }
                _ => {}
            }
        }

        Some(cur)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_slot_clear_reuses_small_dirty_rect_and_falls_back_on_first_or_large_use() {
        let mut dirty: Vec<SlotDirty> = Vec::new();
        let (w, h) = (1000, 1000);

        // First use of slot 2 in a frame must perform a full LoadOp::Clear.
        let (op1, plan1) = prepare_slot_clear(&mut dirty, 2, Some([10, 20, 64, 64]), w, h);
        assert!(matches!(op1, wgpu::LoadOp::Clear(_)));
        assert_eq!(plan1, ClearPlan::HardwareClear);

        // Second small scissored use clears ONLY the previous 64x64 dirty rect in-pass.
        let (op2, plan2) = prepare_slot_clear(&mut dirty, 2, Some([300, 400, 80, 80]), w, h);
        assert!(matches!(op2, wgpu::LoadOp::Load));
        assert_eq!(plan2, ClearPlan::SingleRect([10, 20, 64, 64]));

        // Expanding dirty rect with a second draw widens what the next reuse clears.
        expand_slot_dirty(&mut dirty, 2, Some([350, 450, 50, 50]));
        let (op3, plan3) = prepare_slot_clear(&mut dirty, 2, Some([100, 100, 32, 32]), w, h);
        assert!(matches!(op3, wgpu::LoadOp::Load));
        assert_eq!(plan3, ClearPlan::SingleRect([300, 400, 100, 100]));

        // Large dirty rect (>25% of viewport) falls back to hardware LoadOp::Clear.
        mark_slot_full_dirty(&mut dirty, 2);
        let (op4, plan4) = prepare_slot_clear(&mut dirty, 2, Some([10, 10, 32, 32]), w, h);
        assert!(matches!(op4, wgpu::LoadOp::Clear(_)));
        assert_eq!(plan4, ClearPlan::HardwareClear);

        // Unscissored draw always does LoadOp::Clear and marks the full texture dirty.
        let (op5, plan5) = prepare_slot_clear(&mut dirty, 2, None, w, h);
        assert!(matches!(op5, wgpu::LoadOp::Clear(_)));
        assert_eq!(plan5, ClearPlan::HardwareClear);
        assert_eq!(dirty[2], SlotDirty::Full);
    }

    #[test]
    fn prepare_slot_clear_mode_tracks_multi_rect_batches() {
        let mut dirty: Vec<SlotDirty> = Vec::new();
        let (w, h) = (1000, 1000);
        let small_rects = [[10, 10, 48, 48], [500, 500, 48, 48], [900, 100, 48, 48]];
        let small_sum: u64 = small_rects
            .iter()
            .map(|r| u64::from(r[2]) * u64::from(r[3]))
            .sum();
        let batch_small = ScissorMode::Batch {
            union: [10, 10, 938, 538],
            rects: &small_rects,
            use_union_draw: false,
            sum_area: small_sum,
            max_rect_area: 48 * 48,
        };
        // First use clears full target, records Multi dirty list.
        let (op1, plan1) = prepare_slot_clear_mode(&mut dirty, 0, batch_small, w, h);
        assert!(matches!(op1, wgpu::LoadOp::Clear(_)));
        assert_eq!(plan1, ClearPlan::HardwareClear);
        assert!(matches!(dirty[0], SlotDirty::Multi(ref v) if v.len() == 3));

        // Next scissored use clears ONLY those 3 tiny rects in-pass (LoadOp::Load).
        let (op2, plan2) = prepare_slot_clear(&mut dirty, 0, Some([200, 200, 32, 32]), w, h);
        assert!(matches!(op2, wgpu::LoadOp::Load));
        assert_eq!(plan2, ClearPlan::MultiRects(small_rects.to_vec()));

        // A multi-rect batch whose total area exceeds 25% of viewport marks SlotDirty::Full
        // and falls back to hardware LoadOp::Clear on the next write.
        let huge_rects = [[0, 0, 600, 500], [600, 500, 400, 500]];
        let huge_sum: u64 = huge_rects
            .iter()
            .map(|r| u64::from(r[2]) * u64::from(r[3]))
            .sum();
        let batch_huge = ScissorMode::Batch {
            union: [0, 0, 1000, 1000],
            rects: &huge_rects,
            use_union_draw: false,
            sum_area: huge_sum,
            max_rect_area: 600 * 500,
        };
        let _ = prepare_slot_clear_mode(&mut dirty, 0, batch_huge, w, h);
        assert_eq!(dirty[0], SlotDirty::Full);
        let (op3, plan3) = prepare_slot_clear(&mut dirty, 0, Some([10, 10, 32, 32]), w, h);
        assert!(matches!(op3, wgpu::LoadOp::Clear(_)));
        assert_eq!(plan3, ClearPlan::HardwareClear);
    }

    fn dummy_sprite(x: f32, y: f32) -> SpriteInstanceCompact {
        SpriteInstanceCompact {
            pos_size: [x, y, 32.0, 32.0],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            affine_abcd: [1.0, 0.0, 0.0, 1.0],
            clip_rect: [0.0; 4],
            tint_rgba: 0xFFFF_FFFF,
            atlas_layer: 0,
            cm_index: 0,
            alpha_bits: 1.0f32.to_bits(),
        }
    }

    #[test]
    fn inline_simple_sprite_targets_flattens_emissive_blockers_and_starlight_add() {
        let masters: HashMap<i32, Arc<PlaneMasterInfo>> = HashMap::new();
        let mut instances = vec![
            dummy_sprite(32.0, 64.0),  // 0: world sprite before blocker
            dummy_sprite(64.0, 64.0),  // 1: emissive blocker producer `[0x42]`
            dummy_sprite(96.0, 64.0),  // 2: world sprite after blocker
            dummy_sprite(0.0, 0.0),    // 3: `*space_overlay_target0` starlight producer
        ];
        let mut scratch = InlineTargetScratch::default();
        let mut cms = vec![ColorMatrixGpu::identity()];
        let blocker_cm = ColorMatrixGpu {
            cm0: [0.0; 4],
            cm1: [0.0; 4],
            cm2: [0.0; 4],
            cm3: [0.0, 0.0, 0.0, 1.0],
            cm_offset: [0.0; 4],
        };

        let mut plane_items: HashMap<i32, Vec<PlaneDrawItem>> = HashMap::new();
        plane_items.insert(
            -4,
            vec![
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 0..1 },
                PlaneDrawItem::Group(Box::new(PlaneGroupItem {
                    alpha: 1.0,
                    blend: 0,
                    composed_cm: None,
                    transform: None,
                    pivot: [80.0, 80.0],
                    filters: None,
                    target: Some("[0x42]".into()),
                    origin_xy: [64.0, 64.0],
                    items: vec![PlaneDrawItem::Sprites { blend_bucket: 0, range: 1..2 }],
                })),
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 2..3 },
            ],
        );
        plane_items.insert(
            -46,
            vec![PlaneDrawItem::Relay {
                source_target: "[0x42]".into(),
                blend: 0,
                alpha: 1.0,
                composed_cm: Some(ColorRun::one(blocker_cm)),
                offset_xy: [64.0, 64.0],
                pivot: [80.0, 80.0],
                transform: None,
                is_fullscreen: false,
            }],
        );
        plane_items.insert(
            10,
            vec![
                PlaneDrawItem::Group(Box::new(PlaneGroupItem {
                    alpha: 1.0,
                    blend: 2, // BLEND_ADD starlight object
                    composed_cm: None,
                    transform: None,
                    pivot: [16.0, 16.0],
                    filters: None,
                    target: Some("*space_overlay_target0".into()),
                    origin_xy: [0.0, 0.0],
                    items: vec![PlaneDrawItem::Sprites { blend_bucket: 1, range: 3..4 }],
                })),
                PlaneDrawItem::Relay {
                    source_target: "*space_overlay_target0".into(),
                    blend: 2,
                    alpha: 0.75,
                    composed_cm: None,
                    offset_xy: [128.0, 160.0],
                    pivot: [16.0, 16.0],
                    transform: None,
                    is_fullscreen: false,
                },
                PlaneDrawItem::Relay {
                    source_target: "*space_overlay_target0".into(),
                    blend: 2,
                    alpha: 0.5,
                    composed_cm: None,
                    offset_xy: [160.0, 160.0],
                    pivot: [16.0, 16.0],
                    transform: None,
                    is_fullscreen: false,
                },
            ],
        );

        assert!(inline_simple_sprite_targets_impl(
            &masters,
            &mut plane_items,
            &mut instances,
            &mut cms,
            &mut scratch,
        ));

        // Plane -4 merged all 3 sprites into 1 contiguous instanced draw!
        assert_eq!(plane_items[&-4].len(), 1);
        assert!(matches!(plane_items[&-4][0], PlaneDrawItem::Sprites { blend_bucket: 0, ref range } if range.len() == 3));
        // Plane -46 converted `[0x42]` relay into 1 sprite instance carrying `blocker_cm`!
        assert_eq!(plane_items[&-46].len(), 1);
        let PlaneDrawItem::Sprites { range: em_r, .. } = &plane_items[&-46][0] else {
            panic!("expected inlined emissive blocker sprite");
        };
        assert_eq!(em_r.len(), 1);
        assert!(instances[em_r.start as usize].cm_index > 0);
        // Plane 10 dropped the `*` producer and coalesced both BLEND_ADD starlight relays into 1 batch!
        assert_eq!(plane_items[&10].len(), 1);
        let PlaneDrawItem::Sprites { blend_bucket: st_b, range: st_r } = &plane_items[&10][0] else {
            panic!("expected coalesced starlight batch");
        };
        assert_eq!(*st_b, 1);
        assert_eq!(st_r.len(), 2);
        assert_eq!(instances[st_r.start as usize].pos_size[0], 128.0);
        assert_eq!(instances[st_r.start as usize + 1].pos_size[0], 160.0);
    }

    #[test]
    fn inline_simple_sprite_targets_keeps_filter_referenced_targets_offscreen() {
        let mut masters: HashMap<i32, Arc<PlaneMasterInfo>> = HashMap::new();
        masters.insert(
            22,
            Arc::new(PlaneMasterInfo {
                pixel_scale: false,
                plane_id: 22,
                render_target: None,
                blend_mode: 0,
                alpha: 1.0,
                color: None,
                transform: None,
                filters: vec![AppearanceFilter {
                    filter_type: Some("alpha".into()),
                    render_source: Some("*mask_target".into()),
                    ..Default::default()
                }],
            }),
        );
        let mut instances = vec![dummy_sprite(0.0, 0.0)];
        let mut scratch = InlineTargetScratch::default();
        let mut cms = vec![ColorMatrixGpu::identity()];
        let mut plane_items: HashMap<i32, Vec<PlaneDrawItem>> = HashMap::new();
        plane_items.insert(
            1,
            vec![PlaneDrawItem::Group(Box::new(PlaneGroupItem {
                alpha: 1.0,
                blend: 0,
                composed_cm: None,
                transform: None,
                pivot: [16.0, 16.0],
                filters: None,
                target: Some("*mask_target".into()),
                origin_xy: [0.0, 0.0],
                items: vec![PlaneDrawItem::Sprites { blend_bucket: 0, range: 0..1 }],
            }))],
        );

        assert!(!inline_simple_sprite_targets_impl(
            &masters,
            &mut plane_items,
            &mut instances,
            &mut cms,
            &mut scratch,
        ));
        assert!(matches!(plane_items[&1][0], PlaneDrawItem::Group(_)));
    }

    #[test]
    fn assign_sprite_target_slots_prioritizes_filter_masks_past_low_tier_soft_cap() {
        let budget = PlaneSlotBudget::for_tier(GpuMemoryTier::Low, true, 2);
        let mut mp = MultiPlaneScratch::default();
        mp.live.insert(-4);
        mp.live.insert(-3);
        mp.sprite_target_names.insert("*HoloScanline 0".into());
        mp.sprite_target_names.insert("HOLOGRAM 0".into());
        mp.target_to_plane.insert("*HoloScanline 0".into(), -4);
        mp.target_to_plane.insert("HOLOGRAM 0".into(), -3);
        mp.referenced_source_names.insert("*HoloScanline 0".into());
        mp.referenced_source_names.insert("HOLOGRAM 0".into());
        mp.filter_referenced_source_names
            .insert("*HoloScanline 0".into());

        // Even when multi-Z plane targets already reached `max_sprite_slot_end`, the alpha-mask
        // sprite target `*HoloScanline 0` must still receive a slot while leaving room for depth >= 2.
        let next = assign_sprite_target_slots(&mut mp, budget, budget.max_sprite_slot_end);
        assert_eq!(
            mp.sprite_target_slots.get("*HoloScanline 0").copied(),
            Some(budget.max_sprite_slot_end),
            "filter-referenced *HoloScanline 0 must not be starved by tier soft cap"
        );
        assert!(
            !mp.sprite_target_slots.contains_key("HOLOGRAM 0"),
            "relay-only target stays bounded by tier soft cap"
        );
        let (depth_cap, total_slots) = budget.finalize(next, 2, 4);
        assert!(depth_cap >= 2);
        assert!(total_slots <= budget.hard_ceiling);

        // Even under heavy filter-referenced sprite target pressure, `filter_slot_end` stops
        // `reserved_depth * 3` slots before `max_plane_slot_end` so depth-2 groups are never crowded out.
        let mut mp_full = MultiPlaneScratch::default();
        mp_full.live.insert(-4);
        for idx in 0..8 {
            let name = format!("*Mask{idx}");
            mp_full.sprite_target_names.insert(name.clone());
            mp_full.target_to_plane.insert(name.clone(), -4);
            mp_full.referenced_source_names.insert(name.clone());
            mp_full.filter_referenced_source_names.insert(name);
        }
        let next_full = assign_sprite_target_slots(
            &mut mp_full,
            budget,
            budget.max_plane_slot_end.saturating_sub(8),
        );
        let (depth_full, total_full) = budget.finalize(next_full, 2, 4);
        assert!(
            depth_full >= 2,
            "optional * sprite targets must never crowd out depth-2 nested groups (got depth_cap={depth_full})"
        );
        assert!(total_full <= budget.hard_ceiling);
    }

    #[test]
    fn compute_group_logical_aabb_excludes_star_offscreen_child_targets() {
        let instances = vec![
            dummy_sprite(0.0, 0.0),     // `*HoloScanline 0` shifted to [0..32, 0..32]
            dummy_sprite(240.0, 180.0), // `holo_pad_hologram` at [240..272, 180..212]
        ];
        let holo_group = PlaneGroupItem {
            alpha: 1.0,
            blend: 0,
            composed_cm: None,
            transform: None,
            pivot: [256.0, 196.0],
            filters: Some(Arc::from([AppearanceFilter {
                filter_type: Some("alpha".into()),
                render_source: Some("*HoloScanline 0".into()),
                ..Default::default()
            }])),
            target: Some("HOLOGRAM 0".into()),
            origin_xy: [240.0, 180.0],
            items: vec![
                PlaneDrawItem::Sprites {
                    blend_bucket: 0,
                    range: 1..2,
                },
                PlaneDrawItem::Group(Box::new(PlaneGroupItem {
                    alpha: 1.0,
                    blend: 0,
                    composed_cm: None,
                    transform: None,
                    pivot: [16.0, 16.0],
                    filters: None,
                    target: Some("*HoloScanline 0".into()),
                    origin_xy: [0.0, 0.0],
                    items: vec![PlaneDrawItem::Sprites {
                        blend_bucket: 0,
                        range: 0..1,
                    }],
                })),
            ],
        };
        // `compute_group_logical_aabb` pads by 2px (`[240-2, 180-2, 272+2, 212+2]`); if `*HoloScanline 0`
        // at `[0..32, 0..32]` were not excluded, `min_x/min_y` would collapse to `-2.0`.
        assert_eq!(
            compute_group_logical_aabb(&holo_group, &instances),
            Some([238.0, 178.0, 274.0, 214.0])
        );
    }

    fn make_filtered_group_blend(
        sprite_idx: u32,
        x: f32,
        y: f32,
        blend: u8,
        filters: Arc<[AppearanceFilter]>,
    ) -> PlaneDrawItem {
        PlaneDrawItem::Group(Box::new(PlaneGroupItem {
            alpha: 1.0,
            blend,
            composed_cm: None,
            transform: None,
            pivot: [x + 16.0, y + 16.0],
            filters: Some(filters),
            target: None,
            origin_xy: [x, y],
            items: vec![PlaneDrawItem::Sprites {
                blend_bucket: 0,
                range: sprite_idx..(sprite_idx + 1),
            }],
        }))
    }

    fn make_filtered_group(
        sprite_idx: u32,
        x: f32,
        y: f32,
        filters: Arc<[AppearanceFilter]>,
    ) -> PlaneDrawItem {
        make_filtered_group_blend(sprite_idx, x, y, 0, filters)
    }

    #[test]
    fn filters_are_translation_invariant_rejects_position_dependent_and_mask_filters() {
        let shadow = AppearanceFilter {
            filter_type: Some("drop_shadow".into()),
            size: Some(2.0),
            color: Some(crate::protocol::WireColor::Hex("#ff4400".into())),
            ..Default::default()
        };
        let blur = AppearanceFilter {
            filter_type: Some("blur".into()),
            size: Some(1.5),
            ..Default::default()
        };
        let outline = AppearanceFilter {
            filter_type: Some("outline".into()),
            size: Some(1.0),
            color: Some(crate::protocol::WireColor::Hex("#ffffff".into())),
            ..Default::default()
        };
        let bloom = AppearanceFilter {
            filter_type: Some("bloom".into()),
            size: Some(2.0),
            ..Default::default()
        };
        let alpha_plain = AppearanceFilter {
            filter_type: Some("alpha".into()),
            ..Default::default()
        };
        let color_tint = AppearanceFilter {
            filter_type: Some("color".into()),
            color: Some(crate::protocol::WireColor::Hex("#ff8800".into())),
            ..Default::default()
        };
        assert!(filters_are_translation_invariant(&[shadow]));
        assert!(filters_are_translation_invariant(&[blur, outline, bloom]));
        assert!(filters_are_translation_invariant(&[alpha_plain, color_tint]));
        assert!(!filters_are_translation_invariant(&[]));

        // Position-dependent filters must NEVER be batched.
        for bad_kind in [
            "rays",
            "wave",
            "ripple",
            "angular_blur",
            "radial_blur",
            "motion_blur",
            "displace",
            "layer",
        ] {
            let f = AppearanceFilter {
                filter_type: Some(bad_kind.into()),
                ..Default::default()
            };
            assert!(
                !filters_are_translation_invariant(&[f]),
                "{bad_kind} must NOT be classified as translation-invariant"
            );
        }

        // Alpha filter referencing an icon or render_source is position-dependent!
        assert!(!filters_are_translation_invariant(&[AppearanceFilter {
            filter_type: Some("alpha".into()),
            icon: Some("icons/mask.dmi".into()),
            ..Default::default()
        }]));
        assert!(!filters_are_translation_invariant(&[AppearanceFilter {
            filter_type: Some("alpha".into()),
            render_source: Some("*HoloScanline 0".into()),
            ..Default::default()
        }]));

        // Color matrix with non-zero alpha offset turns transparent gaps opaque — never batch!
        let mut opaque_offset = vec![crate::protocol::WireColorEntry::Num(0.0); 20];
        opaque_offset[0] = crate::protocol::WireColorEntry::Num(1.0);
        opaque_offset[5] = crate::protocol::WireColorEntry::Num(1.0);
        opaque_offset[10] = crate::protocol::WireColorEntry::Num(1.0);
        opaque_offset[15] = crate::protocol::WireColorEntry::Num(1.0);
        opaque_offset[19] = crate::protocol::WireColorEntry::Num(0.5);
        assert!(!filters_are_translation_invariant(&[AppearanceFilter {
            filter_type: Some("color".into()),
            color: Some(crate::protocol::WireColor::Matrix(opaque_offset)),
            ..Default::default()
        }]));
    }

    #[test]
    fn partition_filtered_group_batches_coalesces_disjoint_and_splits_overlapping() {
        let red_glow: Arc<[AppearanceFilter]> = Arc::from([AppearanceFilter {
            filter_type: Some("drop_shadow".into()),
            size: Some(2.0),
            color: Some(crate::protocol::WireColor::Hex("#ff2200".into())),
            ..Default::default()
        }]);
        let blue_glow: Arc<[AppearanceFilter]> = Arc::from([AppearanceFilter {
            filter_type: Some("drop_shadow".into()),
            size: Some(2.0),
            color: Some(crate::protocol::WireColor::Hex("#0066ff".into())),
            ..Default::default()
        }]);

        // 1) 40 scattered identical-filter bullets on 1280x800 + 1 offscreen bullet -> 1 batch of 40!
        let mut instances = Vec::new();
        let mut items = Vec::new();
        for gy in 0..5 {
            for gx in 0..8 {
                let x = 20.0 + (gx as f32) * 150.0;
                let y = 20.0 + (gy as f32) * 150.0;
                let idx = instances.len() as u32;
                instances.push(dummy_sprite(x, y));
                items.push(make_filtered_group(idx, x, y, Arc::clone(&red_glow)));
            }
        }
        // Offscreen bullet should be culled completely.
        let off_idx = instances.len() as u32;
        instances.push(dummy_sprite(2000.0, 2000.0));
        items.push(make_filtered_group(
            off_idx,
            2000.0,
            2000.0,
            Arc::clone(&red_glow),
        ));

        let batches = partition_filtered_group_batches(
            &items,
            0,
            items.len(),
            &instances,
            [1280.0, 800.0],
            1280,
            800,
            None,
        );
        assert_eq!(batches.len(), 1, "40 disjoint bullets must pack into 1 batch");
        assert_eq!(batches[0].item_indices.len(), 40, "offscreen bullet culled");

        // 2) Two overlapping bullets must split into 2 separate batches!
        let ov_instances = vec![dummy_sprite(100.0, 100.0), dummy_sprite(112.0, 108.0)];
        let ov_items = vec![
            make_filtered_group(0, 100.0, 100.0, Arc::clone(&red_glow)),
            make_filtered_group(1, 112.0, 108.0, Arc::clone(&red_glow)),
        ];
        let ov_batches = partition_filtered_group_batches(
            &ov_items,
            0,
            ov_items.len(),
            &ov_instances,
            [1280.0, 800.0],
            1280,
            800,
            None,
        );
        assert_eq!(ov_batches.len(), 2, "overlapping groups must split");

        // 3) 7x7 grid of adjacent 32x32 BLEND_ADD explosion tiles with drop_shadow(size=3):
        //    expanded box is ~56x56 (padding ~12px each side), so stride-2 tiling fits in <= 4
        //    batches with 100% bit-exact additive commutativity!
        let exp_filter: Arc<[AppearanceFilter]> = Arc::from([AppearanceFilter {
            filter_type: Some("drop_shadow".into()),
            size: Some(3.0),
            color: Some(crate::protocol::WireColor::Hex("#ff8800".into())),
            ..Default::default()
        }]);
        let mut exp_instances = Vec::new();
        let mut exp_add_items = Vec::new();
        let mut exp_default_items = Vec::new();
        for ty in 0..7 {
            for tx in 0..7 {
                let x = 200.0 + (tx as f32) * 32.0;
                let y = 200.0 + (ty as f32) * 32.0;
                let idx = exp_instances.len() as u32;
                exp_instances.push(dummy_sprite(x, y));
                exp_add_items.push(make_filtered_group_blend(
                    idx,
                    x,
                    y,
                    2, // BLEND_ADD
                    Arc::clone(&exp_filter),
                ));
                exp_default_items.push(make_filtered_group(idx, x, y, Arc::clone(&exp_filter)));
            }
        }
        let exp_add_batches = partition_filtered_group_batches(
            &exp_add_items,
            0,
            exp_add_items.len(),
            &exp_instances,
            [1280.0, 800.0],
            1280,
            800,
            None,
        );
        assert!(
            exp_add_batches.len() <= 4,
            "7x7 adjacent BLEND_ADD explosion tiles must pack into <= 4 batches, got {}",
            exp_add_batches.len()
        );
        // Verify zero pairwise overlap within every batch!
        for b in &exp_add_batches {
            for i in 0..b.collision_rects.len() {
                for j in (i + 1)..b.collision_rects.len() {
                    assert!(
                        !rects_intersect(b.collision_rects[i], b.collision_rects[j]),
                        "rects in same batch must be strictly disjoint"
                    );
                }
            }
        }
        // Under BLEND_DEFAULT (non-commutative src-over), strict Painter's Z-order must still
        // reduce 49 tiles to the Mirsky optimal DAG height (19) with zero overlap in any batch!
        let exp_def_batches = partition_filtered_group_batches(
            &exp_default_items,
            0,
            exp_default_items.len(),
            &exp_instances,
            [1280.0, 800.0],
            1280,
            800,
            None,
        );
        assert_eq!(
            exp_def_batches.len(),
            19,
            "7x7 row-major BLEND_DEFAULT tiles must preserve exact src-over DAG order (height 19)"
        );

        // 3b) BLEND_ADD must NEVER jump across an overlapping BLEND_DEFAULT barrier!
        let barrier_instances = vec![
            dummy_sprite(100.0, 100.0),
            dummy_sprite(400.0, 100.0),
            dummy_sprite(405.0, 100.0),
        ];
        let barrier_items = vec![
            make_filtered_group_blend(0, 100.0, 100.0, 2, Arc::clone(&red_glow)),
            make_filtered_group_blend(1, 400.0, 100.0, 0, Arc::clone(&blue_glow)),
            make_filtered_group_blend(2, 405.0, 100.0, 2, Arc::clone(&red_glow)),
        ];
        let barrier_batches = partition_filtered_group_batches(
            &barrier_items,
            0,
            barrier_items.len(),
            &barrier_instances,
            [1280.0, 800.0],
            1280,
            800,
            None,
        );
        assert_eq!(
            barrier_batches.len(),
            3,
            "BLEND_ADD must not jump ahead of an overlapping BLEND_DEFAULT barrier"
        );

        // 4) Painter's Z-order invariant for interleaved filter families:
        //    (red at 100, blue at 400, red at 405): second red overlaps later blue, so it MUST NOT
        //    jump ahead of blue into batch 0 (must produce 3 batches preserving draw order)!
        let z_instances = vec![
            dummy_sprite(100.0, 100.0),
            dummy_sprite(400.0, 100.0),
            dummy_sprite(405.0, 100.0),
        ];
        let z_items = vec![
            make_filtered_group(0, 100.0, 100.0, Arc::clone(&red_glow)),
            make_filtered_group(1, 400.0, 100.0, Arc::clone(&blue_glow)),
            make_filtered_group(2, 405.0, 100.0, Arc::clone(&red_glow)),
        ];
        let z_batches = partition_filtered_group_batches(
            &z_items,
            0,
            z_items.len(),
            &z_instances,
            [1280.0, 800.0],
            1280,
            800,
            None,
        );
        assert_eq!(
            z_batches.len(),
            3,
            "second red overlapping intermediate blue must stay after blue"
        );

        //    Conversely, when all 3 are disjoint (red at 100, blue at 400, red at 700),
        //    the two reds safely coalesce into 2 total batches!
        let d_instances = vec![
            dummy_sprite(100.0, 100.0),
            dummy_sprite(400.0, 100.0),
            dummy_sprite(700.0, 100.0),
        ];
        let d_items = vec![
            make_filtered_group(0, 100.0, 100.0, Arc::clone(&red_glow)),
            make_filtered_group(1, 400.0, 100.0, Arc::clone(&blue_glow)),
            make_filtered_group(2, 700.0, 100.0, Arc::clone(&red_glow)),
        ];
        let d_batches = partition_filtered_group_batches(
            &d_items,
            0,
            d_items.len(),
            &d_instances,
            [1280.0, 800.0],
            1280,
            800,
            None,
        );
        assert_eq!(
            d_batches.len(),
            2,
            "disjoint interleaved reds coalesce into 2 batches"
        );
    }

    fn make_star_master(plane_id: i32, rt: Option<&str>, filters: Vec<AppearanceFilter>) -> Arc<PlaneMasterInfo> {
        Arc::new(PlaneMasterInfo {
            pixel_scale: false,
            plane_id,
            render_target: rt.map(str::to_string),
            blend_mode: 0,
            alpha: 1.0,
            color: None,
            transform: None,
            filters,
        })
    }

    fn make_fs_relay(source: &str, blend: u8) -> PlaneDrawItem {
        PlaneDrawItem::Relay {
            source_target: source.into(),
            blend,
            alpha: 1.0,
            composed_cm: None,
            offset_xy: [0.0, 0.0],
            pivot: [0.0, 0.0],
            transform: None,
            is_fullscreen: true,
        }
    }

    #[test]
    fn compile_plane_dag_inlines_single_consumer_star_planes_and_propagates_liveness() {
        let mut masters: HashMap<i32, Arc<PlaneMasterInfo>> = HashMap::new();
        masters.insert(-40, make_star_master(-40, Some("*Click"), vec![]));
        masters.insert(20, make_star_master(20, Some("*Main"), vec![]));
        masters.insert(
            22,
            make_star_master(
                22,
                None,
                vec![AppearanceFilter {
                    filter_type: Some("alpha".into()),
                    render_source: Some("*Main".into()),
                    ..Default::default()
                }],
            ),
        );
        masters.insert(10, make_star_master(10, Some("*Lighting"), vec![]));
        masters.insert(11, make_star_master(11, Some("*AddSecond"), vec![]));
        masters.insert(12, make_star_master(12, Some("*Lit"), vec![]));
        masters.insert(5, make_star_master(5, Some("*Ghost"), vec![]));
        masters.insert(40, make_star_master(40, Some("*HUD"), vec![]));
        masters.insert(55, make_star_master(55, Some("*NonGame"), vec![]));
        masters.insert(57, make_star_master(57, None, vec![]));
        masters.insert(30, make_star_master(30, Some("*Multi"), vec![]));
        masters.insert(
            31,
            make_star_master(
                31,
                Some("*Filtered"),
                vec![AppearanceFilter {
                    filter_type: Some("color".into()),
                    color: Some(crate::protocol::WireColor::Hex("#ff8800".into())),
                    ..Default::default()
                }],
            ),
        );
        masters.insert(32, make_star_master(32, Some("*SharedDep"), vec![]));

        let mut plane_items: HashMap<i32, Vec<PlaneDrawItem>> = HashMap::new();
        // -40 (*Click): pure src-over sprites -> inlined into 20 (Case A).
        plane_items.insert(
            -40,
            vec![PlaneDrawItem::Sprites {
                blend_bucket: 0,
                range: 0..2,
            }],
        );
        // 32 (*SharedDep): referenced by both 20 and 5 (not inlined; liveness must extend to 57!).
        plane_items.insert(
            32,
            vec![PlaneDrawItem::Sprites {
                blend_bucket: 0,
                range: 2..3,
            }],
        );
        // 30 (*Multi): referenced by 20 and 57 (multi-consumer -> NOT inlined).
        plane_items.insert(
            30,
            vec![PlaneDrawItem::Sprites {
                blend_bucket: 0,
                range: 3..4,
            }],
        );
        // 31 (*Filtered): has plane master filter -> NOT inlined.
        plane_items.insert(
            31,
            vec![PlaneDrawItem::Sprites {
                blend_bucket: 0,
                range: 4..5,
            }],
        );
        // 20 (*Main): filter-referenced by 22 -> NOT inlined.
        plane_items.insert(
            20,
            vec![
                PlaneDrawItem::Sprites {
                    blend_bucket: 0,
                    range: 5..6,
                },
                make_fs_relay("*Click", 0),
                make_fs_relay("*Multi", 0),
                make_fs_relay("*SharedDep", 0),
            ],
        );
        // 22: visible plane using *Main as alpha mask.
        plane_items.insert(
            22,
            vec![PlaneDrawItem::Sprites {
                blend_bucket: 0,
                range: 6..7,
            }],
        );
        // 10 (*Lighting): BLEND_ADD sprites, first live item on `*Lit` (12) -> inlined (Case B).
        plane_items.insert(
            10,
            vec![PlaneDrawItem::Sprites {
                blend_bucket: 1, // BLEND_ADD
                range: 7..9,
            }],
        );
        // 11 (*AddSecond): BLEND_ADD sprites, SECOND item on `*Lit` (12) -> NOT inlined!
        plane_items.insert(
            11,
            vec![PlaneDrawItem::Sprites {
                blend_bucket: 1, // BLEND_ADD
                range: 9..10,
            }],
        );
        // 12 (*Lit): `*` target with Relay(*Lighting) first, then Sprites, then Relay(*AddSecond).
        plane_items.insert(
            12,
            vec![
                make_fs_relay("*Lighting", 0),
                PlaneDrawItem::Sprites {
                    blend_bucket: 0,
                    range: 10..11,
                },
                make_fs_relay("*AddSecond", 2),
            ],
        );
        // 5 (*Ghost) -> 55 (*NonGame) -> 57 (Root): multi-hop Case A inlining!
        // Also reads `*SharedDep` (32), whose liveness must extend to 57!
        plane_items.insert(
            5,
            vec![
                PlaneDrawItem::Sprites {
                    blend_bucket: 0,
                    range: 11..12,
                },
                make_fs_relay("*SharedDep", 0),
            ],
        );
        plane_items.insert(
            40,
            vec![PlaneDrawItem::Sprites {
                blend_bucket: 0,
                range: 12..14,
            }],
        );
        plane_items.insert(
            55,
            vec![make_fs_relay("*Ghost", 0), make_fs_relay("*HUD", 0)],
        );
        plane_items.insert(
            57,
            vec![
                make_fs_relay("*Main", 0),
                make_fs_relay("*Lit", 0),
                make_fs_relay("*Multi", 0),
                make_fs_relay("*Filtered", 0),
                make_fs_relay("*NonGame", 0),
            ],
        );

        let plane_has_world: HashSet<i32> = plane_items.keys().copied().collect();
        let plane_has_screen: HashSet<i32> = HashSet::new();
        let mut mp = MultiPlaneScratch::default();
        for (&pid, pm) in &masters {
            if let Some(rt) = pm.render_target.as_deref() {
                mp.target_to_plane.insert(rt.to_string(), pid);
            }
        }

        let (_, hit1) = compile_or_reuse_plane_dag(
            &mut mp,
            &plane_items,
            &plane_has_world,
            &plane_has_screen,
            &masters,
            1,
            (912, 720),
            GpuMemoryTier::High,
            4,
            false,
            GraphicsPreset::Custom,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(!hit1);
        // Expected inlining decisions:
        assert_eq!(mp.inlined_planes.get(&-40), Some(&20), "-40 -> 20 (Case A)");
        assert_eq!(mp.inlined_planes.get(&10), Some(&12), "10 -> 12 (Case B)");
        assert!(!mp.inlined_planes.contains_key(&11), "11 is second item with BLEND_ADD -> never inline");
        assert_eq!(mp.inlined_planes.get(&5), Some(&55), "5 -> 55 (Case A)");
        assert_eq!(mp.inlined_planes.get(&40), Some(&55), "40 -> 55 (Case A)");
        assert_eq!(mp.inlined_planes.get(&55), Some(&57), "55 -> 57 (multi-hop Case A)");
        // Exclusions:
        assert!(!mp.inlined_planes.contains_key(&20), "20 is filter-referenced");
        assert!(!mp.inlined_planes.contains_key(&30), "30 has 2 consumers");
        assert!(!mp.inlined_planes.contains_key(&31), "31 has active color filter");
        assert!(!mp.inlined_planes.contains_key(&32), "32 has 2 consumers");
        assert!(!mp.inlined_planes.contains_key(&12), "12 contains non-src-over inlined 10 + AddSecond");
        // Inlined planes must NOT consume offscreen target slots:
        for inlined_pid in [-40, 10, 5, 40, 55] {
            assert!(
                !mp.target_slot_map.contains_key(&inlined_pid),
                "inlined plane {inlined_pid} must not allocate an offscreen target slot"
            );
        }
        // Transitive liveness: `*SharedDep` (32) read by inlined `5 -> 55 -> 57` must stay live through 57!
        let pos_57 = mp.prod_pos[&57];
        assert!(
            mp.last_use[&32] >= pos_57,
            "shared dep 32 last_use={} must extend to ultimate host 57 pos={pos_57}",
            mp.last_use[&32]
        );

        // Identical topology hits the DAG cache:
        let (_, hit2) = compile_or_reuse_plane_dag(
            &mut mp,
            &plane_items,
            &plane_has_world,
            &plane_has_screen,
            &masters,
            2,
            (912, 720),
            GpuMemoryTier::High,
            4,
            false,
            GraphicsPreset::Custom,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(hit2, "identical topology must hit DAG cache");

        // Moving `Sprites` BEFORE `Relay(*Lighting)` on plane 12 must invalidate DAG cache AND
        // prevent Case B inlining of plane 10 (since `*Lighting` is no longer first live item)!
        plane_items.insert(
            12,
            vec![
                PlaneDrawItem::Sprites {
                    blend_bucket: 0,
                    range: 10..11,
                },
                make_fs_relay("*Lighting", 0),
                make_fs_relay("*AddSecond", 2),
            ],
        );
        let (_, hit3) = compile_or_reuse_plane_dag(
            &mut mp,
            &plane_items,
            &plane_has_world,
            &plane_has_screen,
            &masters,
            3,
            (912, 720),
            GpuMemoryTier::High,
            4,
            false,
            GraphicsPreset::Custom,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(!hit3, "reordering Sprites before Relay must invalidate DAG cache");
        assert!(
            !mp.inlined_planes.contains_key(&10),
            "plane 10 with BLEND_ADD sprites must NOT inline once Sprites precede it in plane 12"
        );

        // Changing `-40`'s sprite blend_bucket from 0 to 1 (BLEND_ADD) must also invalidate DAG
        // cache and disqualify `-40` from Case A inlining into `20` (where Sprites precede it)!
        plane_items.insert(
            -40,
            vec![PlaneDrawItem::Sprites {
                blend_bucket: 1,
                range: 0..2,
            }],
        );
        let (_, hit4) = compile_or_reuse_plane_dag(
            &mut mp,
            &plane_items,
            &plane_has_world,
            &plane_has_screen,
            &masters,
            4,
            (912, 720),
            GpuMemoryTier::High,
            4,
            false,
            GraphicsPreset::Custom,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(!hit4, "sprite blend_bucket change must invalidate DAG cache");
        assert!(
            !mp.inlined_planes.contains_key(&-40),
            "plane -40 with BLEND_ADD sprites must NOT inline after Sprites in plane 20"
        );
    }

    #[test]
    fn group_can_generate_on_empty_distinguishes_generative_and_alpha_offset() {
        let base = PlaneGroupItem {
            alpha: 1.0,
            blend: 0,
            composed_cm: None,
            transform: None,
            pivot: [16.0, 16.0],
            filters: None,
            target: None,
            origin_xy: [0.0, 0.0],
            items: Vec::new(),
        };
        assert!(!group_can_generate_on_empty(&base));

        let mut shadow_only = base.clone();
        shadow_only.filters = Some(Arc::from([
            AppearanceFilter {
                filter_type: Some("drop_shadow".into()),
                size: Some(2.0),
                ..Default::default()
            },
            AppearanceFilter {
                filter_type: Some("color".into()),
                color: Some(crate::protocol::WireColor::Hex("#ff2244".into())),
                ..Default::default()
            },
        ]));
        assert!(!group_can_generate_on_empty(&shadow_only));

        let mut rays = base.clone();
        rays.filters = Some(Arc::from([AppearanceFilter {
            filter_type: Some("rays".into()),
            ..Default::default()
        }]));
        assert!(group_can_generate_on_empty(&rays));

        let mut layer = base.clone();
        layer.filters = Some(Arc::from([AppearanceFilter {
            filter_type: Some("layer".into()),
            ..Default::default()
        }]));
        assert!(group_can_generate_on_empty(&layer));

        let mut alpha_off_cm = base.clone();
        let mut cm = ColorMatrixGpu::identity();
        cm.cm_offset[3] = 0.25;
        alpha_off_cm.composed_cm = Some(ColorRun::one(cm));
        assert!(group_can_generate_on_empty(&alpha_off_cm));

        let mut alpha_off_filter = base;
        let mut mat = vec![crate::protocol::WireColorEntry::Num(0.0); 20];
        mat[0] = crate::protocol::WireColorEntry::Num(1.0);
        mat[5] = crate::protocol::WireColorEntry::Num(1.0);
        mat[10] = crate::protocol::WireColorEntry::Num(1.0);
        mat[15] = crate::protocol::WireColorEntry::Num(1.0);
        mat[19] = crate::protocol::WireColorEntry::Num(0.5);
        alpha_off_filter.filters = Some(Arc::from([AppearanceFilter {
            filter_type: Some("color".into()),
            color: Some(crate::protocol::WireColor::Matrix(mat)),
            ..Default::default()
        }]));
        assert!(group_can_generate_on_empty(&alpha_off_filter));
    }

    #[test]
    fn inline_simple_sprite_targets_compacts_non_contiguous_same_blend_sprites() {
        let masters: HashMap<i32, Arc<PlaneMasterInfo>> = HashMap::new();
        let mut instances = vec![
            dummy_sprite(10.0, 0.0), // 0: existing sprite before relay on plane -46
            dummy_sprite(20.0, 0.0), // 1: existing sprite after relay on plane -46
            dummy_sprite(30.0, 0.0), // 2: producer `[0x99]` on plane -4
        ];
        let mut scratch = InlineTargetScratch::default();
        let mut cms = vec![ColorMatrixGpu::identity()];

        let mut plane_items: HashMap<i32, Vec<PlaneDrawItem>> = HashMap::new();
        plane_items.insert(
            -4,
            vec![PlaneDrawItem::Group(Box::new(PlaneGroupItem {
                alpha: 1.0,
                blend: 0,
                composed_cm: None,
                transform: None,
                pivot: [46.0, 16.0],
                filters: None,
                target: Some("[0x99]".into()),
                origin_xy: [30.0, 0.0],
                items: vec![PlaneDrawItem::Sprites {
                    blend_bucket: 0,
                    range: 2..3,
                }],
            }))],
        );
        // Plane -46 interleaves pre-existing sprites (0..1, 1..2) with a relay that appends
        // a newly synthesized instance at index 3 -> compaction must merge all 3 into 1 draw!
        plane_items.insert(
            -46,
            vec![
                PlaneDrawItem::Sprites {
                    blend_bucket: 0,
                    range: 0..1,
                },
                PlaneDrawItem::Relay {
                    source_target: "[0x99]".into(),
                    blend: 0,
                    alpha: 1.0,
                    composed_cm: None,
                    offset_xy: [99.0, 0.0],
                    pivot: [46.0, 16.0],
                    transform: None,
                    is_fullscreen: false,
                },
                PlaneDrawItem::Sprites {
                    blend_bucket: 0,
                    range: 1..2,
                },
            ],
        );

        assert!(inline_simple_sprite_targets_impl(
            &masters,
            &mut plane_items,
            &mut instances,
            &mut cms,
            &mut scratch,
        ));
        assert_eq!(
            plane_items[&-46].len(),
            1,
            "compaction must fuse interleaved same-blend sprites into 1 contiguous draw call"
        );
        let PlaneDrawItem::Sprites { blend_bucket, range } = &plane_items[&-46][0] else {
            panic!("expected single compacted Sprites draw");
        };
        assert_eq!(*blend_bucket, 0);
        assert_eq!(range.len(), 3);
        let xs: Vec<f32> = (range.start..range.end)
            .map(|i| instances[i as usize].pos_size[0])
            .collect();
        assert_eq!(xs, vec![10.0, 99.0, 20.0], "exact Z-order must be preserved");
    }

    #[test]
    fn color_filter_pair_uniform_fits_slot_stride_and_preserves_stages() {
        assert_eq!(std::mem::size_of::<ColorFilterPairUniformRaw>(), 192);
        assert!(std::mem::size_of::<ColorFilterPairUniformRaw>() <= UNIFORM_SLOT_STRIDE as usize);

        let a = ColorFilterUniformRaw {
            cm0: [0.5, 0.0, 0.0, 0.0],
            cm1: [0.0, 1.0, 0.0, 0.0],
            cm2: [0.0, 0.0, 1.0, 0.0],
            cm3: [0.0, 0.0, 0.0, 1.0],
            cm_offset: [0.1, 0.0, 0.0, 0.0],
            params: [1.0, 0.0, 0.0, 0.0],
        };
        let b = ColorFilterUniformRaw {
            cm0: [1.0, 0.0, 0.0, 0.0],
            cm1: [0.0, 0.25, 0.0, 0.0],
            cm2: [0.0, 0.0, 0.75, 0.0],
            cm3: [0.0, 0.0, 0.0, 1.0],
            cm_offset: [0.0, 0.2, 0.0, 0.0],
            params: [2.0, 0.0, 0.0, 0.0],
        };
        let single = ColorFilterPairUniformRaw::single(a);
        assert_eq!(single.first.cm0, a.cm0);
        assert_eq!(single.second.params[3], 0.0);
        let pair = ColorFilterPairUniformRaw::pair(a, b);
        assert_eq!(pair.first.cm0, a.cm0);
        assert_eq!(pair.second.cm1, b.cm1);
        assert_eq!(pair.second.cm_offset, b.cm_offset);
        assert_eq!(pair.second.params[0], b.params[0]);
        assert_eq!(pair.second.params[3], 1.0);
    }

    #[test]
    fn multiz_smooth_lighting_without_world_fx_selects_active_deck_lighting_deterministically() {
        let mk_master = |plane_id: i32, rt: Option<&str>, blend_mode: u8| {
            Arc::new(PlaneMasterInfo {
                pixel_scale: false,
                plane_id,
                transform: None,
                alpha: 1.0,
                blend_mode,
                color: None,
                render_target: rt.map(str::to_owned),
                filters: Vec::new(),
            })
        };
        let mk_relay = |src: &str, blend: u8| PlaneDrawItem::Relay {
            source_target: src.to_string(),
            blend,
            alpha: 1.0,
            composed_cm: None,
            offset_xy: [0.0, 0.0],
            pivot: [0.0, 0.0],
            transform: None,
            is_fullscreen: true,
        };

        // 3-deck multi-Z Tramstation-style DAG:
        // - Deck 0 (lower floor): Master #0 relays upward (`*Master #0`), lighting #0 = 15.
        // - Deck 1 (active floor): Master #1 draws to screen (rt = None, plane 100), lighting #1 = 115.
        // - Deck 2 (upper unused floor): Master #2 draws to screen at higher plane (plane 200), lighting #2 = 215.
        let mut masters = HashMap::new();
        masters.insert(15, mk_master(15, Some("*lighting_plane #0"), 4));
        masters.insert(-2, mk_master(-2, Some("*Game rendering plate #0: AUTOGENERATED RENDER TGT #0"), 0));
        masters.insert(-1, mk_master(-1, Some("*Non-Game rendering plate #0: AUTOGENERATED RENDER TGT #0"), 0));
        masters.insert(0, mk_master(0, Some("*Master #0"), 0));

        masters.insert(115, mk_master(115, Some("*lighting_plane #1"), 4));
        masters.insert(98, mk_master(98, Some("*Game rendering plate #1: AUTOGENERATED RENDER TGT #1"), 0));
        masters.insert(99, mk_master(99, Some("*Non-Game rendering plate #1: AUTOGENERATED RENDER TGT #1"), 0));
        masters.insert(100, mk_master(100, None, 0));

        masters.insert(215, mk_master(215, Some("*lighting_plane #2"), 4));
        masters.insert(198, mk_master(198, Some("*Game rendering plate #2: AUTOGENERATED RENDER TGT #2"), 0));
        masters.insert(199, mk_master(199, Some("*Non-Game rendering plate #2: AUTOGENERATED RENDER TGT #2"), 0));
        masters.insert(200, mk_master(200, None, 0));

        let mut plane_items = HashMap::new();
        plane_items.insert(15, vec![PlaneDrawItem::Sprites { blend_bucket: 0, range: 0..2 }]);
        plane_items.insert(
            -2,
            vec![
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 2..4 },
                mk_relay("*lighting_plane #0", 4),
            ],
        );
        plane_items.insert(-1, vec![PlaneDrawItem::Sprites { blend_bucket: 0, range: 4..5 }]);
        plane_items.insert(
            0,
            vec![
                mk_relay("*Game rendering plate #0: AUTOGENERATED RENDER TGT #0", 0),
                mk_relay("*Non-Game rendering plate #0: AUTOGENERATED RENDER TGT #0", 0),
            ],
        );

        plane_items.insert(115, vec![PlaneDrawItem::Sprites { blend_bucket: 0, range: 5..7 }]);
        plane_items.insert(
            98,
            vec![
                mk_relay("*Master #0", 0),
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 7..9 },
                mk_relay("*lighting_plane #1", 4),
            ],
        );
        plane_items.insert(99, vec![PlaneDrawItem::Sprites { blend_bucket: 0, range: 9..10 }]);
        plane_items.insert(
            100,
            vec![
                mk_relay("*Game rendering plate #1: AUTOGENERATED RENDER TGT #1", 0),
                mk_relay("*Non-Game rendering plate #1: AUTOGENERATED RENDER TGT #1", 0),
            ],
        );

        plane_items.insert(215, vec![PlaneDrawItem::Sprites { blend_bucket: 0, range: 10..12 }]);
        plane_items.insert(
            198,
            vec![
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 12..14 },
                mk_relay("*lighting_plane #2", 4),
            ],
        );
        plane_items.insert(199, vec![PlaneDrawItem::Sprites { blend_bucket: 0, range: 14..15 }]);
        plane_items.insert(
            200,
            vec![
                mk_relay("*Game rendering plate #2: AUTOGENERATED RENDER TGT #2", 0),
                mk_relay("*Non-Game rendering plate #2: AUTOGENERATED RENDER TGT #2", 0),
            ],
        );

        let plane_has_world: HashSet<i32> = plane_items.keys().copied().collect();
        let plane_has_screen: HashSet<i32> = HashSet::new();

        // Run repeatedly across fresh MultiPlaneScratch instances (fresh HashSet/HashMap seeds)
        // with `smooth_lighting = true` and `want_world_fx = false` (gi=false, fog=false, post=false).
        for run in 0..8u64 {
            let mut mp = MultiPlaneScratch::default();
            for (&pid, pm) in &masters {
                if let Some(rt) = pm.render_target.as_deref() {
                    mp.target_to_plane.insert(rt.to_string(), pid);
                }
                mp.plate_masters.insert(
                    pid,
                    crate::scene::PlateMasterInfo {
                        alpha: pm.alpha,
                        rt: pm.render_target.clone(),
                        ..Default::default()
                    },
                );
            }
            let (plan, hit) = compile_or_reuse_plane_dag(
                &mut mp,
                &plane_items,
                &plane_has_world,
                &plane_has_screen,
                &masters,
                run + 1,
                (912, 720),
                GpuMemoryTier::High,
                4,
                true,  // has_game_plate
                GraphicsPreset::High,
                false, // reduce_plane_filters
                true,  // smooth_lighting = true
                false, // gi_enabled = false
                false, // has_fog = false
                false, // post_enabled = false
            );
            assert!(!hit);
            assert_eq!(
                plan.active_game_plate,
                Some(98),
                "run {run}: active deck must resolve to Deck 1's game plate (98)"
            );
            assert_eq!(
                plan.lighting_plane_id,
                Some(115),
                "run {run}: smooth_lighting without world FX must deterministically pick Deck 1's lighting plane (115)"
            );
            assert!(
                !plan.use_world_hud_split,
                "want_world_fx = false must not activate world/HUD split"
            );
        }

        // Also verify `find_lighting_and_emissive_planes(None, ...)` fallback is 100% deterministic
        // (always picks the lowest sorted live lighting plane ID regardless of HashSet iteration order).
        for _ in 0..8 {
            let mut mp = MultiPlaneScratch::default();
            mp.live.extend([215, 115, 15, 100]);
            let (lp, _ep) =
                find_lighting_and_emissive_planes(None, &mp, &masters, &plane_items);
            assert_eq!(
                lp,
                Some(15),
                "fallback lighting lookup must iterate sorted mp.live and pick lowest plane ID deterministically"
            );
        }
    }

    #[test]
    fn coalesce_non_overlapping_sprite_buckets_collapses_flooded_liquid_shine_draws() {
        let mut instances = Vec::new();
        let mut items = Vec::new();
        // Simulate 200 flooded `liquid_turf` tiles on `FLOOR_PLANE`: each tile emits a base
        // `BLEND_DEFAULT` (bucket 0) sprite followed by an additive `shine` (bucket 1) sprite.
        for tile in 0..200 {
            let tx = (tile % 20) as f32 * 32.0;
            let ty = (tile / 20) as f32 * 32.0;
            let base_idx = instances.len() as u32;
            instances.push(dummy_sprite(tx, ty));
            items.push(PlaneDrawItem::Sprites {
                blend_bucket: 0,
                range: base_idx..(base_idx + 1),
            });
            let shine_idx = instances.len() as u32;
            instances.push(dummy_sprite(tx, ty));
            items.push(PlaneDrawItem::Sprites {
                blend_bucket: 1,
                range: shine_idx..(shine_idx + 1),
            });
        }
        assert_eq!(items.len(), 400);

        let mut plane_items = HashMap::new();
        plane_items.insert(-4, items);
        let mut scratch = SpriteBucketScratch::default();
        assert!(coalesce_non_overlapping_sprite_buckets_impl(
            &mut plane_items,
            &mut instances,
            &mut scratch,
        ));

        let compacted = &plane_items[&-4];
        assert_eq!(
            compacted.len(),
            2,
            "400 alternating non-overlapping liquid+shine draws must collapse into 2 instanced batches"
        );
        match (&compacted[0], &compacted[1]) {
            (
                PlaneDrawItem::Sprites {
                    blend_bucket: b0,
                    range: r0,
                },
                PlaneDrawItem::Sprites {
                    blend_bucket: b1,
                    range: r1,
                },
            ) => {
                assert_eq!(*b0, 0);
                assert_eq!(r0.len(), 200);
                assert_eq!(*b1, 1);
                assert_eq!(r1.len(), 200);
            }
            _ => panic!("expected 2 Sprites items"),
        }
    }

    #[test]
    fn coalesce_non_overlapping_sprite_buckets_preserves_overlap_and_barrier_z_order() {
        // Tile A (0,0): base(0), shine(1), decal_on_top(0) — decal MUST stay after shine!
        // Tile B (32,0): base(0), shine(1) — joins buckets 0 & 1 without crossing tile A's decal.
        let mut instances = vec![
            dummy_sprite(0.0, 0.0),  // 0: A base (bucket 0)
            dummy_sprite(0.0, 0.0),  // 1: A shine (bucket 1)
            dummy_sprite(32.0, 0.0), // 2: B base (bucket 0)
            dummy_sprite(32.0, 0.0), // 3: B shine (bucket 1)
            dummy_sprite(0.0, 0.0),  // 4: A decal on top (bucket 0)
        ];
        // Tag tint_rgba so we can verify exact per-instance ordering.
        for (i, inst) in instances.iter_mut().enumerate() {
            inst.tint_rgba = 0x1000_0000 + i as u32;
        }
        let mut plane_items = HashMap::new();
        plane_items.insert(
            -4,
            vec![
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 0..1 },
                PlaneDrawItem::Sprites { blend_bucket: 1, range: 1..2 },
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 2..3 },
                PlaneDrawItem::Sprites { blend_bucket: 1, range: 3..4 },
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 4..5 },
            ],
        );
        let mut scratch = SpriteBucketScratch::default();
        assert!(coalesce_non_overlapping_sprite_buckets_impl(
            &mut plane_items,
            &mut instances,
            &mut scratch,
        ));
        let out = &plane_items[&-4];
        assert_eq!(out.len(), 3, "must yield [bucket 0: A,B], [bucket 1: A,B], [bucket 0: A decal]");
        let tags: Vec<(u8, Vec<u32>)> = out
            .iter()
            .map(|it| match it {
                PlaneDrawItem::Sprites {
                    blend_bucket,
                    range,
                } => (
                    *blend_bucket,
                    range
                        .clone()
                        .map(|idx| instances[idx as usize].tint_rgba - 0x1000_0000)
                        .collect(),
                ),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(tags, vec![(0, vec![0, 2]), (1, vec![1, 3]), (0, vec![4])]);

        // Oversized (> 16 cells) sprite must act as a full Z-order barrier: sprite 2 (bucket 0)
        // cannot move before `big` (bucket 1), while disjoint sprite 3 (bucket 1) can batch after
        // `big`, and an overlapping sprite behind `big` stays at 4 draws.
        let mut big = dummy_sprite(0.0, 0.0);
        big.pos_size = [0.0, 0.0, 512.0, 512.0];
        big.tint_rgba = 0x2000_0001;
        let mut instances2 = vec![
            dummy_sprite(0.0, 0.0),   // 0 (bucket 0)
            big,                       // 1 oversized (bucket 1)
            dummy_sprite(256.0, 0.0), // 2 (bucket 0) — covered by big, must NOT move before 1
            dummy_sprite(288.0, 0.0), // 3 (bucket 1) — disjoint from 2, validly appends after 1
        ];
        for (i, inst) in instances2.iter_mut().enumerate() {
            inst.tint_rgba = 0x2000_0000 + i as u32;
        }
        let mut pm2 = HashMap::new();
        pm2.insert(
            -4,
            vec![
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 0..1 },
                PlaneDrawItem::Sprites { blend_bucket: 1, range: 1..2 },
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 2..3 },
                PlaneDrawItem::Sprites { blend_bucket: 1, range: 3..4 },
            ],
        );
        assert!(coalesce_non_overlapping_sprite_buckets_impl(
            &mut pm2,
            &mut instances2,
            &mut scratch,
        ));
        let tags2: Vec<(u8, Vec<u32>)> = pm2[&-4]
            .iter()
            .map(|it| match it {
                PlaneDrawItem::Sprites {
                    blend_bucket,
                    range,
                } => (
                    *blend_bucket,
                    range
                        .clone()
                        .map(|idx| instances2[idx as usize].tint_rgba - 0x2000_0000)
                        .collect(),
                ),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(tags2, vec![(0, vec![0]), (1, vec![1, 3]), (0, vec![2])]);

        // Overlapping sprite at (256, 0) behind `big` must stay strictly after sprite 2 (4 draws).
        let mut instances3 = vec![
            dummy_sprite(0.0, 0.0),   // 0 (bucket 0)
            big,                       // 1 oversized (bucket 1)
            dummy_sprite(256.0, 0.0), // 2 (bucket 0)
            dummy_sprite(256.0, 0.0), // 3 (bucket 1) — overlaps 2!
        ];
        let mut pm3 = HashMap::new();
        pm3.insert(
            -4,
            vec![
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 0..1 },
                PlaneDrawItem::Sprites { blend_bucket: 1, range: 1..2 },
                PlaneDrawItem::Sprites { blend_bucket: 0, range: 2..3 },
                PlaneDrawItem::Sprites { blend_bucket: 1, range: 3..4 },
            ],
        );
        assert!(!coalesce_non_overlapping_sprite_buckets_impl(
            &mut pm3,
            &mut instances3,
            &mut scratch,
        ));
        assert_eq!(pm3[&-4].len(), 4);
    }

    #[test]
    fn inline_simple_sprite_targets_collapses_glass_floor_partial_emissive_chain() {
        let masters: HashMap<i32, Arc<PlaneMasterInfo>> = HashMap::new();
        let mut instances = vec![dummy_sprite(64.0, 96.0)]; // 0: glass floor tile
        let mut cms = vec![ColorMatrixGpu::identity()];
        let mut scratch = InlineTargetScratch::default();

        // Exact TG13 `partially_block_emissives` 3-stage color chain:
        let mut alpha_down = ColorMatrixGpu::identity();
        alpha_down.cm_offset = [0.0, 0.0, 0.0, -254.0 / 255.0];
        let mut alpha_up = ColorMatrixGpu::identity();
        alpha_up.cm3 = [0.0, 0.0, 0.0, 255.0];
        let mut em_block = ColorMatrixGpu::identity();
        em_block.cm0 = [0.0; 4];
        em_block.cm1 = [0.0; 4];
        em_block.cm2 = [0.0; 4];
        em_block.cm3 = [0.0, 0.0, 0.0, 1.0];

        let mut plane_items: HashMap<i32, Vec<PlaneDrawItem>> = HashMap::new();
        plane_items.insert(
            -4,
            vec![
                PlaneDrawItem::Group(Box::new(PlaneGroupItem {
                    alpha: 1.0,
                    blend: 0,
                    composed_cm: None,
                    transform: None,
                    pivot: [80.0, 112.0],
                    filters: None,
                    target: Some("partial_emissive_block_1".into()),
                    origin_xy: [64.0, 96.0],
                    items: vec![PlaneDrawItem::Sprites {
                        blend_bucket: 0,
                        range: 0..1,
                    }],
                })),
                PlaneDrawItem::Group(Box::new(PlaneGroupItem {
                    alpha: 1.0,
                    blend: 0,
                    composed_cm: None,
                    transform: None,
                    pivot: [80.0, 112.0],
                    filters: None,
                    target: Some("*emissive_block_alpha_down_1".into()),
                    origin_xy: [64.0, 96.0],
                    items: vec![PlaneDrawItem::Relay {
                        source_target: "partial_emissive_block_1".into(),
                        blend: 0,
                        alpha: 1.0,
                        composed_cm: Some(ColorRun::one(alpha_down)),
                        offset_xy: [64.0, 96.0],
                        pivot: [80.0, 112.0],
                        transform: None,
                        is_fullscreen: false,
                    }],
                })),
                PlaneDrawItem::Group(Box::new(PlaneGroupItem {
                    alpha: 1.0,
                    blend: 0,
                    composed_cm: None,
                    transform: None,
                    pivot: [80.0, 112.0],
                    filters: None,
                    target: Some("*emissive_block_alpha_up_1".into()),
                    origin_xy: [64.0, 96.0],
                    items: vec![PlaneDrawItem::Relay {
                        source_target: "*emissive_block_alpha_down_1".into(),
                        blend: 0,
                        alpha: 1.0,
                        composed_cm: Some(ColorRun::one(alpha_up)),
                        offset_xy: [64.0, 96.0],
                        pivot: [80.0, 112.0],
                        transform: None,
                        is_fullscreen: false,
                    }],
                })),
            ],
        );
        plane_items.insert(
            -46,
            vec![PlaneDrawItem::Relay {
                source_target: "*emissive_block_alpha_up_1".into(),
                blend: 0,
                alpha: 1.0,
                composed_cm: Some(ColorRun::one(em_block)),
                offset_xy: [64.0, 96.0],
                pivot: [80.0, 112.0],
                transform: None,
                is_fullscreen: false,
            }],
        );

        let mut passes = 0;
        for _ in 0..4 {
            if !inline_simple_sprite_targets_impl(
                &masters,
                &mut plane_items,
                &mut instances,
                &mut cms,
                &mut scratch,
            ) {
                break;
            }
            passes += 1;
        }
        assert_eq!(passes, 3, "3-stage glass floor target chain must fully collapse in 3 passes");
        assert_eq!(plane_items[&-4].len(), 1);
        assert!(matches!(plane_items[&-4][0], PlaneDrawItem::Sprites { .. }));
        assert_eq!(plane_items[&-46].len(), 1);
        let PlaneDrawItem::Sprites { range, .. } = &plane_items[&-46][0] else {
            panic!("EMISSIVE_PLANE relay must inline to a direct Sprites draw");
        };
        let em_inst = &instances[range.start as usize];
        let stages = ((em_inst.cm_index >> 20) as usize) + 1;
        assert_eq!(stages, 3, "inlined emissive blocker must carry all 3 color matrix stages");

        // Positive alpha offset (`cm_offset[3] > 0`) MUST still be rejected because it fills
        // transparent pixels outside the sprite bounds on an offscreen render target.
        let mut pos_alpha = ColorMatrixGpu::identity();
        pos_alpha.cm_offset = [0.0, 0.0, 0.0, 0.25];
        let mut instances_pos = vec![dummy_sprite(0.0, 0.0)];
        let mut cms_pos = vec![ColorMatrixGpu::identity()];
        let mut pm_pos = HashMap::new();
        pm_pos.insert(
            -4,
            vec![PlaneDrawItem::Group(Box::new(PlaneGroupItem {
                alpha: 1.0,
                blend: 0,
                composed_cm: None,
                transform: None,
                pivot: [16.0, 16.0],
                filters: None,
                target: Some("*pos_alpha_tgt".into()),
                origin_xy: [0.0, 0.0],
                items: vec![PlaneDrawItem::Sprites {
                    blend_bucket: 0,
                    range: 0..1,
                }],
            }))],
        );
        pm_pos.insert(
            -46,
            vec![PlaneDrawItem::Relay {
                source_target: "*pos_alpha_tgt".into(),
                blend: 0,
                alpha: 1.0,
                composed_cm: Some(ColorRun::one(pos_alpha)),
                offset_xy: [0.0, 0.0],
                pivot: [16.0, 16.0],
                transform: None,
                is_fullscreen: false,
            }],
        );
        assert!(
            !inline_simple_sprite_targets_impl(
                &masters,
                &mut pm_pos,
                &mut instances_pos,
                &mut cms_pos,
                &mut scratch,
            ),
            "positive cm_offset[3] must not inline because it materializes alpha outside sprite bounds"
        );
    }
}
