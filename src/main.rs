#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui::{self, Color32, FontId, Pos2, Stroke, Vec2};
use sysinfo::{Pid, Process, System};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

// ─── constants ───────────────────────────────────────────────────────────────

const DEFAULT_RADIUS_STEP: f32 = 90.0;
const NODE_RADIUS: f32 = 6.0;
const UPDATE_INTERVAL_SECS: u64 = 3;

const DEPTH_COLORS: &[Color32] = &[
    Color32::from_rgb(255, 100, 100),
    Color32::from_rgb(255, 180,  60),
    Color32::from_rgb(255, 230,  60),
    Color32::from_rgb(100, 220, 100),
    Color32::from_rgb( 60, 200, 220),
    Color32::from_rgb(100, 130, 255),
    Color32::from_rgb(180, 100, 255),
    Color32::from_rgb(255, 100, 200),
];

fn depth_color(depth: usize) -> Color32 {
    DEPTH_COLORS[depth % DEPTH_COLORS.len()]
}

// ─── data structures ─────────────────────────────────────────────────────────

#[derive(Clone)]
struct ProcInfo {
    pid: u32,
    name: String,
    parent_pid: Option<u32>,
    cpu: f32,
    mem_kb: u64,
    exe: String,
}

#[derive(Default)]
struct TreeNode {
    info: Option<ProcInfo>,
    children: Vec<usize>,
    depth: usize,
    subtree_size: usize,
    angle_start: f32,
    angle_end: f32,
    x: f32,
    y: f32,
    /// Color inherited from the top-level ancestor; used for edge drawing.
    lineage_color: Color32,
}

// ─── app ─────────────────────────────────────────────────────────────────────

struct RadialApp {
    nodes: Vec<TreeNode>,
    root_children: Vec<usize>,
    selected: Option<usize>,
    hover: Option<usize>,
    zoom: f32,
    offset: Vec2,
    radius_step: f32,

    sys: System,
    start_time: Instant,
    last_update: Instant,
    search: String,
    matched: Vec<usize>,
    visible: HashSet<usize>, // empty = show all; non-empty = filter active
}

impl Default for RadialApp {
    fn default() -> Self {
        let mut app = Self {
            nodes: Vec::new(),
            root_children: Vec::new(),
            selected: None,
            hover: None,
            zoom: 1.0,
            offset: Vec2::ZERO,
            radius_step: 90.0,

            sys: System::new_all(),
            start_time: Instant::now(),
            last_update: Instant::now() - Duration::from_secs(UPDATE_INTERVAL_SECS + 1),
            search: String::new(),
            matched: Vec::new(),
            visible: HashSet::new(),
        };
        app.refresh();
        app
    }
}

impl RadialApp {
    // ── build tree ────────────────────────────────────────────────────────────

    fn refresh(&mut self) {
        self.sys.refresh_all();
        self.last_update = Instant::now();

        let mut pid_to_idx: HashMap<u32, usize> = HashMap::new();
        let mut nodes: Vec<TreeNode> = Vec::new();

        let procs: Vec<ProcInfo> = self
            .sys
            .processes()
            .iter()
            .map(|(pid, p)| proc_info(*pid, p))
            .collect();

        for info in &procs {
            let idx = nodes.len();
            pid_to_idx.insert(info.pid, idx);
            nodes.push(TreeNode {
                info: Some(info.clone()),
                ..Default::default()
            });
        }

        let mut root_children: Vec<usize> = Vec::new();
        for info in &procs {
            let child_idx = pid_to_idx[&info.pid];
            match info.parent_pid.and_then(|pp| pid_to_idx.get(&pp)) {
                Some(&parent_idx) if parent_idx != child_idx => {
                    nodes[parent_idx].children.push(child_idx);
                }
                _ => {
                    root_children.push(child_idx);
                }
            }
        }

        Self::compute_subtree_sizes(&mut nodes, &root_children);

        let total_weight: f32 = root_children
            .iter()
            .map(|&i| Self::angle_weight(nodes[i].subtree_size))
            .sum();
        let angle_per_unit = if total_weight > 0.0 {
            std::f32::consts::TAU / total_weight
        } else {
            0.0
        };

        // Adaptive ring spacing: ensure that even at the deepest estimated
        // level every leaf node has at least TARGET_ARC world-pixels of arc,
        // which translates to a visible drawn radius of ~TARGET_ARC * 0.44.
        const TARGET_ARC: f32 = 14.0;   // minimum arc in world pixels
        const EST_MAX_DEPTH: f32 = 7.0; // typical max Windows process depth
        let needed_step = (TARGET_ARC * total_weight)
            / ((EST_MAX_DEPTH + 1.0) * std::f32::consts::TAU);
        self.radius_step = needed_step.max(DEFAULT_RADIUS_STEP).min(300.0);
        let rs = self.radius_step;

        let mut cursor = 0.0_f32;
        for &ri in &root_children {
            let span = Self::angle_weight(nodes[ri].subtree_size) * angle_per_unit;
            Self::layout_node(&mut nodes, ri, 0, cursor, cursor + span, rs);
            cursor += span;
        }

        self.nodes = nodes;
        self.root_children = root_children;

        // Assign each top-level process a unique hue derived from its PID,
        // then propagate that colour down through all descendants.
        // This lets you visually trace any branch back to its root process.
        for &ri in &self.root_children {
            let pid = self.nodes[ri].info.as_ref().map(|i| i.pid).unwrap_or(0);
            let color = pid_to_hue_color(pid);
            let mut stack = vec![ri];
            while let Some(idx) = stack.pop() {
                self.nodes[idx].lineage_color = color;
                let children: Vec<usize> = self.nodes[idx].children.clone();
                for ci in children {
                    stack.push(ci);
                }
            }
        }

        let q = self.search.clone();
        self.update_search(&q);
    }

    fn compute_subtree_sizes(nodes: &mut Vec<TreeNode>, roots: &[usize]) {
        let mut stack: Vec<(usize, bool)> = roots.iter().map(|&i| (i, false)).collect();
        while let Some((idx, processed)) = stack.pop() {
            if processed {
                let s: usize = nodes[idx]
                    .children
                    .iter()
                    .map(|&c| nodes[c].subtree_size)
                    .sum::<usize>()
                    + 1;
                nodes[idx].subtree_size = s;
            } else {
                stack.push((idx, true));
                let children: Vec<usize> = nodes[idx].children.clone();
                for &c in &children {
                    stack.push((c, false));
                }
            }
        }
    }

    /// Angle weight for a subtree: sqrt-scaled so large subtrees don't
    /// dominate, plus a per-node minimum so tiny leaves aren't invisible.
    fn angle_weight(subtree_size: usize) -> f32 {
        // Each node contributes a minimum of 1 unit regardless of depth,
        // plus a sqrt bonus for its descendants.  This keeps direct children
        // roughly evenly spaced while still giving larger subtrees more room.
        const MIN_PER_NODE: f32 = 1.0;
        let extra = ((subtree_size as f32) - 1.0).max(0.0).sqrt();
        MIN_PER_NODE + extra * 0.5
    }

    fn layout_node(
        nodes: &mut Vec<TreeNode>,
        idx: usize,
        depth: usize,
        angle_start: f32,
        angle_end: f32,
        rs: f32,
    ) {
        let angle = (angle_start + angle_end) / 2.0;
        let r = (depth as f32 + 1.0) * rs;
        nodes[idx].depth = depth;
        nodes[idx].angle_start = angle_start;
        nodes[idx].angle_end = angle_end;
        nodes[idx].x = r * angle.cos();
        nodes[idx].y = r * angle.sin();

        let children: Vec<usize> = nodes[idx].children.clone();
        if children.is_empty() {
            return;
        }

        let total_weight: f32 = children
            .iter()
            .map(|&c| Self::angle_weight(nodes[c].subtree_size))
            .sum();

        let span = angle_end - angle_start;
        let angle_per_unit = if total_weight > 0.0 {
            span / total_weight
        } else {
            0.0
        };

        let mut cursor = angle_start;
        for &ci in &children {
            let child_span = Self::angle_weight(nodes[ci].subtree_size) * angle_per_unit;
            Self::layout_node(nodes, ci, depth + 1, cursor, cursor + child_span, rs);
            cursor += child_span;
        }
    }

    // ── search ────────────────────────────────────────────────────────────────

    fn update_search(&mut self, q: &str) {
        self.search = q.to_lowercase();

        if self.search.is_empty() {
            self.matched = Vec::new();
            self.visible = HashSet::new();
            return;
        }

        // direct matches
        self.matched = self.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| {
                n.info.as_ref().map(|i| {
                    i.name.to_lowercase().contains(&self.search)
                        || i.pid.to_string().contains(&self.search)
                }).unwrap_or(false)
            })
            .map(|(idx, _)| idx)
            .collect();

        // pid → index map for ancestor walk
        let pid_to_idx: HashMap<u32, usize> = self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.info.as_ref().map(|inf| (inf.pid, i)))
            .collect();

        let mut visible: HashSet<usize> = HashSet::new();

        for &m in &self.matched {
            // ── ancestors (walk up to root) ──────────────────────────────────
            let mut cur = m;
            for _ in 0..1024 {
                visible.insert(cur);
                let ppid = self.nodes[cur].info.as_ref().and_then(|i| i.parent_pid);
                match ppid.and_then(|pp| pid_to_idx.get(&pp)) {
                    Some(&pi) if pi != cur => cur = pi,
                    _ => break,
                }
            }

            // ── descendants (BFS down) ────────────────────────────────────────
            let mut stack = vec![m];
            while let Some(idx) = stack.pop() {
                visible.insert(idx);
                for &ci in &self.nodes[idx].children {
                    stack.push(ci);
                }
            }
        }

        self.visible = visible;
    }

    fn is_visible(&self, idx: usize) -> bool {
        self.visible.is_empty() || self.visible.contains(&idx)
    }

    // ── hit test ──────────────────────────────────────────────────────────────

    fn node_at(&self, screen_pos: Pos2, center: Pos2) -> Option<usize> {
        let threshold = NODE_RADIUS * 2.5 / self.zoom;
        let world = self.screen_to_world(screen_pos, center);
        let mut best: Option<(usize, f32)> = None;
        for (idx, node) in self.nodes.iter().enumerate() {
            if !self.is_visible(idx) { continue; }
            let dx = node.x - world.x;
            let dy = node.y - world.y;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < threshold {
                if best.map(|(_, d)| dist < d).unwrap_or(true) {
                    best = Some((idx, dist));
                }
            }
        }
        best.map(|(i, _)| i)
    }

    // ── coordinate helpers ────────────────────────────────────────────────────

    fn world_to_screen(&self, wx: f32, wy: f32, center: Pos2) -> Pos2 {
        Pos2 {
            x: center.x + (wx + self.offset.x) * self.zoom,
            y: center.y + (wy + self.offset.y) * self.zoom,
        }
    }

    fn screen_to_world(&self, sp: Pos2, center: Pos2) -> Pos2 {
        Pos2 {
            x: (sp.x - center.x) / self.zoom - self.offset.x,
            y: (sp.y - center.y) / self.zoom - self.offset.y,
        }
    }

    // ── draw ──────────────────────────────────────────────────────────────────

    fn draw(&mut self, ui: &mut egui::Ui, center: Pos2, rect: egui::Rect, t: f32) {
        let painter = ui.painter();

        painter.rect_filled(rect, 0.0, Color32::from_rgb(10, 12, 20));

        let root_screen = self.world_to_screen(0.0, 0.0, center);

        // guide rings
        for depth in 1..=16 {
            let r = depth as f32 * self.radius_step * self.zoom;
            painter.circle_stroke(
                root_screen,
                r,
                Stroke::new(0.5, Color32::from_rgba_premultiplied(60, 60, 80, 60)),
            );
        }

        if self.nodes.is_empty() {
            painter.text(
                center,
                egui::Align2::CENTER_CENTER,
                "No processes found",
                FontId::proportional(18.0),
                Color32::GRAY,
            );
            return;
        }

        // ── edges ─────────────────────────────────────────────────────────────
        for (idx, node) in self.nodes.iter().enumerate() {
            if !self.is_visible(idx) { continue; }
            let ns = self.world_to_screen(node.x, node.y, center);
            let lc = node.lineage_color;
            for &ci in &node.children {
                if !self.is_visible(ci) { continue; }
                let child = &self.nodes[ci];
                let cs = self.world_to_screen(child.x, child.y, center);
                // Alpha: dimmer when the parent has many children to reduce clutter.
                let alpha = if node.children.len() > 12 { 55u8 } else { 120u8 };
                painter.line_segment(
                    [ns, cs],
                    Stroke::new(0.8, Color32::from_rgba_premultiplied(
                        lc.r(), lc.g(), lc.b(), alpha,
                    )),
                );
            }
        }
        for &ri in &self.root_children {
            if !self.is_visible(ri) { continue; }
            let node = &self.nodes[ri];
            let ns  = self.world_to_screen(node.x, node.y, center);
            let lc  = node.lineage_color;
            painter.line_segment(
                [root_screen, ns],
                Stroke::new(0.9, Color32::from_rgba_premultiplied(lc.r(), lc.g(), lc.b(), 100)),
            );
        }

        // ── pass 3: nodes ─────────────────────────────────────────────────────
        for idx in 0..self.nodes.len() {
            if !self.is_visible(idx) { continue; }
            let node = &self.nodes[idx];
            let screen = self.world_to_screen(node.x, node.y, center);

            if !rect.expand(NODE_RADIUS * 4.0).contains(screen) {
                continue;
            }

            let is_selected = self.selected == Some(idx);
            let is_hover    = self.hover    == Some(idx);
            let is_matched  = self.matched.contains(&idx);
            let n_children  = node.children.len();
            let cpu         = node.info.as_ref().map(|i| i.cpu).unwrap_or(0.0);

            // Per-node phase offset so nodes don't all pulse in sync.
            let phase = idx as f32 * 0.37; // irrational step → nice spread

            let base_color = if is_selected {
                Color32::WHITE
            } else if is_matched {
                Color32::from_rgb(255, 240, 80)
            } else {
                depth_color(node.depth)
            };

            // Animated radius ---------------------------------------------------
            let base_r = if is_selected {
                // Pulsing grow/shrink on selected node
                let pulse = (t * 2.2).sin() * 0.5 + 0.5; // 0..1
                NODE_RADIUS * 1.6 + pulse * 2.5
            } else if is_hover {
                // Gentle continuous breathe on hover
                let pulse = (t * 1.8 + phase).sin() * 0.5 + 0.5;
                NODE_RADIUS * 1.6 + pulse * 1.5
            } else {
                NODE_RADIUS
            };
            let radius = base_r;

            // Selected: outer pulsing glow rings --------------------------------
            if is_selected {
                let pulse  = (t * 2.2).sin() * 0.5 + 0.5;
                let pulse2 = (t * 2.2 + 1.0).sin() * 0.5 + 0.5;
                painter.circle_filled(
                    screen, radius + 10.0 + pulse * 4.0,
                    Color32::from_rgba_premultiplied(255, 255, 255, (10.0 + pulse * 20.0) as u8),
                );
                painter.circle_filled(
                    screen, radius + 5.0 + pulse2 * 2.0,
                    Color32::from_rgba_premultiplied(255, 255, 255, (20.0 + pulse2 * 25.0) as u8),
                );
            } else if is_matched {
                painter.circle_filled(
                    screen, radius + 5.0,
                    Color32::from_rgba_premultiplied(
                        base_color.r(), base_color.g(), base_color.b(), 35,
                    ),
                );
            }

            painter.circle_filled(screen, radius, base_color);
            painter.circle_stroke(
                screen,
                radius,
                Stroke::new(1.0, Color32::from_rgba_premultiplied(255, 255, 255, 80)),
            );

            // CPU heat ring – pulses faster with higher CPU --------------------
            if cpu > 5.0 {
                let speed  = 2.5 + cpu / 25.0;          // faster at high CPU
                let pulse  = (t * speed + phase).sin() * 0.5 + 0.5;
                let base_a = (cpu / 100.0 * 150.0 + 30.0) as u8;
                let alpha  = ((base_a as f32) * (0.4 + 0.6 * pulse)) as u8;
                let ring_r = radius + 2.5 + pulse * 2.0;
                painter.circle_stroke(
                    screen, ring_r,
                    Stroke::new(1.4, Color32::from_rgba_premultiplied(255, 65, 30, alpha)),
                );
            }

            // ── child-count badge ─────────────────────────────────────────────
            if n_children >= 3 {
                let badge_text = format!("×{}", n_children);
                let badge_fs  = (8.5 * self.zoom).clamp(7.0, 12.0);
                let bx = screen.x + NODE_RADIUS * 0.6;
                let by = screen.y - NODE_RADIUS * 0.9;
                let badge_col = depth_color(node.depth);
                let pill_bg = Color32::from_rgba_premultiplied(
                    (badge_col.r() / 2).saturating_add(20),
                    (badge_col.g() / 2).saturating_add(20),
                    (badge_col.b() / 2).saturating_add(20),
                    210,
                );
                let tw  = badge_fs * 0.55 * badge_text.len() as f32;
                let pad = 2.5;
                let pill = egui::Rect::from_center_size(
                    Pos2::new(bx + tw / 2.0 + pad, by),
                    Vec2::new(tw + pad * 2.0, badge_fs + 2.0),
                );
                painter.rect_filled(pill, badge_fs * 0.4, pill_bg);
                painter.text(
                    Pos2::new(bx + pad, by - badge_fs * 0.5),
                    egui::Align2::LEFT_TOP,
                    &badge_text,
                    FontId::proportional(badge_fs),
                    Color32::WHITE,
                );
            }

        }

        // ── label pass ────────────────────────────────────────────────────────
        // Show a label for:
        //   1. The selected node (always, highest priority)
        //   2. The hovered node  (always)
        //   3. Any visible node with >= 1 direct children (non-leaf)
        //   4. Any visible node that is the ONLY child of its parent –
        //      covers the leaf end of a 1-to-1 chain so both parent and
        //      child are labelled.

        let font_size = (10.5 * self.zoom).clamp(8.5, 14.5);
        let pad    = 3.5_f32;
        let line_h = font_size * 1.25;


        // Collect indices to label, deduplicating and keeping priority order.
        let mut to_label: Vec<usize> = Vec::new();
        let mut seen: HashSet<usize> = HashSet::new();

        // Priority 1 & 2: selected, hovered
        for maybe in [self.selected, self.hover] {
            if let Some(i) = maybe {
                if seen.insert(i) { to_label.push(i); }
            }
        }
        // Build a pid→idx map once for the parent-lookup below.
        let pid_to_idx: HashMap<u32, usize> = self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.info.as_ref().map(|inf| (inf.pid, i)))
            .collect();

        // Priority 3 & 4: non-leaf nodes + sole children of 1-child parents.
        for idx in 0..self.nodes.len() {
            if !self.is_visible(idx) { continue; }
            let node = &self.nodes[idx];

            // Rule 3: has at least one child
            let non_leaf = !node.children.is_empty();

            // Rule 4: this node is the sole child of its parent
            let sole_child = node.info.as_ref()
                .and_then(|i| i.parent_pid)
                .and_then(|pp| pid_to_idx.get(&pp))
                .map(|&pi| self.nodes[pi].children.len() == 1)
                .unwrap_or(false);

            // Rule 5: direct child of the virtual root (depth 0) –
            // these are top-level processes that appear alone on the
            // first ring and need a label for orientation.
            let root_child = node.depth == 0;

            if (non_leaf || sole_child || root_child) && seen.insert(idx) {
                to_label.push(idx);
            }
        }

        let mut placed_rects: Vec<egui::Rect> = Vec::new();

        for idx in to_label {
            if !self.is_visible(idx) { continue; }

            let node   = &self.nodes[idx];
            let screen = self.world_to_screen(node.x, node.y, center);
            if !rect.expand(60.0).contains(screen) { continue; }

            let info = match &node.info { Some(i) => i, None => continue };

            let is_selected  = self.selected == Some(idx);
            let is_hover     = self.hover    == Some(idx);
            let is_prominent = is_selected || is_hover;

            let node_r  = if is_prominent { NODE_RADIUS * 1.6 } else { NODE_RADIUS };
            let pid_fs  = (font_size * 0.88).max(7.5);

            let name_line = info.name.as_str();
            let pid_line  = format!("PID {}", info.pid);

            // Measure exact text widths using the font layout engine so the
            // background rect is never too narrow.
            let name_w = ui.fonts(|f| {
                f.layout_no_wrap(
                    name_line.to_string(),
                    FontId::monospace(font_size),
                    Color32::WHITE,
                ).rect.width()
            });
            let pid_w = ui.fonts(|f| {
                f.layout_no_wrap(
                    pid_line.clone(),
                    FontId::monospace(pid_fs),
                    Color32::WHITE,
                ).rect.width()
            });
            let text_w = name_w.max(pid_w);
            let text_h = line_h * 2.0;

            // Radial placement: put the label on the outward-facing side of
            // the node so labels on opposite sides of the tree don't collide.
            let on_right = node.x >= 0.0; // world-space: right half of tree
            let (lx, anchor) = if on_right {
                (screen.x + node_r + 5.0, egui::Align2::LEFT_TOP)
            } else {
                (screen.x - node_r - 5.0 - text_w, egui::Align2::LEFT_TOP)
            };
            let ly = screen.y - text_h * 0.5;

            let label_rect = egui::Rect::from_min_size(
                Pos2::new(lx - pad, ly - pad),
                Vec2::new(text_w + pad * 2.0, text_h + pad * 2.0),
            );

            // Collision check: skip non-prominent labels that overlap an
            // already-placed label rect.
            if !is_prominent {
                if placed_rects.iter().any(|r| r.intersects(label_rect)) {
                    continue;
                }
            }
            placed_rects.push(label_rect);

            let border_alpha: u8 = if is_prominent { 200 } else { 100 };
            let bg_alpha:     u8 = if is_prominent { 235 } else { 200 };

            painter.rect_filled(label_rect, 3.5,
                Color32::from_rgba_premultiplied(6, 8, 20, bg_alpha));
            painter.rect_stroke(label_rect, 3.5,
                Stroke::new(0.8, Color32::from_rgba_premultiplied(
                    depth_color(node.depth).r(),
                    depth_color(node.depth).g(),
                    depth_color(node.depth).b(),
                    border_alpha,
                )));

            // Name line.
            let name_col = if is_selected {
                Color32::WHITE
            } else if is_hover {
                Color32::from_rgb(230, 240, 255)
            } else {
                depth_color(node.depth)
            };
            painter.text(Pos2::new(lx, ly), anchor,
                name_line, FontId::monospace(font_size), name_col);

            // PID line (dimmer, slightly smaller).
            let pid_col = Color32::from_rgba_premultiplied(160, 175, 200, 200);
            painter.text(Pos2::new(lx, ly + line_h), anchor,
                &pid_line, FontId::monospace(pid_fs), pid_col);
        }

        // ── virtual root ──────────────────────────────────────────────────────
        // Orbiting dots — "heartbeat" of the system
        {
            const N_DOTS: usize = 6;
            let orbit_r = 14.0;
            for i in 0..N_DOTS {
                let a     = t * 0.7 + i as f32 * (std::f32::consts::TAU / N_DOTS as f32);
                let dot   = Pos2::new(root_screen.x + orbit_r * a.cos(),
                                      root_screen.y + orbit_r * a.sin());
                // each dot fades in/out with its own phase
                let alpha = ((a * 1.3).sin() * 0.5 + 0.5) * 180.0 + 50.0;
                painter.circle_filled(dot, 2.2,
                    Color32::from_rgba_premultiplied(200, 200, 255, alpha as u8));
            }
        }
        // Pulsing outer ring on the root node
        {
            let pulse = (t * 1.5).sin() * 0.5 + 0.5;
            painter.circle_stroke(root_screen, 9.0 + pulse * 4.0,
                Stroke::new(0.8, Color32::from_rgba_premultiplied(180, 190, 255, (40.0 + pulse * 60.0) as u8)));
        }
        painter.circle_filled(root_screen, 8.0, Color32::from_rgb(200, 200, 255));
        painter.circle_stroke(root_screen, 8.0, Stroke::new(1.5, Color32::WHITE));
        painter.text(
            Pos2 { x: root_screen.x, y: root_screen.y - 14.0 },
            egui::Align2::CENTER_BOTTOM,
            "System",
            FontId::proportional(11.0),
            Color32::from_rgb(200, 200, 255),
        );
    }
}



// ─── helper ───────────────────────────────────────────────────────────────────

fn proc_info(pid: Pid, p: &Process) -> ProcInfo {
    ProcInfo {
        pid: pid.as_u32(),
        name: p.name().to_string(),
        parent_pid: p.parent().map(|pp| pp.as_u32()),
        cpu: p.cpu_usage(),
        mem_kb: p.memory() / 1024,
        exe: p
            .exe()
            .map(|e| e.to_string_lossy().into_owned())
            .unwrap_or_default(),
    }
}

fn format_mem(kb: u64) -> String {
    if kb >= 1_048_576 {
        format!("{:.1} GB", kb as f64 / 1_048_576.0)
    } else if kb >= 1024 {
        format!("{:.1} MB", kb as f64 / 1024.0)
    } else {
        format!("{} KB", kb)
    }
}

// ─── eframe App ──────────────────────────────────────────────────────────────

impl eframe::App for RadialApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.last_update.elapsed() >= Duration::from_secs(UPDATE_INTERVAL_SECS) {
            self.refresh();
        }

        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.selected = None;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::R)) {
            self.refresh();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Home)) {
            self.zoom   = 1.0;
            self.offset = Vec2::ZERO;
        }

        // ── side panel ───────────────────────────────────────────────────────
        egui::SidePanel::left("info_panel")
            .min_width(220.0)
            .max_width(320.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.heading("🔄 Radial Process Tree");
                ui.separator();

                ui.label("🔍 Search (name / PID):");
                let mut q = self.search.clone();
                if ui.text_edit_singleline(&mut q).changed() {
                    self.update_search(&q);
                }
                if !self.search.is_empty() {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("{} match(es)", self.matched.len()))
                                .color(Color32::from_rgb(255, 230, 80))
                                .small(),
                        );
                        if ui.small_button("✕ Clear").clicked() {
                            self.update_search("");
                        }
                    });
                }

                ui.add_space(4.0);
                ui.separator();

                let elapsed   = self.last_update.elapsed().as_secs();
                let remaining = UPDATE_INTERVAL_SECS.saturating_sub(elapsed);
                ui.horizontal(|ui| {
                    if ui.button("⟳  Refresh now  [R]").clicked() {
                        self.refresh();
                    }
                    ui.label(
                        egui::RichText::new(format!("({}s)", remaining))
                            .color(Color32::GRAY)
                            .small(),
                    );
                });

                ui.separator();

                ui.horizontal(|ui| {
                    ui.label("Zoom:");
                    if ui.small_button("−").clicked() {
                        self.zoom = (self.zoom * 0.8).max(0.05);
                    }
                    ui.label(format!("{:.0}%", self.zoom * 100.0));
                    if ui.small_button("+").clicked() {
                        self.zoom = (self.zoom * 1.25).min(10.0);
                    }
                    if ui.small_button("⌂ [Home]").clicked() {
                        self.zoom   = 1.0;
                        self.offset = Vec2::ZERO;
                    }
                });

                ui.separator();

                // global stats
                // sysinfo reports cpu_usage() per-core (0-100 each), so the
                // raw sum can exceed 100% on multi-core systems.  Dividing by
                // the logical CPU count matches Windows Task Manager behaviour.
                let num_cpus = self.sys.cpus().len().max(1) as f32;
                let total_cpu: f32 = self.nodes.iter()
                    .filter_map(|n| n.info.as_ref())
                    .map(|i| i.cpu)
                    .sum::<f32>() / num_cpus;
                let total_mem: u64 = self.nodes.iter()
                    .filter_map(|n| n.info.as_ref())
                    .map(|i| i.mem_kb)
                    .sum();

                egui::Grid::new("stats_grid")
                    .num_columns(2)
                    .striped(true)
                    .show(ui, |ui| {
                        ui.label("Processes");
                        ui.label(
                            egui::RichText::new(self.nodes.len().to_string())
                                .color(Color32::from_rgb(150, 200, 255)),
                        );
                        ui.end_row();

                        ui.label("Total CPU");
                        let cpu_color = if total_cpu > 80.0 {
                            Color32::from_rgb(255, 80, 60)
                        } else if total_cpu > 40.0 {
                            Color32::from_rgb(255, 180, 60)
                        } else {
                            Color32::from_rgb(100, 220, 100)
                        };
                        ui.label(
                            egui::RichText::new(format!("{:.1}%", total_cpu))
                                .color(cpu_color),
                        );
                        ui.end_row();

                        ui.label("Total Mem");
                        ui.label(
                            egui::RichText::new(format_mem(total_mem))
                                .color(Color32::from_rgb(180, 150, 255)),
                        );
                        ui.end_row();
                    });

                ui.add_space(4.0);
                ui.separator();

                // selected process details
                if let Some(sel) = self.selected {
                    if let Some(node) = self.nodes.get(sel) {
                        if let Some(info) = &node.info {
                            ui.label(egui::RichText::new("Selected Process").strong());
                            ui.add_space(4.0);

                            egui::Grid::new("proc_detail")
                                .num_columns(2)
                                .striped(true)
                                .show(ui, |ui| {
                                    ui.label("Name");
                                    ui.label(
                                        egui::RichText::new(&info.name)
                                            .color(depth_color(node.depth)),
                                    );
                                    ui.end_row();

                                    ui.label("PID");
                                    ui.label(info.pid.to_string());
                                    ui.end_row();

                                    ui.label("Parent PID");
                                    ui.label(
                                        info.parent_pid
                                            .map(|p| p.to_string())
                                            .unwrap_or_else(|| "—".to_string()),
                                    );
                                    ui.end_row();

                                    ui.label("CPU");
                                    ui.label(format!("{:.1}%", info.cpu));
                                    ui.end_row();

                                    ui.label("Memory");
                                    ui.label(format_mem(info.mem_kb));
                                    ui.end_row();

                                    ui.label("Depth");
                                    ui.label(node.depth.to_string());
                                    ui.end_row();

                                    ui.label("Children");
                                    ui.label(node.children.len().to_string());
                                    ui.end_row();

                                    ui.label("Subtree");
                                    ui.label(node.subtree_size.to_string());
                                    ui.end_row();
                                });

                            if !info.exe.is_empty() {
                                ui.add_space(4.0);
                                ui.label(
                                    egui::RichText::new(&info.exe)
                                        .small()
                                        .color(Color32::GRAY),
                                );
                            }

                            // Determine the button label and whether the parent
                            // node exists in our list (it may have exited).
                            let parent_in_tree = info.parent_pid.and_then(|pp| {
                                self.nodes.iter().position(|n| {
                                    n.info.as_ref().map(|i| i.pid) == Some(pp)
                                })
                            });

                            let btn_label = match (info.parent_pid, parent_in_tree) {
                                (Some(pp), Some(_)) => format!("↑ Go to parent (PID {})", pp),
                                (Some(pp), None)    => format!("↑ Go to System root  (parent PID {} not found)", pp),
                                (None, _)           => "↑ Go to System root".to_string(),
                            };

                            if ui.button(&btn_label).clicked() {
                                match parent_in_tree {
                                    Some(pi) => {
                                        // Parent exists — select and centre it.
                                        self.selected = Some(pi);
                                        self.offset = Vec2 {
                                            x: -self.nodes[pi].x,
                                            y: -self.nodes[pi].y,
                                        };
                                    }
                                    None => {
                                        // Parent not in list (exited / virtual root).
                                        // Centre the view on the System origin (0, 0).
                                        self.selected = None;
                                        self.offset   = Vec2::ZERO;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    ui.label(
                        egui::RichText::new("Click a node to inspect")
                            .color(Color32::GRAY)
                            .small(),
                    );
                }

                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    ui.add_space(4.0);
                    ui.separator();
                    ui.label(
                        egui::RichText::new("Scroll: zoom  |  Drag: pan  |  Click: select")
                            .small()
                            .color(Color32::DARK_GRAY),
                    );
                    ui.label(
                        egui::RichText::new("Esc: deselect  |  R: refresh  |  Home: reset")
                            .small()
                            .color(Color32::DARK_GRAY),
                    );
                });
            });

        // ── main canvas ───────────────────────────────────────────────────────
        egui::CentralPanel::default()
            .frame(egui::Frame::none())
            .show(ctx, |ui| {
                let rect   = ui.available_rect_before_wrap();
                let center = rect.center();

                let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());

                // scroll to zoom
                let scroll_delta = ctx.input(|i| i.smooth_scroll_delta.y);
                if rect.contains(ctx.input(|i| i.pointer.hover_pos().unwrap_or_default()))
                    && scroll_delta != 0.0
                {
                    let factor   = (scroll_delta * 0.001 + 1.0).clamp(0.5, 2.0);
                    let old_zoom = self.zoom;
                    self.zoom    = (self.zoom * factor).clamp(0.05, 10.0);
                    if let Some(cursor) = ctx.input(|i| i.pointer.hover_pos()) {
                        let wx = (cursor.x - center.x) / old_zoom - self.offset.x;
                        let wy = (cursor.y - center.y) / old_zoom - self.offset.y;
                        self.offset.x = (cursor.x - center.x) / self.zoom - wx;
                        self.offset.y = (cursor.y - center.y) / self.zoom - wy;
                    }
                }

                // drag to pan
                if response.dragged() {
                    self.offset += response.drag_delta() / self.zoom;
                }

                // hover
                self.hover = ctx
                    .input(|i| i.pointer.hover_pos())
                    .filter(|p| rect.contains(*p))
                    .and_then(|p| self.node_at(p, center));

                // click to select
                if response.clicked() {
                    if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                        self.selected = self.node_at(pos, center);
                        if let Some(sel) = self.selected {
                            let n = &self.nodes[sel];
                            self.offset = Vec2 { x: -n.x, y: -n.y };
                        }
                    }
                }

                // tooltip
                if let Some(h) = self.hover {
                    if let Some(node) = self.nodes.get(h) {
                        if let Some(info) = &node.info {
                            egui::show_tooltip_at_pointer(
                                ctx,
                                egui::Id::new("node_tooltip"),
                                |ui: &mut egui::Ui| {
                                    ui.label(
                                        egui::RichText::new(&info.name)
                                            .strong()
                                            .color(depth_color(node.depth)),
                                    );
                                    ui.label(format!(
                                        "PID: {}  |  CPU: {:.1}%  |  Mem: {}",
                                        info.pid,
                                        info.cpu,
                                        format_mem(info.mem_kb)
                                    ));
                                    ui.label(format!(
                                        "Children: {}  |  Subtree size: {}",
                                        node.children.len(),
                                        node.subtree_size
                                    ));
                                },
                            );
                        }
                    }
                }

                let t = self.start_time.elapsed().as_secs_f32();
                self.draw(ui, center, rect, t);
            });

        // Continuous repaint for smooth animation.
        ctx.request_repaint();
    }
}

// ─── main ─────────────────────────────────────────────────────────────────────

/// Map a PID to a visually distinct HSV colour.
/// Uses the golden-ratio hashing trick so nearby PIDs get very different hues.
fn pid_to_hue_color(pid: u32) -> Color32 {
    let hue = (pid as f32 * 0.618_034) % 1.0;
    hsv_to_rgb(hue, 0.72, 0.90)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> Color32 {
    let h6 = (h * 6.0).rem_euclid(6.0);
    let c  = v * s;
    let x  = c * (1.0 - (h6 % 2.0 - 1.0).abs());
    let m  = v - c;
    let (r, g, b) = match h6 as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Color32::from_rgb(
        ((r + m) * 255.0) as u8,
        ((g + m) * 255.0) as u8,
        ((b + m) * 255.0) as u8,
    )
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Radial Process Tree")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([800.0, 600.0])
            .with_fullscreen(true),
        ..Default::default()
    };

    eframe::run_native(
        "Radial Process Tree",
        options,
        Box::new(|_cc| Box::new(RadialApp::default())),
    )
}