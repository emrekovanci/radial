#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui::{self, Color32, FontId, Pos2, Stroke, Vec2};
use sysinfo::{Pid, Process, System};
use std::collections::HashMap;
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
    last_update: Instant,
    search: String,
    matched: Vec<usize>,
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
            last_update: Instant::now() - Duration::from_secs(UPDATE_INTERVAL_SECS + 1),
            search: String::new(),
            matched: Vec::new(),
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
        self.matched = if self.search.is_empty() {
            Vec::new()
        } else {
            self.nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| {
                    n.info
                        .as_ref()
                        .map(|i| {
                            i.name.to_lowercase().contains(&self.search)
                                || i.pid.to_string().contains(&self.search)
                        })
                        .unwrap_or(false)
                })
                .map(|(idx, _)| idx)
                .collect()
        };
    }

    // ── hit test ──────────────────────────────────────────────────────────────

    fn node_at(&self, screen_pos: Pos2, center: Pos2) -> Option<usize> {
        let threshold = NODE_RADIUS * 2.5 / self.zoom;
        let world = self.screen_to_world(screen_pos, center);
        let mut best: Option<(usize, f32)> = None;
        for (idx, node) in self.nodes.iter().enumerate() {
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

    fn draw(&mut self, ui: &mut egui::Ui, center: Pos2, rect: egui::Rect) {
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
        for node in &self.nodes {
            let ns = self.world_to_screen(node.x, node.y, center);
            for &ci in &node.children {
                let child = &self.nodes[ci];
                let cs = self.world_to_screen(child.x, child.y, center);
                // thinner/more transparent when the child ring is dense
                let alpha = if node.children.len() > 12 { 60u8 } else { 130u8 };
                painter.line_segment(
                    [ns, cs],
                    Stroke::new(0.7, Color32::from_rgba_premultiplied(80, 105, 140, alpha)),
                );
            }
        }
        for &ri in &self.root_children {
            let node = &self.nodes[ri];
            let ns = self.world_to_screen(node.x, node.y, center);
            painter.line_segment(
                [root_screen, ns],
                Stroke::new(0.8, Color32::from_rgba_premultiplied(80, 100, 130, 100)),
            );
        }

        // ── pass 3: nodes ─────────────────────────────────────────────────────
        for idx in 0..self.nodes.len() {
            let node = &self.nodes[idx];
            let screen = self.world_to_screen(node.x, node.y, center);

            if !rect.expand(NODE_RADIUS * 4.0).contains(screen) {
                continue;
            }

            let is_selected = self.selected == Some(idx);
            let is_hover    = self.hover    == Some(idx);
            let is_matched  = self.matched.contains(&idx);
            let n_children  = node.children.len();

            let base_color = if is_selected {
                Color32::WHITE
            } else if is_matched {
                Color32::from_rgb(255, 240, 80)
            } else {
                depth_color(node.depth)
            };

            // nodes with many children are drawn slightly bigger so the badge fits
            let importance = if n_children > 0 {
                1.0 + (n_children as f32).ln() * 0.08
            } else {
                1.0
            };
            let base_r = NODE_RADIUS * importance;
            let radius_unclamped = if is_selected || is_hover {
                (base_r * 1.6 * self.zoom.sqrt()).clamp(3.0, 22.0)
            } else {
                (base_r * self.zoom.sqrt()).clamp(2.0, 18.0)
            };

            // Clamp radius so the drawn circle never physically overlaps its
            // angular neighbours.  The arc a node occupies on its ring is:
            //   arc_screen = ring_radius_world * zoom * angle_span
            // Two adjacent nodes each contribute radius on each side, so the
            // maximum safe radius is arc_screen * 0.44 (leaving ~12% gap).
            let angle_span = node.angle_end - node.angle_start;
            let ring_r_world = (node.depth as f32 + 1.0) * self.radius_step;
            let arc_screen = ring_r_world * self.zoom * angle_span;
            let max_r_packing = (arc_screen * 0.44).max(2.0);
            let radius = radius_unclamped.min(max_r_packing);

            // glow / halo
            if is_selected || is_matched {
                painter.circle_filled(
                    screen,
                    radius + 5.0,
                    Color32::from_rgba_premultiplied(
                        base_color.r(),
                        base_color.g(),
                        base_color.b(),
                        35,
                    ),
                );
            }

            painter.circle_filled(screen, radius, base_color);
            painter.circle_stroke(
                screen,
                radius,
                Stroke::new(1.0, Color32::from_rgba_premultiplied(255, 255, 255, 80)),
            );

            // ── child-count badge ─────────────────────────────────────────────
            // Show a small badge only when there are enough children to be
            // confusing AND the node is reasonably visible on screen.
            let badge_threshold = 3;
            if n_children >= badge_threshold && radius >= 4.0 {
                let badge_text = format!("×{}", n_children);
                let badge_fs   = (8.5 * self.zoom).clamp(7.0, 12.0);
                // badge background pill
                let bx = screen.x + radius * 0.6;
                let by = screen.y - radius * 0.9;
                let badge_col = depth_color(node.depth);
                let pill_bg = Color32::from_rgba_premultiplied(
                    (badge_col.r() / 2).saturating_add(20),
                    (badge_col.g() / 2).saturating_add(20),
                    (badge_col.b() / 2).saturating_add(20),
                    210,
                );
                // measure text roughly: ~5.5 px per char at size 9
                let tw = badge_fs * 0.55 * badge_text.len() as f32;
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

        // ── label pass (collision-detected) ───────────────────────────────────
        // Priority: selected first, hovered second, then shallowest depth first.
        // A label is only drawn when it doesn't overlap an already-placed label,
        // except for selected/hovered nodes which always get their label.
        let font_size = (10.5 * self.zoom).clamp(8.5, 14.5);
        let pad = 3.5_f32;
        let char_w = font_size * 0.60;
        let line_h = font_size * 1.25;

        // Pre-compute every visible node's screen position once.
        // This is used to check whether a label area is physically clear of
        // other nodes – the rule is symmetric and order-independent, so every
        // node gets the exact same treatment at the same zoom level.
        let screens: Vec<Option<Pos2>> = (0..self.nodes.len())
            .map(|i| {
                let n = &self.nodes[i];
                let s = self.world_to_screen(n.x, n.y, center);
                if rect.expand(60.0).contains(s) { Some(s) } else { None }
            })
            .collect();

        for idx in 0..self.nodes.len() {
            let screen = match screens[idx] { Some(s) => s, None => continue };

            let node = &self.nodes[idx];
            let is_selected = self.selected == Some(idx);
            let is_hover    = self.hover    == Some(idx);
            let forced      = is_selected || is_hover;

            // Below this zoom ordinary labels are fully hidden.
            if !forced && self.zoom < 0.7 { continue; }

            let info = match &node.info { Some(i) => i, None => continue };

            // Node screen radius (mirrors the node-draw pass).
            let n_ch   = node.children.len();
            let imp    = if n_ch > 0 { 1.0 + (n_ch as f32).ln() * 0.08 } else { 1.0 };
            let base_r = NODE_RADIUS * imp;
            let node_r = if forced {
                (base_r * 1.6 * self.zoom.sqrt()).clamp(3.0, 22.0)
            } else {
                (base_r * self.zoom.sqrt()).clamp(2.0, 18.0)
            };

            let name_line = info.name.as_str();
            let pid_line  = format!("PID {}", info.pid);

            let text_w = name_line.len().max(pid_line.len()) as f32 * char_w;
            let text_h = line_h * 2.0;

            let lx = screen.x + node_r + 5.0;
            let ly = screen.y - text_h * 0.5;
            let label_rect = egui::Rect::from_min_size(
                Pos2::new(lx - pad, ly - pad),
                Vec2::new(text_w + pad * 2.0, text_h + pad * 2.0),
            );

            // Symmetric space check: hide the label if any OTHER node's
            // centre falls inside the label rectangle.  This is the same
            // test for every node regardless of iteration order, so the
            // result is fully consistent at any zoom level.
            if !forced {
                let crowded = screens.iter().enumerate().any(|(j, &s)| {
                    j != idx && s.map(|p| label_rect.contains(p)).unwrap_or(false)
                });
                if crowded { continue; }
            }

            // Solid background for contrast.
            let bg_alpha: u8 = if forced { 230 } else { 185 };
            painter.rect_filled(
                label_rect,
                3.5,
                Color32::from_rgba_premultiplied(6, 8, 20, bg_alpha),
            );
            painter.rect_stroke(
                label_rect,
                3.5,
                Stroke::new(
                    0.6,
                    Color32::from_rgba_premultiplied(
                        depth_color(node.depth).r(),
                        depth_color(node.depth).g(),
                        depth_color(node.depth).b(),
                        if forced { 180 } else { 80 },
                    ),
                ),
            );

            // Name line.
            let name_col = if is_selected {
                Color32::WHITE
            } else if is_hover {
                Color32::from_rgb(230, 240, 255)
            } else {
                depth_color(node.depth)
            };
            painter.text(
                Pos2::new(lx, ly),
                egui::Align2::LEFT_TOP,
                name_line,
                FontId::monospace(font_size),
                name_col,
            );

            // PID line (dimmer, slightly smaller).
            let pid_fs  = (font_size * 0.88).max(7.5);
            let pid_col = Color32::from_rgba_premultiplied(160, 175, 200, 200);
            painter.text(
                Pos2::new(lx, ly + line_h),
                egui::Align2::LEFT_TOP,
                &pid_line,
                FontId::monospace(pid_fs),
                pid_col,
            );
        }

        // ── virtual root ──────────────────────────────────────────────────────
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
                let total_cpu: f32 = self.nodes.iter()
                    .filter_map(|n| n.info.as_ref())
                    .map(|i| i.cpu)
                    .sum();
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

                            if let Some(ppid) = info.parent_pid {
                                if ui.button(format!("↑ Go to parent ({})", ppid)).clicked() {
                                    if let Some(pi) = self.nodes.iter().position(|n| {
                                        n.info.as_ref().map(|i| i.pid) == Some(ppid)
                                    }) {
                                        self.selected = Some(pi);
                                        self.offset = Vec2 {
                                            x: -self.nodes[pi].x,
                                            y: -self.nodes[pi].y,
                                        };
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

                self.draw(ui, center, rect);
            });

        ctx.request_repaint_after(Duration::from_millis(500));
    }
}

// ─── main ─────────────────────────────────────────────────────────────────────

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Radial Process Tree")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([800.0, 600.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Radial Process Tree",
        options,
        Box::new(|_cc| Box::new(RadialApp::default())),
    )
}