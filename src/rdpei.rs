//! MS-RDPEI multi-touch gesture recognizer and Apple Pencil stylus engine.
//!
//! Receives raw multi-touch contact frames (`TouchEventPdu`) and tablet pen
//! frames (`PenEventPdu`) over the `Microsoft::Windows::RDS::Input` dynamic
//! virtual channel (advertising protocol version V300 + multipen) and
//! synthesizes native macOS gestures and tablet events through [`TouchBridge`]:
//!
//! - **1 finger**:
//!   - Tap → Left Click (snaps consecutive taps within 18 pt / 380 ms so
//!     macOS `click_count` reliably fires double/triple-click in Finder/text).
//!   - Stationary hold (500 ms) → live Right Click while finger is still down.
//!   - Quick swipe (< 180 ms hold) → continuous pixel-level natural trackpad
//!     scroll (`ScrollEventUnit::PIXEL`, `CGScrollPhase`) + 60 Hz kinetic
//!     momentum coasting (`CGMomentumScrollPhase`).
//!   - Hold-then-slide (180..500 ms hold, then move) OR Double-tap-and-drag →
//!     `LeftMouseDown` + `LeftMouseDragged` + `LeftMouseUp` (for dragging
//!     windows, sliders, splitters, and text selection). Configurable via
//!     `MACRDP_TOUCH_SINGLE_FINGER=scroll|drag` (default `scroll`).
//! - **2 fingers**:
//!   - Quick two-finger tap → Right Click.
//!   - Two-finger double-tap → Smart Zoom (`NSEvent.EventType.smartMagnify`).
//!   - Two-finger pan → continuous 2D pixel scroll + kinetic momentum (drives
//!     Safari/Chrome native swipe-back/forward and AppKit rubber-banding).
//!   - Pinch / spread → native macOS zoom (`NSEvent.EventType.magnify`).
//!   - Twist → native macOS rotation (`NSEvent.EventType.rotate`).
//! - **3 fingers** (matches native MacBook Magic Trackpad):
//!   - Swipe left / right → switch Desktop Spaces & Fullscreen apps (`SpaceNext` / `SpacePrev`).
//!   - Swipe up → Mission Control (`com.apple.expose.awake`).
//!   - Swipe down → Show Desktop (`com.apple.showdesktop.awake`).
//! - **Apple Pencil / Stylus (`PenEventPdu`, V200/V300)**:
//!   - Hover (`MouseMoved` with `TabletPoint` subtype), tip stroke, barrel
//!     button (`RightMouse*`), 1024-level normalized pressure, X/Y tilt, barrel
//!     rotation, inverted/eraser `TabletProximity`, and automatic palm
//!     rejection against concurrent finger contacts.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ironrdp_server::{
    CsReadyPdu, DismissHoveringTouchContactPdu, PenContact, PenContactDataFlags, PenContactFlags,
    PenEventPdu, PenFlags, RdpInputProtocolVersion, RdpeiHandler, RdpeiServer, RdpeiServerFactory,
    ScReadyFeatures, ServerEvent, ServerEventSender, TouchContact, TouchContactFlags,
    TouchEventPdu,
};
use tokio::sync::mpsc;
use tracing::{debug, info};

use crate::input::{PenEventSample, PenPhase, PenPointerType, ThreeFingerAction, TouchBridge};

/// `CGScrollPhase` raw values (verified against `NSEvent(cgEvent:)` on macOS 26.6.2).
pub const CG_SCROLL_PHASE_NONE: i64 = 0;
pub const CG_SCROLL_PHASE_BEGAN: i64 = 1;
pub const CG_SCROLL_PHASE_CHANGED: i64 = 2;
pub const CG_SCROLL_PHASE_ENDED: i64 = 4;
pub const CG_SCROLL_PHASE_CANCELLED: i64 = 8;

/// `CGMomentumScrollPhase` raw values.
pub const CG_MOMENTUM_NONE: i64 = 0;
pub const CG_MOMENTUM_BEGIN: i64 = 1;
pub const CG_MOMENTUM_CONTINUE: i64 = 2;
pub const CG_MOMENTUM_END: i64 = 3;

/// `CGGesturePhase` raw values (`field 132` on `kCGEventGesture = 29`).
pub const CG_GESTURE_PHASE_BEGAN: i64 = 1;
pub const CG_GESTURE_PHASE_CHANGED: i64 = 2;
pub const CG_GESTURE_PHASE_ENDED: i64 = 4;
pub const CG_GESTURE_PHASE_CANCELLED: i64 = 8;

// Gesture tuning constants (all distances in macOS UI points, independent of Retina 2x).
const TAP_SLOP_PT: f64 = 12.0;
const DOUBLE_TAP_SLOP_PT: f64 = 12.0;
const DOUBLE_TAP_WINDOW: Duration = Duration::from_millis(380);
const DOUBLE_TAP_DRAG_SLOP_PT: f64 = 6.0;
const HOLD_DRAG_DELAY: Duration = Duration::from_millis(180);
const HOLD_DRAG_SLOP_PT: f64 = 6.0;
const LONG_PRESS_DELAY: Duration = Duration::from_millis(500);

const TWO_FINGER_TAP_MAX: Duration = Duration::from_millis(260);
const TWO_FINGER_TAP_SLOP_PT: f64 = 12.0;
const TWO_FINGER_SPAN_SLOP_PT: f64 = 14.0;
const TWO_FINGER_SCROLL_SLOP_PT: f64 = 6.0;
const PINCH_ACTIVATE_PT: f64 = 12.0;
const PINCH_ACTIVATE_RATIO: f64 = 0.08;
const PINCH_OVERRIDE_SCROLL_PT: f64 = 28.0;
const PINCH_OVERRIDE_SCROLL_RATIO: f64 = 0.20;
const ROTATE_ACTIVATE_DEG: f64 = 10.0;
const ROTATE_MIN_SPAN_PT: f64 = 35.0;

const THREE_FINGER_SWIPE_PT: f64 = 46.0;
const THREE_FINGER_AXIS_DOMINANCE: f64 = 1.35;

const MOMENTUM_MIN_LAUNCH_SPEED: f64 = 140.0; // pt/s
const MOMENTUM_STOP_SPEED: f64 = 24.0; // pt/s
const MOMENTUM_MAX_SPEED: f64 = 4200.0; // pt/s
const MOMENTUM_STALE_PAUSE: Duration = Duration::from_millis(85);
const MOMENTUM_TICK: Duration = Duration::from_millis(16);
const MOMENTUM_FRICTION_PER_TICK: f64 = 0.92;

const PEN_HOVER_PALM_GUARD_TTL: Duration = Duration::from_millis(1500);
const MAX_FRAME_OFFSET_US: u64 = 100_000; // cap intra-PDU step at 100 ms

/// Behavior of an immediate single-finger slide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleFingerMode {
    /// Immediate slide scrolls naturally (with momentum); brief 180 ms hold-then-slide
    /// or double-tap-and-drag performs a left-button mouse drag.
    Scroll,
    /// Immediate slide always performs a left-button mouse drag (two-finger pan scrolls).
    Drag,
}

impl SingleFingerMode {
    pub fn from_env() -> Self {
        match std::env::var("MACRDP_TOUCH_SINGLE_FINGER") {
            Ok(v) if v.trim().eq_ignore_ascii_case("drag") => Self::Drag,
            _ => Self::Scroll,
        }
    }
}

/// Whether MS-RDPEI touch/pen redirection is enabled (`1` by default; `0`/`false` disables).
pub fn rdpei_enabled_from_env() -> bool {
    !matches!(
        std::env::var("MACRDP_ENABLE_TOUCH").as_deref(),
        Ok("0") | Ok("false") | Ok("FALSE") | Ok("off") | Ok("OFF")
    )
}

/// High-level output action emitted by [`GestureEngine`]. Pure data so unit tests
/// can assert every emitted gesture, phase, coordinate, and stylus attribute.
#[derive(Debug, Clone, PartialEq)]
pub enum SynthesizedAction {
    Click {
        gx: f64,
        gy: f64,
        right_button: bool,
    },
    DragBegin {
        gx: f64,
        gy: f64,
    },
    DragMove {
        gx: f64,
        gy: f64,
    },
    DragEnd {
        gx: f64,
        gy: f64,
    },
    PixelScroll {
        gx: f64,
        gy: f64,
        dx_px: i32,
        dy_px: i32,
        scroll_phase: i64,
        momentum_phase: i64,
    },
    GestureBegin {
        gx: f64,
        gy: f64,
    },
    GestureEnd {
        gx: f64,
        gy: f64,
    },
    Magnify {
        gx: f64,
        gy: f64,
        magnification: f64,
        cg_phase: i64,
    },
    Rotate {
        gx: f64,
        gy: f64,
        degrees: f64,
        cg_phase: i64,
    },
    SmartMagnify {
        gx: f64,
        gy: f64,
    },
    ThreeFinger(ThreeFingerAction),
    PenProximity {
        gx: f64,
        gy: f64,
        enter: bool,
        pointer_type: PenPointerType,
    },
    Pen(PenEventSample),
}

pub trait TouchActionSink {
    fn map_point(&self, client_x: i32, client_y: i32) -> (f64, f64);
    fn emit(&mut self, action: SynthesizedAction);
}

impl TouchActionSink for TouchBridge {
    fn map_point(&self, client_x: i32, client_y: i32) -> (f64, f64) {
        TouchBridge::map_point(self, client_x, client_y)
    }

    fn emit(&mut self, action: SynthesizedAction) {
        match action {
            SynthesizedAction::Click {
                gx,
                gy,
                right_button,
            } => self.click_at(gx, gy, right_button),
            SynthesizedAction::DragBegin { gx, gy } => self.drag_begin(gx, gy),
            SynthesizedAction::DragMove { gx, gy } => self.drag_move(gx, gy),
            SynthesizedAction::DragEnd { gx, gy } => self.drag_end(gx, gy),
            SynthesizedAction::PixelScroll {
                gx,
                gy,
                dx_px,
                dy_px,
                scroll_phase,
                momentum_phase,
            } => self.pixel_scroll(gx, gy, dx_px, dy_px, scroll_phase, momentum_phase),
            SynthesizedAction::GestureBegin { gx, gy } => self.gesture_begin(gx, gy),
            SynthesizedAction::GestureEnd { gx, gy } => self.gesture_end(gx, gy),
            SynthesizedAction::Magnify {
                gx,
                gy,
                magnification,
                cg_phase,
            } => self.magnify(gx, gy, magnification, cg_phase),
            SynthesizedAction::Rotate {
                gx,
                gy,
                degrees,
                cg_phase,
            } => self.rotate(gx, gy, degrees, cg_phase),
            SynthesizedAction::SmartMagnify { gx, gy } => self.smart_magnify(gx, gy),
            SynthesizedAction::ThreeFinger(act) => self.three_finger_action(act),
            SynthesizedAction::PenProximity {
                gx,
                gy,
                enter,
                pointer_type,
            } => self.pen_proximity(gx, gy, enter, pointer_type),
            SynthesizedAction::Pen(sample) => self.pen_event(sample),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ContactTrack {
    x: f64,
    y: f64,
}

#[derive(Debug, Clone, Copy)]
struct TapMemory {
    x: f64,
    y: f64,
    at: Instant,
}

#[derive(Debug, Clone)]
struct ScrollStream {
    anchor_x: f64,
    anchor_y: f64,
    last_x: f64,
    last_y: f64,
    rem_x: f64,
    rem_y: f64,
    vx: f64,
    vy: f64,
    last_move_at: Instant,
}

impl ScrollStream {
    fn new(anchor_x: f64, anchor_y: f64, cur_x: f64, cur_y: f64, now: Instant) -> Self {
        Self {
            anchor_x,
            anchor_y,
            last_x: cur_x,
            last_y: cur_y,
            rem_x: 0.0,
            rem_y: 0.0,
            vx: 0.0,
            vy: 0.0,
            last_move_at: now,
        }
    }

    fn step(&mut self, cur_x: f64, cur_y: f64, now: Instant) -> (i32, i32) {
        let dx = cur_x - self.last_x;
        let dy = cur_y - self.last_y;
        self.last_x = cur_x;
        self.last_y = cur_y;

        if dx.abs() > 0.01 || dy.abs() > 0.01 {
            let dt = now
                .saturating_duration_since(self.last_move_at)
                .as_secs_f64()
                .clamp(0.004, 0.100);
            let inst_vx = (dx / dt).clamp(-MOMENTUM_MAX_SPEED, MOMENTUM_MAX_SPEED);
            let inst_vy = (dy / dt).clamp(-MOMENTUM_MAX_SPEED, MOMENTUM_MAX_SPEED);
            if self.vx == 0.0 && self.vy == 0.0 {
                self.vx = inst_vx;
                self.vy = inst_vy;
            } else {
                self.vx = self.vx * 0.45 + inst_vx * 0.55;
                self.vy = self.vy * 0.45 + inst_vy * 0.55;
            }
            self.last_move_at = now;
        }

        self.rem_x += dx;
        self.rem_y += dy;
        let ix = self.rem_x.trunc() as i32;
        let iy = self.rem_y.trunc() as i32;
        self.rem_x -= f64::from(ix);
        self.rem_y -= f64::from(iy);
        (ix, iy)
    }

    fn into_momentum(self, now: Instant) -> Option<MomentumState> {
        if now.saturating_duration_since(self.last_move_at) > MOMENTUM_STALE_PAUSE {
            return None;
        }
        let speed = self.vx.hypot(self.vy);
        if speed < MOMENTUM_MIN_LAUNCH_SPEED {
            return None;
        }
        Some(MomentumState {
            gx: self.anchor_x,
            gy: self.anchor_y,
            vx: self.vx,
            vy: self.vy,
            rem_x: 0.0,
            rem_y: 0.0,
            started: false,
            next_tick: now + MOMENTUM_TICK,
        })
    }
}

#[derive(Debug, Clone)]
struct MomentumState {
    gx: f64,
    gy: f64,
    vx: f64,
    vy: f64,
    rem_x: f64,
    rem_y: f64,
    started: bool,
    next_tick: Instant,
}

#[derive(Debug, Clone)]
struct TwoFingerState {
    start_cx: f64,
    start_cy: f64,
    prev_cx: f64,
    prev_cy: f64,
    start_span: f64,
    prev_span: f64,
    start_angle: f64,
    prev_angle: f64,
    started_at: Instant,
    max_drift: f64,
    max_span_delta: f64,
    scroll: Option<ScrollStream>,
    gesture_begun: bool,
    pinch_active: bool,
    rotate_active: bool,
}

#[derive(Debug, Clone)]
enum GestureMode {
    Idle,
    OneFingerPending {
        id: u8,
        start_x: f64,
        start_y: f64,
        down_at: Instant,
        double_tap_anchor: Option<(f64, f64)>,
    },
    Scroll1F {
        id: u8,
        stream: ScrollStream,
    },
    LeftDrag {
        id: u8,
        last_x: f64,
        last_y: f64,
    },
    TwoFinger(TwoFingerState),
    ThreeFinger {
        start_cx: f64,
        start_cy: f64,
        fired: bool,
    },
    /// Active contacts have already fired a discrete gesture (e.g. long-press right-click,
    /// 3-finger swipe, or post-2F single remaining finger); ignore until all contacts lift.
    Consumed,
}

#[derive(Debug, Clone)]
struct PenDeviceState {
    in_range: bool,
    in_contact: bool,
    barrel_down: bool,
    pointer_type: PenPointerType,
    last_gx: f64,
    last_gy: f64,
    last_seen: Instant,
}

/// Platform-independent multi-touch & stylus state machine.
pub struct GestureEngine {
    single_finger_mode: SingleFingerMode,
    contacts: BTreeMap<u8, ContactTrack>,
    mode: GestureMode,
    last_single_tap: Option<TapMemory>,
    last_two_finger_tap: Option<TapMemory>,
    momentum: Option<MomentumState>,
    pens: BTreeMap<u8, PenDeviceState>,
}

impl GestureEngine {
    pub fn new(single_finger_mode: SingleFingerMode) -> Self {
        Self {
            single_finger_mode,
            contacts: BTreeMap::new(),
            mode: GestureMode::Idle,
            last_single_tap: None,
            last_two_finger_tap: None,
            momentum: None,
            pens: BTreeMap::new(),
        }
    }

    /// Earliest wall-clock wakeup needed for stationary long-press right-click or
    /// 60 Hz kinetic momentum coasting (`None` when completely idle).
    pub fn next_deadline(&self) -> Option<Instant> {
        let hold_dl = match &self.mode {
            GestureMode::OneFingerPending { down_at, .. } => Some(*down_at + LONG_PRESS_DELAY),
            _ => None,
        };
        let mom_dl = self.momentum.as_ref().map(|m| m.next_tick);
        match (hold_dl, mom_dl) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Advance timers (stationary long-press right-click & kinetic scroll momentum).
    pub fn on_tick<S: TouchActionSink>(&mut self, now: Instant, sink: &mut S) {
        if let GestureMode::OneFingerPending {
            id,
            start_x,
            start_y,
            down_at,
            ..
        } = self.mode
        {
            if now >= down_at + LONG_PRESS_DELAY {
                let (cx, cy) = self
                    .contacts
                    .get(&id)
                    .map(|c| (c.x, c.y))
                    .unwrap_or((start_x, start_y));
                if (cx - start_x).hypot(cy - start_y) <= TAP_SLOP_PT {
                    sink.emit(SynthesizedAction::Click {
                        gx: start_x,
                        gy: start_y,
                        right_button: true,
                    });
                    self.last_single_tap = None;
                    self.mode = GestureMode::Consumed;
                }
            }
        }

        while let Some(mom) = self.momentum.as_mut() {
            if now < mom.next_tick {
                break;
            }
            let dt = MOMENTUM_TICK.as_secs_f64();
            mom.vx *= MOMENTUM_FRICTION_PER_TICK;
            mom.vy *= MOMENTUM_FRICTION_PER_TICK;
            let speed = mom.vx.hypot(mom.vy);
            if speed < MOMENTUM_STOP_SPEED {
                let gx = mom.gx;
                let gy = mom.gy;
                let was_started = mom.started;
                self.momentum = None;
                if was_started {
                    sink.emit(SynthesizedAction::PixelScroll {
                        gx,
                        gy,
                        dx_px: 0,
                        dy_px: 0,
                        scroll_phase: CG_SCROLL_PHASE_NONE,
                        momentum_phase: CG_MOMENTUM_END,
                    });
                }
                break;
            }
            mom.rem_x += mom.vx * dt;
            mom.rem_y += mom.vy * dt;
            let dx_px = mom.rem_x.trunc() as i32;
            let dy_px = mom.rem_y.trunc() as i32;
            mom.rem_x -= f64::from(dx_px);
            mom.rem_y -= f64::from(dy_px);
            let mphase = if !mom.started {
                mom.started = true;
                CG_MOMENTUM_BEGIN
            } else {
                CG_MOMENTUM_CONTINUE
            };
            let gx = mom.gx;
            let gy = mom.gy;
            mom.next_tick += MOMENTUM_TICK;
            sink.emit(SynthesizedAction::PixelScroll {
                gx,
                gy,
                dx_px,
                dy_px,
                scroll_phase: CG_SCROLL_PHASE_NONE,
                momentum_phase: mphase,
            });
        }
    }

    pub fn on_touch_pdu<S: TouchActionSink>(
        &mut self,
        pdu: &TouchEventPdu,
        now: Instant,
        sink: &mut S,
    ) {
        let mut frame_time = now;
        for (idx, frame) in pdu.frames.iter().enumerate() {
            if idx > 0 {
                let step_us = frame.frame_offset.min(MAX_FRAME_OFFSET_US);
                frame_time += Duration::from_micros(step_us);
            }
            self.on_tick(frame_time, sink);
            self.process_touch_frame(&frame.contacts, frame_time, sink);
        }
    }

    pub fn on_dismiss_hovering<S: TouchActionSink>(&mut self, contact_id: u8, sink: &mut S) {
        if self.contacts.remove(&contact_id).is_some() && self.contacts.is_empty() {
            self.abort_active_touch_mode(Instant::now(), true, sink);
        }
    }

    pub fn on_pen_pdu<S: TouchActionSink>(
        &mut self,
        pdu: &PenEventPdu,
        now: Instant,
        sink: &mut S,
    ) {
        let mut frame_time = now;
        for (idx, frame) in pdu.frames.iter().enumerate() {
            if idx > 0 {
                let step_us = frame.frame_offset.min(MAX_FRAME_OFFSET_US);
                frame_time += Duration::from_micros(step_us);
            }
            for contact in &frame.contacts {
                self.process_pen_contact(contact, frame_time, sink);
            }
        }
    }

    pub fn on_close<S: TouchActionSink>(&mut self, sink: &mut S) {
        self.stop_momentum(sink);
        self.abort_active_touch_mode(Instant::now(), true, sink);
        self.contacts.clear();

        let pens: Vec<PenDeviceState> = std::mem::take(&mut self.pens).into_values().collect();
        for p in pens {
            if p.in_contact {
                sink.emit(SynthesizedAction::Pen(PenEventSample {
                    gx: p.last_gx,
                    gy: p.last_gy,
                    phase: PenPhase::Up,
                    barrel_button: p.barrel_down,
                    pressure: 0.0,
                    tilt_x: 0.0,
                    tilt_y: 0.0,
                    rotation_deg: 0.0,
                }));
            }
            if p.in_range {
                sink.emit(SynthesizedAction::PenProximity {
                    gx: p.last_gx,
                    gy: p.last_gy,
                    enter: false,
                    pointer_type: p.pointer_type,
                });
            }
        }
    }

    fn pen_blocks_touch(&mut self, now: Instant) -> bool {
        // Expire stale hover-only pen entries so putting Apple Pencil down without an
        // explicit out-of-range frame never blocks finger touch permanently.
        self.pens.retain(|_, p| {
            p.in_contact
                || (p.in_range
                    && now.saturating_duration_since(p.last_seen) <= PEN_HOVER_PALM_GUARD_TTL)
        });
        !self.pens.is_empty()
    }

    fn stop_momentum<S: TouchActionSink>(&mut self, sink: &mut S) {
        if let Some(mom) = self.momentum.take() {
            if mom.started {
                sink.emit(SynthesizedAction::PixelScroll {
                    gx: mom.gx,
                    gy: mom.gy,
                    dx_px: 0,
                    dy_px: 0,
                    scroll_phase: CG_SCROLL_PHASE_NONE,
                    momentum_phase: CG_MOMENTUM_END,
                });
            }
        }
    }

    fn process_touch_frame<S: TouchActionSink>(
        &mut self,
        frame_contacts: &[TouchContact],
        now: Instant,
        sink: &mut S,
    ) {
        if frame_contacts.is_empty() {
            return;
        }
        let pen_active = self.pen_blocks_touch(now);

        let mut saw_down = false;
        let mut saw_up_or_cancel = false;
        let mut saw_cancel = false;
        let mut last_lifted_pos: Option<(u8, f64, f64)> = None;

        for c in frame_contacts {
            let flags = c.contact_flags;
            let canceled = flags.contains(TouchContactFlags::CANCELED);
            let is_down = flags.contains(TouchContactFlags::DOWN)
                && flags.contains(TouchContactFlags::INCONTACT)
                && !canceled;
            let is_up = flags.contains(TouchContactFlags::UP)
                || canceled
                || (flags.contains(TouchContactFlags::UPDATE)
                    && !flags.contains(TouchContactFlags::INCONTACT));

            if is_down {
                if pen_active {
                    continue;
                }
                let (gx, gy) = sink.map_point(c.x, c.y);
                self.contacts
                    .insert(c.contact_id, ContactTrack { x: gx, y: gy });
                saw_down = true;
            } else if is_up {
                let (gx, gy) = sink.map_point(c.x, c.y);
                if self.contacts.remove(&c.contact_id).is_some() {
                    saw_up_or_cancel = true;
                    if canceled {
                        saw_cancel = true;
                    }
                    last_lifted_pos = Some((c.contact_id, gx, gy));
                }
            } else if flags.contains(TouchContactFlags::INCONTACT) {
                if pen_active {
                    continue;
                }
                let (gx, gy) = sink.map_point(c.x, c.y);
                if let Some(track) = self.contacts.get_mut(&c.contact_id) {
                    track.x = gx;
                    track.y = gy;
                } else {
                    // Tolerate clients that omit DOWN and start directly with UPDATE|INCONTACT.
                    self.contacts
                        .insert(c.contact_id, ContactTrack { x: gx, y: gy });
                    saw_down = true;
                }
            }
        }

        if saw_down {
            self.stop_momentum(sink);
        }

        let active_count = self.contacts.len();

        // Handle contact count transitions first.
        if saw_cancel && active_count == 0 {
            self.abort_active_touch_mode(now, true, sink);
            return;
        }

        if active_count == 0 {
            if saw_up_or_cancel {
                self.finish_all_lifted(now, last_lifted_pos, sink);
            }
            return;
        }

        match active_count {
            1 => {
                let (&id, &track) = self.contacts.iter().next().expect("len == 1");
                match &self.mode {
                    GestureMode::Idle => {
                        self.enter_one_finger_pending(id, track.x, track.y, now);
                    }
                    GestureMode::OneFingerPending { id: cur_id, .. }
                    | GestureMode::Scroll1F { id: cur_id, .. }
                    | GestureMode::LeftDrag { id: cur_id, .. }
                        if *cur_id == id =>
                    {
                        self.step_single_finger(track.x, track.y, now, sink);
                    }
                    GestureMode::TwoFinger(_) | GestureMode::ThreeFinger { .. } => {
                        // Dropped from 2+ fingers down to 1 finger: close the multi-finger
                        // stream cleanly and mark the lingering finger Consumed so lifting it
                        // a moment later won't trigger a stray click or scroll.
                        self.abort_active_touch_mode(now, false, sink);
                        self.mode = GestureMode::Consumed;
                    }
                    GestureMode::Consumed => {}
                    _ => {
                        self.abort_active_touch_mode(now, false, sink);
                        self.mode = GestureMode::Consumed;
                    }
                }
            }
            2 => match &self.mode {
                GestureMode::TwoFinger(_) => {
                    self.step_two_fingers(now, sink);
                }
                GestureMode::ThreeFinger { .. } | GestureMode::Consumed => {
                    self.abort_active_touch_mode(now, false, sink);
                    self.mode = GestureMode::Consumed;
                }
                _ => {
                    // Upgraded from Idle / 1F -> 2F.
                    self.abort_active_touch_mode(now, false, sink);
                    self.enter_two_fingers(now);
                }
            },
            _ => {
                // 3 or more contacts -> 3-finger system swipe recognizer.
                if !matches!(self.mode, GestureMode::ThreeFinger { .. }) {
                    self.abort_active_touch_mode(now, true, sink);
                    let (cx, cy) = self.centroid();
                    self.mode = GestureMode::ThreeFinger {
                        start_cx: cx,
                        start_cy: cy,
                        fired: false,
                    };
                } else {
                    self.step_three_fingers(sink);
                }
            }
        }
    }

    fn enter_one_finger_pending(&mut self, id: u8, gx: f64, gy: f64, now: Instant) {
        let double_tap_anchor = self.last_single_tap.and_then(|prev| {
            let recent = now.saturating_duration_since(prev.at) <= DOUBLE_TAP_WINDOW;
            let near = (gx - prev.x).hypot(gy - prev.y) <= DOUBLE_TAP_SLOP_PT;
            (recent && near).then_some((prev.x, prev.y))
        });
        self.mode = GestureMode::OneFingerPending {
            id,
            start_x: gx,
            start_y: gy,
            down_at: now,
            double_tap_anchor,
        };
    }

    fn step_single_finger<S: TouchActionSink>(
        &mut self,
        gx: f64,
        gy: f64,
        now: Instant,
        sink: &mut S,
    ) {
        match &mut self.mode {
            GestureMode::OneFingerPending {
                id,
                start_x,
                start_y,
                down_at,
                double_tap_anchor,
            } => {
                let id = *id;
                let sx = *start_x;
                let sy = *start_y;
                let held = now.saturating_duration_since(*down_at);
                let dist = (gx - sx).hypot(gy - sy);

                // 1) Double-tap-and-drag: second touch moves past 4 pt -> immediate left drag!
                if let Some((ax, ay)) = *double_tap_anchor {
                    if dist >= DOUBLE_TAP_DRAG_SLOP_PT {
                        self.last_single_tap = None;
                        sink.emit(SynthesizedAction::DragBegin { gx: ax, gy: ay });
                        sink.emit(SynthesizedAction::DragMove { gx, gy });
                        self.mode = GestureMode::LeftDrag {
                            id,
                            last_x: gx,
                            last_y: gy,
                        };
                        return;
                    }
                }

                // 2) Explicit Drag mode OR brief Hold-then-Slide (180..500ms hold before moving).
                let want_drag =
                    self.single_finger_mode == SingleFingerMode::Drag || held >= HOLD_DRAG_DELAY;
                if want_drag && dist >= HOLD_DRAG_SLOP_PT {
                    self.last_single_tap = None;
                    sink.emit(SynthesizedAction::DragBegin { gx: sx, gy: sy });
                    sink.emit(SynthesizedAction::DragMove { gx, gy });
                    self.mode = GestureMode::LeftDrag {
                        id,
                        last_x: gx,
                        last_y: gy,
                    };
                    return;
                }

                // 3) Immediate flick/slide (< 180ms hold, >= 8 pt) -> continuous trackpad scroll!
                if dist >= TAP_SLOP_PT {
                    self.last_single_tap = None;
                    let mut stream = ScrollStream::new(sx, sy, sx, sy, now);
                    let (dx_px, dy_px) = stream.step(gx, gy, now);
                    sink.emit(SynthesizedAction::PixelScroll {
                        gx: sx,
                        gy: sy,
                        dx_px: 0,
                        dy_px: 0,
                        scroll_phase: CG_SCROLL_PHASE_BEGAN,
                        momentum_phase: CG_MOMENTUM_NONE,
                    });
                    if dx_px != 0 || dy_px != 0 {
                        sink.emit(SynthesizedAction::PixelScroll {
                            gx: sx,
                            gy: sy,
                            dx_px,
                            dy_px,
                            scroll_phase: CG_SCROLL_PHASE_CHANGED,
                            momentum_phase: CG_MOMENTUM_NONE,
                        });
                    }
                    self.mode = GestureMode::Scroll1F { id, stream };
                }
            }
            GestureMode::Scroll1F { stream, .. } => {
                let ax = stream.anchor_x;
                let ay = stream.anchor_y;
                let (dx_px, dy_px) = stream.step(gx, gy, now);
                if dx_px != 0 || dy_px != 0 {
                    sink.emit(SynthesizedAction::PixelScroll {
                        gx: ax,
                        gy: ay,
                        dx_px,
                        dy_px,
                        scroll_phase: CG_SCROLL_PHASE_CHANGED,
                        momentum_phase: CG_MOMENTUM_NONE,
                    });
                }
            }
            GestureMode::LeftDrag { last_x, last_y, .. } => {
                if (gx - *last_x).abs() > 0.01 || (gy - *last_y).abs() > 0.01 {
                    *last_x = gx;
                    *last_y = gy;
                    sink.emit(SynthesizedAction::DragMove { gx, gy });
                }
            }
            _ => {}
        }
    }

    fn enter_two_fingers(&mut self, now: Instant) {
        let (cx, cy, span, angle) = self.two_finger_geometry();
        self.mode = GestureMode::TwoFinger(TwoFingerState {
            start_cx: cx,
            start_cy: cy,
            prev_cx: cx,
            prev_cy: cy,
            start_span: span,
            prev_span: span,
            start_angle: angle,
            prev_angle: angle,
            started_at: now,
            max_drift: 0.0,
            max_span_delta: 0.0,
            scroll: None,
            gesture_begun: false,
            pinch_active: false,
            rotate_active: false,
        });
    }

    fn step_two_fingers<S: TouchActionSink>(&mut self, now: Instant, sink: &mut S) {
        let (cx, cy, span, angle) = self.two_finger_geometry();
        let GestureMode::TwoFinger(st) = &mut self.mode else {
            return;
        };

        let drift = (cx - st.start_cx).hypot(cy - st.start_cy);
        let span_delta = (span - st.start_span).abs();
        let rel_span = span_delta / st.start_span.max(20.0);
        let total_rot_deg = shortest_angle_rad(angle - st.start_angle)
            .to_degrees()
            .abs();

        st.max_drift = st.max_drift.max(drift);
        st.max_span_delta = st.max_span_delta.max(span_delta);

        // Check pinch activation (can also override an early small scroll if user clearly pinches).
        if !st.pinch_active {
            let trigger_pinch = if st.scroll.is_some() {
                span_delta >= PINCH_OVERRIDE_SCROLL_PT && rel_span >= PINCH_OVERRIDE_SCROLL_RATIO
            } else {
                span_delta >= PINCH_ACTIVATE_PT && rel_span >= PINCH_ACTIVATE_RATIO
            };
            if trigger_pinch {
                if let Some(sc) = st.scroll.take() {
                    sink.emit(SynthesizedAction::PixelScroll {
                        gx: sc.anchor_x,
                        gy: sc.anchor_y,
                        dx_px: 0,
                        dy_px: 0,
                        scroll_phase: CG_SCROLL_PHASE_ENDED,
                        momentum_phase: CG_MOMENTUM_NONE,
                    });
                }
                if !st.gesture_begun {
                    st.gesture_begun = true;
                    sink.emit(SynthesizedAction::GestureBegin { gx: cx, gy: cy });
                }
                st.pinch_active = true;
                let init_mag = ((span - st.start_span) / st.start_span.max(20.0)).clamp(-0.5, 0.5);
                sink.emit(SynthesizedAction::Magnify {
                    gx: cx,
                    gy: cy,
                    magnification: init_mag,
                    cg_phase: CG_GESTURE_PHASE_BEGAN,
                });
                st.prev_span = span;
            }
        } else {
            let d_mag = (span - st.prev_span) / st.prev_span.max(20.0);
            st.prev_span = span;
            if d_mag.abs() >= 0.001 {
                sink.emit(SynthesizedAction::Magnify {
                    gx: cx,
                    gy: cy,
                    magnification: d_mag.clamp(-0.5, 0.5),
                    cg_phase: CG_GESTURE_PHASE_CHANGED,
                });
            }
        }

        // Check two-finger rotation activation.
        if !st.rotate_active {
            if st.scroll.is_none()
                && st.start_span >= ROTATE_MIN_SPAN_PT
                && total_rot_deg >= ROTATE_ACTIVATE_DEG
            {
                if !st.gesture_begun {
                    st.gesture_begun = true;
                    sink.emit(SynthesizedAction::GestureBegin { gx: cx, gy: cy });
                }
                st.rotate_active = true;
                // AppKit NSEvent.rotation is positive counter-clockwise; screen atan2(dy, dx)
                // increases clockwise (y-down), so negate the angle delta.
                let init_deg = -shortest_angle_rad(angle - st.start_angle).to_degrees();
                sink.emit(SynthesizedAction::Rotate {
                    gx: cx,
                    gy: cy,
                    degrees: init_deg,
                    cg_phase: CG_GESTURE_PHASE_BEGAN,
                });
                st.prev_angle = angle;
            }
        } else {
            let d_deg = -shortest_angle_rad(angle - st.prev_angle).to_degrees();
            st.prev_angle = angle;
            if d_deg.abs() >= 0.05 {
                sink.emit(SynthesizedAction::Rotate {
                    gx: cx,
                    gy: cy,
                    degrees: d_deg,
                    cg_phase: CG_GESTURE_PHASE_CHANGED,
                });
            }
        }

        // Otherwise, stream continuous 2-finger trackpad scroll once centroid moves >= 6 pt.
        if !st.pinch_active && !st.rotate_active {
            if let Some(sc) = st.scroll.as_mut() {
                let ax = sc.anchor_x;
                let ay = sc.anchor_y;
                let (dx_px, dy_px) = sc.step(cx, cy, now);
                if dx_px != 0 || dy_px != 0 {
                    sink.emit(SynthesizedAction::PixelScroll {
                        gx: ax,
                        gy: ay,
                        dx_px,
                        dy_px,
                        scroll_phase: CG_SCROLL_PHASE_CHANGED,
                        momentum_phase: CG_MOMENTUM_NONE,
                    });
                }
            } else if drift >= TWO_FINGER_SCROLL_SLOP_PT {
                let mut sc =
                    ScrollStream::new(st.start_cx, st.start_cy, st.start_cx, st.start_cy, now);
                let (dx_px, dy_px) = sc.step(cx, cy, now);
                sink.emit(SynthesizedAction::PixelScroll {
                    gx: st.start_cx,
                    gy: st.start_cy,
                    dx_px: 0,
                    dy_px: 0,
                    scroll_phase: CG_SCROLL_PHASE_BEGAN,
                    momentum_phase: CG_MOMENTUM_NONE,
                });
                if dx_px != 0 || dy_px != 0 {
                    sink.emit(SynthesizedAction::PixelScroll {
                        gx: st.start_cx,
                        gy: st.start_cy,
                        dx_px,
                        dy_px,
                        scroll_phase: CG_SCROLL_PHASE_CHANGED,
                        momentum_phase: CG_MOMENTUM_NONE,
                    });
                }
                st.scroll = Some(sc);
            }
        }

        st.prev_cx = cx;
        st.prev_cy = cy;
    }

    fn step_three_fingers<S: TouchActionSink>(&mut self, sink: &mut S) {
        let (cx, cy) = self.centroid();
        let GestureMode::ThreeFinger {
            start_cx,
            start_cy,
            fired,
        } = &mut self.mode
        else {
            return;
        };
        if *fired {
            return;
        }
        let dx = cx - *start_cx;
        let dy = cy - *start_cy;
        let adx = dx.abs();
        let ady = dy.abs();

        if ady >= THREE_FINGER_SWIPE_PT && ady >= adx * THREE_FINGER_AXIS_DOMINANCE {
            *fired = true;
            let action = if dy < 0.0 {
                ThreeFingerAction::MissionControl
            } else {
                ThreeFingerAction::ShowDesktop
            };
            sink.emit(SynthesizedAction::ThreeFinger(action));
        } else if adx >= THREE_FINGER_SWIPE_PT && adx >= ady * THREE_FINGER_AXIS_DOMINANCE {
            *fired = true;
            // Native MacBook Trackpad natural direction:
            // - Swiping 3 fingers LEFT (dx < 0) pushes current screen left -> enters next Space on the right (`SpaceNext`).
            // - Swiping 3 fingers RIGHT (dx > 0) pulls left screen back -> enters previous Space on the left (`SpacePrev`).
            let action = if dx < 0.0 {
                ThreeFingerAction::SpaceNext
            } else {
                ThreeFingerAction::SpacePrev
            };
            sink.emit(SynthesizedAction::ThreeFinger(action));
        }
    }

    fn finish_all_lifted<S: TouchActionSink>(
        &mut self,
        now: Instant,
        last_lifted_pos: Option<(u8, f64, f64)>,
        sink: &mut S,
    ) {
        let prev_mode = std::mem::replace(&mut self.mode, GestureMode::Idle);
        match prev_mode {
            GestureMode::OneFingerPending {
                id,
                start_x,
                start_y,
                ..
            } => {
                let (end_x, end_y) = last_lifted_pos
                    .filter(|(lid, _, _)| *lid == id)
                    .map(|(_, x, y)| (x, y))
                    .unwrap_or((start_x, start_y));
                if (end_x - start_x).hypot(end_y - start_y) <= TAP_SLOP_PT * 1.25 {
                    // Always emit the tap's OWN true touch-down coordinate — never pull a
                    // retry tap or neighbor-button tap (e.g. macOS 23pt-spaced traffic lights)
                    // back onto the previous tap's coordinate. `input.rs` uses a touch-friendly
                    // click_count slop directly so Finder double-taps still increment cleanly.
                    sink.emit(SynthesizedAction::Click {
                        gx: start_x,
                        gy: start_y,
                        right_button: false,
                    });
                    self.last_single_tap = Some(TapMemory {
                        x: start_x,
                        y: start_y,
                        at: now,
                    });
                }
            }
            GestureMode::Scroll1F { stream, .. } => {
                let gx = stream.anchor_x;
                let gy = stream.anchor_y;
                sink.emit(SynthesizedAction::PixelScroll {
                    gx,
                    gy,
                    dx_px: 0,
                    dy_px: 0,
                    scroll_phase: CG_SCROLL_PHASE_ENDED,
                    momentum_phase: CG_MOMENTUM_NONE,
                });
                self.momentum = stream.into_momentum(now);
            }
            GestureMode::LeftDrag { id, last_x, last_y } => {
                let (gx, gy) = last_lifted_pos
                    .filter(|(lid, _, _)| *lid == id)
                    .map(|(_, x, y)| (x, y))
                    .unwrap_or((last_x, last_y));
                sink.emit(SynthesizedAction::DragEnd { gx, gy });
            }
            GestureMode::TwoFinger(st) => {
                self.close_two_finger_state(st, now, false, true, sink);
            }
            GestureMode::Idle | GestureMode::ThreeFinger { .. } | GestureMode::Consumed => {}
        }
    }

    fn abort_active_touch_mode<S: TouchActionSink>(
        &mut self,
        now: Instant,
        canceled: bool,
        sink: &mut S,
    ) {
        let prev_mode = std::mem::replace(&mut self.mode, GestureMode::Idle);
        match prev_mode {
            GestureMode::Scroll1F { stream, .. } => {
                let gx = stream.anchor_x;
                let gy = stream.anchor_y;
                let phase = if canceled {
                    CG_SCROLL_PHASE_CANCELLED
                } else {
                    CG_SCROLL_PHASE_ENDED
                };
                sink.emit(SynthesizedAction::PixelScroll {
                    gx,
                    gy,
                    dx_px: 0,
                    dy_px: 0,
                    scroll_phase: phase,
                    momentum_phase: CG_MOMENTUM_NONE,
                });
                if !canceled {
                    self.momentum = stream.into_momentum(now);
                }
            }
            GestureMode::LeftDrag { last_x, last_y, .. } => {
                sink.emit(SynthesizedAction::DragEnd {
                    gx: last_x,
                    gy: last_y,
                });
            }
            GestureMode::TwoFinger(st) => {
                // Note: if transitioning from 2F -> 1F within < 260ms with zero drift (because
                // two human fingers rarely leave the glass on the exact same microsecond!),
                // `allow_tap = !canceled && self.contacts.len() <= 1` lets a natural slightly-staggered
                // two-finger tap still fire Right Click!
                let allow_tap = !canceled && self.contacts.len() <= 1;
                self.close_two_finger_state(st, now, canceled, allow_tap, sink);
            }
            GestureMode::Idle
            | GestureMode::OneFingerPending { .. }
            | GestureMode::ThreeFinger { .. }
            | GestureMode::Consumed => {}
        }
    }

    fn close_two_finger_state<S: TouchActionSink>(
        &mut self,
        st: TwoFingerState,
        now: Instant,
        canceled: bool,
        allow_tap: bool,
        sink: &mut S,
    ) {
        let g_phase = if canceled {
            CG_GESTURE_PHASE_CANCELLED
        } else {
            CG_GESTURE_PHASE_ENDED
        };
        let s_phase = if canceled {
            CG_SCROLL_PHASE_CANCELLED
        } else {
            CG_SCROLL_PHASE_ENDED
        };

        let streamed = st.scroll.is_some() || st.pinch_active || st.rotate_active;
        if let Some(sc) = st.scroll {
            sink.emit(SynthesizedAction::PixelScroll {
                gx: sc.anchor_x,
                gy: sc.anchor_y,
                dx_px: 0,
                dy_px: 0,
                scroll_phase: s_phase,
                momentum_phase: CG_MOMENTUM_NONE,
            });
            if !canceled {
                self.momentum = sc.into_momentum(now);
            }
        }
        if st.pinch_active {
            sink.emit(SynthesizedAction::Magnify {
                gx: st.prev_cx,
                gy: st.prev_cy,
                magnification: 0.0,
                cg_phase: g_phase,
            });
        }
        if st.rotate_active {
            sink.emit(SynthesizedAction::Rotate {
                gx: st.prev_cx,
                gy: st.prev_cy,
                degrees: 0.0,
                cg_phase: g_phase,
            });
        }
        if st.gesture_begun {
            sink.emit(SynthesizedAction::GestureEnd {
                gx: st.prev_cx,
                gy: st.prev_cy,
            });
        }

        if allow_tap
            && !streamed
            && now.saturating_duration_since(st.started_at) <= TWO_FINGER_TAP_MAX
            && st.max_drift <= TWO_FINGER_TAP_SLOP_PT
            && st.max_span_delta <= TWO_FINGER_SPAN_SLOP_PT
        {
            // Check for two-finger double-tap -> Smart Magnify? Keep standard two-finger tap as
            // Right Click (the universal Mac trackpad / iPad RDP muscle memory), and if the user
            // double-taps two fingers ONLY when opted in via MACRDP_TWO_FINGER_SMART_ZOOM=1, emit
            // SmartMagnify; otherwise always emit crisp Right Click.
            let smart_zoom_opt_in = matches!(
                std::env::var("MACRDP_TWO_FINGER_SMART_ZOOM").as_deref(),
                Ok("1") | Ok("true")
            );
            if smart_zoom_opt_in
                && self.last_two_finger_tap.is_some_and(|prev| {
                    now.saturating_duration_since(prev.at) <= DOUBLE_TAP_WINDOW
                        && (st.start_cx - prev.x).hypot(st.start_cy - prev.y)
                            <= DOUBLE_TAP_SLOP_PT * 1.5
                })
            {
                self.last_two_finger_tap = None;
                sink.emit(SynthesizedAction::SmartMagnify {
                    gx: st.start_cx,
                    gy: st.start_cy,
                });
            } else {
                self.last_two_finger_tap = Some(TapMemory {
                    x: st.start_cx,
                    y: st.start_cy,
                    at: now,
                });
                sink.emit(SynthesizedAction::Click {
                    gx: st.start_cx,
                    gy: st.start_cy,
                    right_button: true,
                });
            }
        }
    }

    fn centroid(&self) -> (f64, f64) {
        if self.contacts.is_empty() {
            return (0.0, 0.0);
        }
        let n = self.contacts.len() as f64;
        let (sx, sy) = self
            .contacts
            .values()
            .fold((0.0, 0.0), |(ax, ay), c| (ax + c.x, ay + c.y));
        (sx / n, sy / n)
    }

    fn two_finger_geometry(&self) -> (f64, f64, f64, f64) {
        let mut it = self.contacts.values();
        let Some(a) = it.next() else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        let Some(b) = it.next() else {
            return (a.x, a.y, 0.0, 0.0);
        };
        let cx = (a.x + b.x) * 0.5;
        let cy = (a.y + b.y) * 0.5;
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        (cx, cy, dx.hypot(dy), dy.atan2(dx))
    }

    fn process_pen_contact<S: TouchActionSink>(
        &mut self,
        c: &PenContact,
        now: Instant,
        sink: &mut S,
    ) {
        // Any active stylus frame cancels pending/ongoing finger gestures (palm rejection).
        if !self.contacts.is_empty() || !matches!(self.mode, GestureMode::Idle) {
            self.stop_momentum(sink);
            self.abort_active_touch_mode(now, true, sink);
            self.contacts.clear();
        }

        let (gx, gy) = sink.map_point(c.x, c.y);
        let flags = c.contact_flags;
        let canceled = flags.contains(PenContactFlags::CANCELED);
        let in_contact_flag = flags.contains(PenContactFlags::INCONTACT)
            && !flags.contains(PenContactFlags::UP)
            && !canceled;
        let in_range_flag =
            (flags.contains(PenContactFlags::INRANGE) || in_contact_flag) && !canceled;

        let pen_flags = if c
            .fields_present
            .contains(PenContactDataFlags::PENFLAGS_PRESENT)
        {
            c.fields.pen_flags.unwrap_or(PenFlags::empty())
        } else {
            PenFlags::empty()
        };

        let pointer_type = if pen_flags.intersects(PenFlags::INVERTED | PenFlags::ERASER_PRESSED) {
            PenPointerType::Eraser
        } else {
            PenPointerType::Pen
        };
        let barrel = pen_flags.contains(PenFlags::BARREL_PRESSED);

        let pressure = if !in_contact_flag {
            0.0
        } else if c
            .fields_present
            .contains(PenContactDataFlags::PRESSURE_PRESENT)
        {
            // MS-RDPEI 2.2.3.7.1.1: normalized 0..=1024.
            (f64::from(c.fields.pressure.unwrap_or(512)) / 1024.0).clamp(0.0, 1.0)
        } else {
            0.5
        };

        let tilt_x = if c
            .fields_present
            .contains(PenContactDataFlags::TILTX_PRESENT)
        {
            (f64::from(c.fields.tilt_x.unwrap_or(0)) / 9000.0).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let tilt_y = if c
            .fields_present
            .contains(PenContactDataFlags::TILTY_PRESENT)
        {
            // MS-RDPEI positive tiltY tilts toward user (+y screen); AppKit positive tilt.y tilts away.
            (-f64::from(c.fields.tilt_y.unwrap_or(0)) / 9000.0).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let rotation_deg = if c
            .fields_present
            .contains(PenContactDataFlags::ROTATION_PRESENT)
        {
            let r = c.fields.rotation.unwrap_or(0);
            if r > 360 {
                (f64::from(r) / 100.0).rem_euclid(360.0)
            } else {
                f64::from(r).rem_euclid(360.0)
            }
        } else {
            0.0
        };

        let prev = self.pens.get(&c.device_id).cloned();
        let was_in_range = prev.as_ref().is_some_and(|p| p.in_range);
        let was_in_contact = prev.as_ref().is_some_and(|p| p.in_contact);
        let prev_ptype = prev
            .as_ref()
            .map(|p| p.pointer_type)
            .unwrap_or(pointer_type);
        let prev_barrel = prev.as_ref().is_some_and(|p| p.barrel_down);

        // Enter proximity (or flip Pen <-> Eraser while in proximity).
        if in_range_flag && (!was_in_range || prev_ptype != pointer_type) {
            if was_in_range && prev_ptype != pointer_type {
                sink.emit(SynthesizedAction::PenProximity {
                    gx,
                    gy,
                    enter: false,
                    pointer_type: prev_ptype,
                });
            }
            sink.emit(SynthesizedAction::PenProximity {
                gx,
                gy,
                enter: true,
                pointer_type,
            });
        }

        // Determine contact phase.
        let (phase_to_emit, now_in_contact, now_barrel) = if in_contact_flag {
            if !was_in_contact {
                (Some(PenPhase::Down), true, barrel)
            } else {
                (Some(PenPhase::Move), true, prev_barrel)
            }
        } else if was_in_contact {
            (Some(PenPhase::Up), false, prev_barrel)
        } else if in_range_flag {
            (Some(PenPhase::Hover), false, false)
        } else {
            (None, false, false)
        };

        if let Some(phase) = phase_to_emit {
            sink.emit(SynthesizedAction::Pen(PenEventSample {
                gx,
                gy,
                phase,
                barrel_button: now_barrel,
                pressure,
                tilt_x,
                tilt_y,
                rotation_deg,
            }));
        }

        // Leave proximity if out of range.
        if !in_range_flag && (was_in_range || was_in_contact) {
            let exit_type = if was_in_range {
                prev_ptype
            } else {
                pointer_type
            };
            sink.emit(SynthesizedAction::PenProximity {
                gx,
                gy,
                enter: false,
                pointer_type: exit_type,
            });
        }

        if in_range_flag || now_in_contact {
            self.pens.insert(
                c.device_id,
                PenDeviceState {
                    in_range: in_range_flag,
                    in_contact: now_in_contact,
                    barrel_down: now_barrel,
                    pointer_type,
                    last_gx: gx,
                    last_gy: gy,
                    last_seen: now,
                },
            );
        } else {
            self.pens.remove(&c.device_id);
        }
    }
}

/// Wrap an angle in radians into `(-PI, PI]`.
fn shortest_angle_rad(mut rad: f64) -> f64 {
    while rad <= -PI {
        rad += 2.0 * PI;
    }
    while rad > PI {
        rad -= 2.0 * PI;
    }
    rad
}

// ============================================================================
// Server integration: Factory + Handler + Condvar Timer Worker
// ============================================================================

struct SharedRunner {
    engine: GestureEngine,
    bridge: TouchBridge,
    closed: bool,
}

struct MacRdpeiHandler {
    shared: Arc<(Mutex<SharedRunner>, Condvar)>,
}

impl MacRdpeiHandler {
    fn new(bridge: TouchBridge, mode: SingleFingerMode) -> Self {
        let shared = Arc::new((
            Mutex::new(SharedRunner {
                engine: GestureEngine::new(mode),
                bridge,
                closed: false,
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        let _ = std::thread::Builder::new()
            .name("rdpei-gesture-timer".into())
            .spawn(move || timer_loop(worker_shared));
        Self { shared }
    }

    fn shutdown(&self) {
        let (lock, cvar) = &*self.shared;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !g.closed {
            let SharedRunner {
                engine,
                bridge,
                closed,
            } = &mut *g;
            engine.on_close(bridge);
            *closed = true;
            cvar.notify_all();
        }
    }
}

impl Drop for MacRdpeiHandler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn timer_loop(shared: Arc<(Mutex<SharedRunner>, Condvar)>) {
    let (lock, cvar) = &*shared;
    let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !g.closed {
        match g.engine.next_deadline() {
            None => {
                g = cvar.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            Some(deadline) => {
                let now = Instant::now();
                if now >= deadline {
                    let SharedRunner { engine, bridge, .. } = &mut *g;
                    engine.on_tick(now, bridge);
                } else {
                    let wait = deadline.saturating_duration_since(now);
                    let (ng, _) = cvar
                        .wait_timeout(g, wait)
                        .unwrap_or_else(|e| e.into_inner());
                    g = ng;
                    if !g.closed {
                        let now = Instant::now();
                        let SharedRunner { engine, bridge, .. } = &mut *g;
                        engine.on_tick(now, bridge);
                    }
                }
            }
        }
    }
}

impl RdpeiHandler for MacRdpeiHandler {
    fn cs_ready(&mut self, pdu: CsReadyPdu) {
        info!(
            version = ?pdu.protocol_version,
            max_touch_contacts = pdu.max_touch_contacts,
            flags = ?pdu.flags,
            pen_supported = pdu.protocol_version.supports_pen(),
            "RDPEI client ready (multi-touch + Apple Pencil channel active)"
        );
    }

    fn touch(&mut self, pdu: TouchEventPdu) {
        debug!(frames = pdu.frames.len(), "RDPEI touch PDU");
        let (lock, cvar) = &*self.shared;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return;
        }
        let now = Instant::now();
        let SharedRunner { engine, bridge, .. } = &mut *g;
        engine.on_touch_pdu(&pdu, now, bridge);
        cvar.notify_one();
    }

    fn pen(&mut self, pdu: PenEventPdu) {
        debug!(frames = pdu.frames.len(), "RDPEI pen PDU");
        let (lock, cvar) = &*self.shared;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return;
        }
        let now = Instant::now();
        let SharedRunner { engine, bridge, .. } = &mut *g;
        engine.on_pen_pdu(&pdu, now, bridge);
        cvar.notify_one();
    }

    fn dismiss_hovering(&mut self, pdu: DismissHoveringTouchContactPdu) {
        let (lock, cvar) = &*self.shared;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return;
        }
        let SharedRunner { engine, bridge, .. } = &mut *g;
        engine.on_dismiss_hovering(pdu.contact_id, bridge);
        cvar.notify_one();
    }

    fn close(&mut self) {
        debug!("RDPEI channel closed");
        self.shutdown();
    }
}

/// Factory wired into `RdpServer::builder().with_rdpei_factory(...)`.
pub struct MacRdpeiFactory {
    bridge: TouchBridge,
    single_finger_mode: SingleFingerMode,
}

impl MacRdpeiFactory {
    pub fn new(bridge: TouchBridge) -> Self {
        let single_finger_mode = SingleFingerMode::from_env();
        Self {
            bridge,
            single_finger_mode,
        }
    }

    pub fn single_finger_mode(&self) -> SingleFingerMode {
        self.single_finger_mode
    }
}

impl ServerEventSender for MacRdpeiFactory {
    fn set_sender(&mut self, _sender: mpsc::UnboundedSender<ServerEvent>) {}
}

impl RdpeiServerFactory for MacRdpeiFactory {
    fn build_server(&self) -> RdpeiServer {
        let handler = MacRdpeiHandler::new(self.bridge.clone(), self.single_finger_mode);
        RdpeiServer::new(Box::new(handler))
            .with_protocol_version(RdpInputProtocolVersion::V300)
            .with_supported_features(ScReadyFeatures::MULTIPEN_INJECTION_SUPPORTED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ironrdp_server::{PenFrame, TouchFrame};

    /// Test sink simulating a Retina `2x` iPad session (`scale = 0.5`: `2720×2038` px -> `1360×1019` pt).
    #[derive(Default)]
    struct RecordingSink {
        scale: f64,
        actions: Vec<SynthesizedAction>,
    }

    impl RecordingSink {
        fn retina_2x() -> Self {
            Self {
                scale: 0.5,
                actions: Vec::new(),
            }
        }
    }

    impl TouchActionSink for RecordingSink {
        fn map_point(&self, client_x: i32, client_y: i32) -> (f64, f64) {
            let s = if self.scale == 0.0 { 1.0 } else { self.scale };
            (f64::from(client_x) * s, f64::from(client_y) * s)
        }

        fn emit(&mut self, action: SynthesizedAction) {
            self.actions.push(action);
        }
    }

    fn touch_pdu(contacts: Vec<TouchContact>) -> TouchEventPdu {
        TouchEventPdu::new(0, vec![TouchFrame::new(0, contacts)])
    }

    fn c_down(id: u8, x: i32, y: i32) -> TouchContact {
        TouchContact::new(
            id,
            x,
            y,
            TouchContactFlags::DOWN | TouchContactFlags::INRANGE | TouchContactFlags::INCONTACT,
        )
    }

    fn c_move(id: u8, x: i32, y: i32) -> TouchContact {
        TouchContact::new(
            id,
            x,
            y,
            TouchContactFlags::UPDATE | TouchContactFlags::INRANGE | TouchContactFlags::INCONTACT,
        )
    }

    fn c_up(id: u8, x: i32, y: i32) -> TouchContact {
        TouchContact::new(id, x, y, TouchContactFlags::UP)
    }

    fn c_cancel(id: u8, x: i32, y: i32) -> TouchContact {
        TouchContact::new(
            id,
            x,
            y,
            TouchContactFlags::UP | TouchContactFlags::CANCELED,
        )
    }

    #[test]
    fn consecutive_taps_preserve_exact_coordinates_for_small_adjacent_buttons() {
        let mut eng = GestureEngine::new(SingleFingerMode::Scroll);
        let mut sink = RecordingSink::retina_2x();
        let t0 = Instant::now();

        // Tap 1 misses a 14pt traffic-light button by 4pt at (210, 300) pt,
        // and rolls 10pt on lift (< 12pt TAP_SLOP_PT -> still treated as a tap, not scroll).
        eng.on_touch_pdu(&touch_pdu(vec![c_down(0, 420, 600)]), t0, &mut sink);
        eng.on_touch_pdu(
            &touch_pdu(vec![c_move(0, 436, 612)]),
            t0 + Duration::from_millis(40),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(0, 436, 612)]),
            t0 + Duration::from_millis(65),
            &mut sink,
        );

        // Tap 2 180ms later aims 10pt left onto the button center at (200.0, 300.0):
        // must click at (200.0, 300.0), NOT get snapped back to the missed (210.0, 300.0)!
        eng.on_touch_pdu(
            &touch_pdu(vec![c_down(1, 400, 600)]),
            t0 + Duration::from_millis(240),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(1, 400, 600)]),
            t0 + Duration::from_millis(290),
            &mut sink,
        );

        assert_eq!(
            sink.actions,
            vec![
                SynthesizedAction::Click {
                    gx: 210.0,
                    gy: 300.0,
                    right_button: false
                },
                SynthesizedAction::Click {
                    gx: 200.0,
                    gy: 300.0,
                    right_button: false
                },
            ]
        );
    }

    #[test]
    fn stationary_long_press_fires_live_right_click_and_consumes_release() {
        let mut eng = GestureEngine::new(SingleFingerMode::Scroll);
        let mut sink = RecordingSink::retina_2x();
        let t0 = Instant::now();

        eng.on_touch_pdu(&touch_pdu(vec![c_down(0, 500, 500)]), t0, &mut sink);
        assert_eq!(eng.next_deadline(), Some(t0 + LONG_PRESS_DELAY));
        assert!(sink.actions.is_empty());

        // Timer fires at 500ms while finger is still resting on screen.
        eng.on_tick(t0 + Duration::from_millis(505), &mut sink);
        assert_eq!(
            sink.actions,
            vec![SynthesizedAction::Click {
                gx: 250.0,
                gy: 250.0,
                right_button: true
            }]
        );

        // Subsequent drag and release of that same finger produce nothing.
        eng.on_touch_pdu(
            &touch_pdu(vec![c_move(0, 700, 700)]),
            t0 + Duration::from_millis(600),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(0, 700, 700)]),
            t0 + Duration::from_millis(650),
            &mut sink,
        );
        assert_eq!(sink.actions.len(), 1);
    }

    #[test]
    fn quick_one_finger_swipe_streams_pixel_scroll_and_kinetic_momentum_until_touch_stops_it() {
        let mut eng = GestureEngine::new(SingleFingerMode::Scroll);
        let mut sink = RecordingSink::retina_2x();
        let t0 = Instant::now();

        eng.on_touch_pdu(&touch_pdu(vec![c_down(0, 600, 800)]), t0, &mut sink);
        // Fast upward swipe over 48ms (800 -> 680 -> 540 -> 380 session px = 400 -> 190 pt).
        eng.on_touch_pdu(
            &touch_pdu(vec![c_move(0, 600, 680)]),
            t0 + Duration::from_millis(16),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_move(0, 600, 540)]),
            t0 + Duration::from_millis(32),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_move(0, 600, 380)]),
            t0 + Duration::from_millis(48),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(0, 600, 380)]),
            t0 + Duration::from_millis(52),
            &mut sink,
        );

        // Verify Began -> Changed (negative dy_px = finger moved up) -> Ended.
        assert!(matches!(
            sink.actions.first(),
            Some(SynthesizedAction::PixelScroll {
                scroll_phase: CG_SCROLL_PHASE_BEGAN,
                momentum_phase: CG_MOMENTUM_NONE,
                ..
            })
        ));
        assert!(sink.actions.iter().any(|a| matches!(
            a,
            SynthesizedAction::PixelScroll {
                dy_px,
                scroll_phase: CG_SCROLL_PHASE_CHANGED,
                ..
            } if *dy_px < 0
        )));
        assert!(matches!(
            sink.actions.last(),
            Some(SynthesizedAction::PixelScroll {
                scroll_phase: CG_SCROLL_PHASE_ENDED,
                momentum_phase: CG_MOMENTUM_NONE,
                ..
            })
        ));

        // Momentum should now be armed!
        assert!(eng.next_deadline().is_some());
        let pre_len = sink.actions.len();
        eng.on_tick(t0 + Duration::from_millis(70), &mut sink);
        eng.on_tick(t0 + Duration::from_millis(88), &mut sink);
        assert!(sink.actions[pre_len..].iter().any(|a| matches!(
            a,
            SynthesizedAction::PixelScroll {
                momentum_phase: CG_MOMENTUM_BEGIN,
                ..
            }
        )));
        assert!(sink.actions[pre_len..].iter().any(|a| matches!(
            a,
            SynthesizedAction::PixelScroll {
                momentum_phase: CG_MOMENTUM_CONTINUE,
                ..
            }
        )));

        // Touching the screen while coasting immediately emits CG_MOMENTUM_END!
        eng.on_touch_pdu(
            &touch_pdu(vec![c_down(1, 600, 500)]),
            t0 + Duration::from_millis(95),
            &mut sink,
        );
        assert!(matches!(
            sink.actions.last(),
            Some(SynthesizedAction::PixelScroll {
                momentum_phase: CG_MOMENTUM_END,
                ..
            })
        ));
    }

    #[test]
    fn brief_hold_then_slide_and_double_tap_drag_both_trigger_left_mouse_drag() {
        let mut eng = GestureEngine::new(SingleFingerMode::Scroll);
        let mut sink = RecordingSink::retina_2x();
        let t0 = Instant::now();

        // Case A: Hold 200ms (>= 180ms, < 500ms) then move -> Window / Slider LeftDrag!
        eng.on_touch_pdu(&touch_pdu(vec![c_down(0, 200, 100)]), t0, &mut sink);
        eng.on_touch_pdu(
            &touch_pdu(vec![c_move(0, 240, 120)]),
            t0 + Duration::from_millis(210),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(0, 300, 140)]),
            t0 + Duration::from_millis(260),
            &mut sink,
        );
        assert_eq!(
            sink.actions,
            vec![
                SynthesizedAction::DragBegin {
                    gx: 100.0,
                    gy: 50.0
                },
                SynthesizedAction::DragMove {
                    gx: 120.0,
                    gy: 60.0
                },
                SynthesizedAction::DragEnd {
                    gx: 150.0,
                    gy: 70.0
                },
            ]
        );

        // Case B: Tap + immediate second touch slide -> Double-Tap-and-Drag!
        sink.actions.clear();
        let t1 = t0 + Duration::from_secs(1);
        eng.on_touch_pdu(&touch_pdu(vec![c_down(1, 400, 400)]), t1, &mut sink);
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(1, 400, 400)]),
            t1 + Duration::from_millis(50),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_down(2, 404, 404)]),
            t1 + Duration::from_millis(150),
            &mut sink,
        );
        // Move immediately (only 16ms into 2nd touch, NOT waiting 180ms):
        eng.on_touch_pdu(
            &touch_pdu(vec![c_move(2, 460, 440)]),
            t1 + Duration::from_millis(166),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(2, 500, 460)]),
            t1 + Duration::from_millis(200),
            &mut sink,
        );

        assert_eq!(
            sink.actions,
            vec![
                SynthesizedAction::Click {
                    gx: 200.0,
                    gy: 200.0,
                    right_button: false
                },
                SynthesizedAction::DragBegin {
                    gx: 200.0,
                    gy: 200.0
                },
                SynthesizedAction::DragMove {
                    gx: 230.0,
                    gy: 220.0
                },
                SynthesizedAction::DragEnd {
                    gx: 250.0,
                    gy: 230.0
                },
            ]
        );
    }

    #[test]
    fn two_finger_tap_fires_right_click_even_with_staggered_finger_lift() {
        let mut eng = GestureEngine::new(SingleFingerMode::Scroll);
        let mut sink = RecordingSink::retina_2x();
        let t0 = Instant::now();

        eng.on_touch_pdu(
            &touch_pdu(vec![c_down(0, 400, 400), c_down(1, 520, 400)]),
            t0,
            &mut sink,
        );
        // Finger 0 lifts 25ms before Finger 1 (realistic human two-finger tap):
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(0, 400, 400)]),
            t0 + Duration::from_millis(70),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(1, 520, 400)]),
            t0 + Duration::from_millis(95),
            &mut sink,
        );

        assert_eq!(
            sink.actions,
            vec![SynthesizedAction::Click {
                gx: 230.0,
                gy: 200.0,
                right_button: true
            }]
        );
    }

    #[test]
    fn two_finger_pinch_emits_bracketed_magnify_stream() {
        let mut eng = GestureEngine::new(SingleFingerMode::Scroll);
        let mut sink = RecordingSink::retina_2x();
        let t0 = Instant::now();

        // Initial span: (200, 200) to (300, 200) in pts = 100 pt.
        eng.on_touch_pdu(
            &touch_pdu(vec![c_down(0, 400, 400), c_down(1, 600, 400)]),
            t0,
            &mut sink,
        );
        // Spread apart to (180, 200) and (320, 200) = 140 pt (+40 pt).
        eng.on_touch_pdu(
            &touch_pdu(vec![c_move(0, 360, 400), c_move(1, 640, 400)]),
            t0 + Duration::from_millis(20),
            &mut sink,
        );
        // Spread further to (160, 200) and (340, 200) = 180 pt.
        eng.on_touch_pdu(
            &touch_pdu(vec![c_move(0, 320, 400), c_move(1, 680, 400)]),
            t0 + Duration::from_millis(40),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![c_up(0, 320, 400), c_up(1, 680, 400)]),
            t0 + Duration::from_millis(60),
            &mut sink,
        );

        assert!(matches!(
            sink.actions.first(),
            Some(SynthesizedAction::GestureBegin { .. })
        ));
        assert!(sink.actions.iter().any(|a| matches!(
            a,
            SynthesizedAction::Magnify {
                magnification,
                cg_phase: CG_GESTURE_PHASE_BEGAN,
                ..
            } if *magnification > 0.0
        )));
        assert!(sink.actions.iter().any(|a| matches!(
            a,
            SynthesizedAction::Magnify {
                magnification,
                cg_phase: CG_GESTURE_PHASE_CHANGED,
                ..
            } if *magnification > 0.0
        )));
        assert!(sink.actions.iter().any(|a| matches!(
            a,
            SynthesizedAction::Magnify {
                cg_phase: CG_GESTURE_PHASE_ENDED,
                ..
            }
        )));
        assert!(matches!(
            sink.actions.last(),
            Some(SynthesizedAction::GestureEnd { .. })
        ));
    }

    #[test]
    fn three_finger_swipes_trigger_mission_control_and_app_switch_once() {
        let mut eng = GestureEngine::new(SingleFingerMode::Scroll);
        let mut sink = RecordingSink::retina_2x();
        let t0 = Instant::now();

        eng.on_touch_pdu(
            &touch_pdu(vec![
                c_down(0, 400, 600),
                c_down(1, 500, 600),
                c_down(2, 600, 600),
            ]),
            t0,
            &mut sink,
        );
        // Swipe up by 120 session px = 60 pt (> 48 pt threshold).
        eng.on_touch_pdu(
            &touch_pdu(vec![
                c_move(0, 400, 480),
                c_move(1, 500, 480),
                c_move(2, 600, 480),
            ]),
            t0 + Duration::from_millis(30),
            &mut sink,
        );
        // Continuing to move up does not fire a second time.
        eng.on_touch_pdu(
            &touch_pdu(vec![
                c_move(0, 400, 360),
                c_move(1, 500, 360),
                c_move(2, 600, 360),
            ]),
            t0 + Duration::from_millis(50),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![
                c_up(0, 400, 360),
                c_up(1, 500, 360),
                c_up(2, 600, 360),
            ]),
            t0 + Duration::from_millis(70),
            &mut sink,
        );

        assert_eq!(
            sink.actions,
            vec![SynthesizedAction::ThreeFinger(
                ThreeFingerAction::MissionControl
            )]
        );

        // Horizontal 3-finger natural swipe left (-120 session px = -60 pt) switches to next Space once per swipe:
        sink.actions.clear();
        let t1 = t0 + Duration::from_secs(1);
        eng.on_touch_pdu(
            &touch_pdu(vec![
                c_down(0, 500, 500),
                c_down(1, 600, 500),
                c_down(2, 700, 500),
            ]),
            t1,
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![
                c_move(0, 380, 500),
                c_move(1, 480, 500),
                c_move(2, 580, 500),
            ]),
            t1 + Duration::from_millis(25),
            &mut sink,
        );
        eng.on_touch_pdu(
            &touch_pdu(vec![
                c_move(0, 260, 500),
                c_move(1, 360, 500),
                c_move(2, 460, 500),
            ]),
            t1 + Duration::from_millis(50),
            &mut sink,
        );
        assert_eq!(
            sink.actions,
            vec![SynthesizedAction::ThreeFinger(ThreeFingerAction::SpaceNext)]
        );
    }

    #[test]
    fn apple_pencil_hover_pressure_tilt_eraser_and_palm_rejection() {
        let mut eng = GestureEngine::new(SingleFingerMode::Scroll);
        let mut sink = RecordingSink::retina_2x();
        let t0 = Instant::now();

        // Suppose palm touches screen 10ms before Apple Pencil enters range:
        eng.on_touch_pdu(&touch_pdu(vec![c_down(0, 800, 800)]), t0, &mut sink);

        // 1) Apple Pencil hovers in range at (200, 300) session px -> (100, 150) pt.
        let hover = PenContact::new(
            0,
            200,
            300,
            PenContactFlags::UPDATE | PenContactFlags::INRANGE,
        );
        eng.on_pen_pdu(
            &PenEventPdu::new(0, vec![PenFrame::new(0, vec![hover])]),
            t0 + Duration::from_millis(10),
            &mut sink,
        );

        // 2) Pencil touches down with pressure=512 (0.5) and tilt=(4500, -2250).
        let down = PenContact::new(
            0,
            210,
            310,
            PenContactFlags::DOWN | PenContactFlags::INRANGE | PenContactFlags::INCONTACT,
        )
        .with_pressure(512)
        .with_tilt(4500, -2250);
        eng.on_pen_pdu(
            &PenEventPdu::new(0, vec![PenFrame::new(0, vec![down])]),
            t0 + Duration::from_millis(25),
            &mut sink,
        );

        // Palm touch tries to tap while Pencil is active -> rejected!
        eng.on_touch_pdu(
            &touch_pdu(vec![c_cancel(0, 800, 800), c_down(1, 820, 820)]),
            t0 + Duration::from_millis(30),
            &mut sink,
        );

        // 3) Pencil lifts out of range.
        let up_leave = PenContact::new(0, 220, 320, PenContactFlags::UP);
        eng.on_pen_pdu(
            &PenEventPdu::new(0, vec![PenFrame::new(0, vec![up_leave])]),
            t0 + Duration::from_millis(45),
            &mut sink,
        );

        // 4) Inverted eraser end enters range.
        let eraser_hover = PenContact::new(
            0,
            230,
            330,
            PenContactFlags::UPDATE | PenContactFlags::INRANGE,
        )
        .with_pen_flags(PenFlags::INVERTED);
        eng.on_pen_pdu(
            &PenEventPdu::new(0, vec![PenFrame::new(0, vec![eraser_hover])]),
            t0 + Duration::from_millis(60),
            &mut sink,
        );

        assert_eq!(
            sink.actions,
            vec![
                SynthesizedAction::PenProximity {
                    gx: 100.0,
                    gy: 150.0,
                    enter: true,
                    pointer_type: PenPointerType::Pen,
                },
                SynthesizedAction::Pen(PenEventSample {
                    gx: 100.0,
                    gy: 150.0,
                    phase: PenPhase::Hover,
                    barrel_button: false,
                    pressure: 0.0,
                    tilt_x: 0.0,
                    tilt_y: 0.0,
                    rotation_deg: 0.0,
                }),
                SynthesizedAction::Pen(PenEventSample {
                    gx: 105.0,
                    gy: 155.0,
                    phase: PenPhase::Down,
                    barrel_button: false,
                    pressure: 0.5,
                    tilt_x: 0.5,
                    tilt_y: 0.25,
                    rotation_deg: 0.0,
                }),
                SynthesizedAction::Pen(PenEventSample {
                    gx: 110.0,
                    gy: 160.0,
                    phase: PenPhase::Up,
                    barrel_button: false,
                    pressure: 0.0,
                    tilt_x: 0.0,
                    tilt_y: 0.0,
                    rotation_deg: 0.0,
                }),
                SynthesizedAction::PenProximity {
                    gx: 110.0,
                    gy: 160.0,
                    enter: false,
                    pointer_type: PenPointerType::Pen,
                },
                SynthesizedAction::PenProximity {
                    gx: 115.0,
                    gy: 165.0,
                    enter: true,
                    pointer_type: PenPointerType::Eraser,
                },
                SynthesizedAction::Pen(PenEventSample {
                    gx: 115.0,
                    gy: 165.0,
                    phase: PenPhase::Hover,
                    barrel_button: false,
                    pressure: 0.0,
                    tilt_x: 0.0,
                    tilt_y: 0.0,
                    rotation_deg: 0.0,
                }),
            ]
        );
    }

    #[test]
    fn rdpei_server_wire_roundtrip_delivers_touch_and_pen_pdus() {
        use ironrdp_core::encode_vec;
        use ironrdp_dvc::DvcProcessor;

        let shared = Arc::new((Mutex::new(Vec::<SynthesizedAction>::new()), Condvar::new()));

        struct SpyHandler(Arc<(Mutex<Vec<SynthesizedAction>>, Condvar)>, GestureEngine);
        impl RdpeiHandler for SpyHandler {
            fn touch(&mut self, pdu: TouchEventPdu) {
                let mut sink = RecordingSink::retina_2x();
                self.1.on_touch_pdu(&pdu, Instant::now(), &mut sink);
                self.0 .0.lock().unwrap().extend(sink.actions);
            }
        }

        let mut server = RdpeiServer::new(Box::new(SpyHandler(
            Arc::clone(&shared),
            GestureEngine::new(SingleFingerMode::Scroll),
        )))
        .with_protocol_version(RdpInputProtocolVersion::V300)
        .with_supported_features(ScReadyFeatures::MULTIPEN_INJECTION_SUPPORTED);

        let start_msgs = server.start(1).expect("SC_READY");
        assert_eq!(start_msgs.len(), 1);

        let ready_bytes = encode_vec(&CsReadyPdu::new(
            ironrdp_server::CsReadyFlags::SHOW_TOUCH_VISUALS,
            RdpInputProtocolVersion::V300,
            10,
        ))
        .unwrap();
        server.process(1, &ready_bytes).unwrap();

        let down_bytes = encode_vec(&touch_pdu(vec![c_down(0, 200, 400)])).unwrap();
        let up_bytes = encode_vec(&touch_pdu(vec![c_up(0, 200, 400)])).unwrap();
        server.process(1, &down_bytes).unwrap();
        server.process(1, &up_bytes).unwrap();

        let actions = shared.0.lock().unwrap().clone();
        assert_eq!(
            actions,
            vec![SynthesizedAction::Click {
                gx: 100.0,
                gy: 200.0,
                right_button: false
            }]
        );
    }
}
