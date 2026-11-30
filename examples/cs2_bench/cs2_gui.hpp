#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <windowsx.h>

#include "cs2_sim.hpp"
#include "gamebot.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>

namespace cs2_gui {

constexpr int WINDOW_W = 1280;
constexpr int WINDOW_H = 760;

enum class ControlMode {
    Observe = 1,
    ControlT = 2,
    ControlCT = 3,
};

struct LiveTelemetry {
    std::string mode_badge = "CS2 BENCH 2v2 INTERATIVO";
    std::string status_line = "Pronto";
    int round = 1;
    int score_ct = 0;
    int score_t = 0;
    int money_t = 800;
    int money_ct = 800;
    int focused_agent = 0;

    // Bot inference readout for focused AI agent
    int32_t last_action = 0;
    float chosen_prob = 0.0f;
    float entropy = 0.0f;
    uint32_t latency_us = 0;
    int reason_code = 0;
    std::array<float, 4> continuous_cmd{{0.0f, 0.0f, 1.0f, 0.0f}};
    std::array<uint8_t, 8> last_mask{{1, 0, 1, 0, 0, 0, 0, 0}};
    bool has_inference = false;

    // Training bridge readout (used in bridge-visual)
    bool is_training_bridge = false;
    uint16_t bridge_port = 0;
    bool bridge_connected = false;
    uint64_t bridge_steps = 0;
    float last_reward = 0.0f;

    // Buy phase overlay state
    bool buy_overlay_active = false;
    std::string buy_screen_title = "FASE DE COMPRA (Buy Bot)";
    int buy_chosen_t = 0;
    int buy_chosen_ct = 0;

    std::deque<std::string> recent_events;

    void push_event(const std::string& line) {
        recent_events.push_front(line);
        while (recent_events.size() > 5) {
            recent_events.pop_back();
        }
    }
};

struct InputState {
    ControlMode control_mode = ControlMode::Observe;
    int controlled_slot = 0; // 0 or 1 within chosen team
    bool paused = false;
    float speed_mult = 1.0f;
    bool stochastic = false;

    int mouse_x = 408;
    int mouse_y = 360;
    bool lmb_down = false;
    bool rmb_down = false;

    bool request_reset = false;
    bool request_flash = false;
    bool request_smoke = false;
    bool request_toggle_stochastic = false;
    bool request_save_bmp = false;
};

namespace detail {

inline RECT map_rect() {
    // 32m x 24m (4:3 exact aspect ratio -> 760 x 570)
    return RECT{28, 74, 28 + 760, 74 + 570};
}

inline POINT world_to_screen(float wx, float wy) {
    const RECT r = map_rect();
    const float cx = 0.5f * static_cast<float>(r.left + r.right);
    const float cy = 0.5f * static_cast<float>(r.top + r.bottom);
    const float sx = static_cast<float>(r.right - r.left) / (2.0f * cs2::HALF_W);
    const float sy = static_cast<float>(r.bottom - r.top) / (2.0f * cs2::HALF_H);
    return POINT{
        static_cast<LONG>(std::lround(cx + wx * sx)),
        static_cast<LONG>(std::lround(cy - wy * sy)),
    };
}

inline void screen_to_world(int sx, int sy, float& out_wx, float& out_wy) {
    const RECT r = map_rect();
    const float cx = 0.5f * static_cast<float>(r.left + r.right);
    const float cy = 0.5f * static_cast<float>(r.top + r.bottom);
    const float scale_x = static_cast<float>(r.right - r.left) / (2.0f * cs2::HALF_W);
    const float scale_y = static_cast<float>(r.bottom - r.top) / (2.0f * cs2::HALF_H);
    out_wx = (static_cast<float>(sx) - cx) / scale_x;
    out_wy = -(static_cast<float>(sy) - cy) / scale_y;
}

inline int world_len_to_px(float len) {
    const RECT r = map_rect();
    const float scale_x = static_cast<float>(r.right - r.left) / (2.0f * cs2::HALF_W);
    return static_cast<int>(std::lround(len * scale_x));
}

inline void fill_rect_c(HDC hdc, int x1, int y1, int x2, int y2, COLORREF color) {
    HBRUSH br = CreateSolidBrush(color);
    RECT rc{x1, y1, x2, y2};
    FillRect(hdc, &rc, br);
    DeleteObject(br);
}

inline void draw_panel(HDC hdc, int x1, int y1, int x2, int y2, COLORREF fill, COLORREF border) {
    fill_rect_c(hdc, x1, y1, x2, y2, fill);
    HPEN pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ old_p = SelectObject(hdc, pen);
    HGDIOBJ old_b = SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Rectangle(hdc, x1, y1, x2, y2);
    SelectObject(hdc, old_b);
    SelectObject(hdc, old_p);
    DeleteObject(pen);
}

inline void draw_circle(HDC hdc, int cx, int cy, int rad, COLORREF fill, COLORREF border, int pen_w = 2) {
    HBRUSH br = (fill == CLR_INVALID) ? static_cast<HBRUSH>(GetStockObject(NULL_BRUSH)) : CreateSolidBrush(fill);
    HPEN pen = CreatePen(PS_SOLID, pen_w, border);
    HGDIOBJ old_b = SelectObject(hdc, br);
    HGDIOBJ old_p = SelectObject(hdc, pen);
    Ellipse(hdc, cx - rad, cy - rad, cx + rad, cy + rad);
    SelectObject(hdc, old_p);
    SelectObject(hdc, old_b);
    if (fill != CLR_INVALID) {
        DeleteObject(br);
    }
    DeleteObject(pen);
}

inline void draw_line_c(HDC hdc, int x1, int y1, int x2, int y2, COLORREF color, int width = 2) {
    HPEN pen = CreatePen(PS_SOLID, width, color);
    HGDIOBJ old_p = SelectObject(hdc, pen);
    MoveToEx(hdc, x1, y1, nullptr);
    LineTo(hdc, x2, y2);
    SelectObject(hdc, old_p);
    DeleteObject(pen);
}

inline void draw_text_c(HDC hdc, int x, int y, const std::string& text, COLORREF color, HFONT font = nullptr) {
    HGDIOBJ old_f = nullptr;
    if (font != nullptr) {
        old_f = SelectObject(hdc, font);
    }
    SetTextColor(hdc, color);
    SetBkMode(hdc, TRANSPARENT);
    TextOutA(hdc, x, y, text.c_str(), static_cast<int>(text.size()));
    if (old_f != nullptr) {
        SelectObject(hdc, old_f);
    }
}

inline void draw_progress_bar(
    HDC hdc,
    int x,
    int y,
    int w,
    int h,
    float frac,
    COLORREF bg,
    COLORREF fg,
    COLORREF border
) {
    const float clamped = std::clamp(frac, 0.0f, 1.0f);
    fill_rect_c(hdc, x, y, x + w, y + h, bg);
    const int fill_w = static_cast<int>(std::lround(static_cast<float>(w) * clamped));
    if (fill_w > 0) {
        fill_rect_c(hdc, x, y, x + fill_w, y + h, fg);
    }
    HPEN pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ old_p = SelectObject(hdc, pen);
    HGDIOBJ old_b = SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Rectangle(hdc, x, y, x + w, y + h);
    SelectObject(hdc, old_b);
    SelectObject(hdc, old_p);
    DeleteObject(pen);
}

inline void draw_compass(HDC hdc, int cx, int cy, int r, float vx, float vy, const char* label, COLORREF needle_col, HFONT font) {
    draw_circle(hdc, cx, cy, r, RGB(18, 22, 34), RGB(58, 72, 102), 1);
    draw_line_c(hdc, cx - r + 4, cy, cx + r - 4, cy, RGB(35, 42, 62), 1);
    draw_line_c(hdc, cx, cy - r + 4, cx, cy + r - 4, RGB(35, 42, 62), 1);
    const float mag = std::sqrt(vx * vx + vy * vy);
    const float clamp_scale = (mag > 1.0f) ? (1.0f / mag) : 1.0f;
    const int tx = cx + static_cast<int>(std::lround(vx * clamp_scale * static_cast<float>(r - 6)));
    const int ty = cy - static_cast<int>(std::lround(vy * clamp_scale * static_cast<float>(r - 6)));
    draw_line_c(hdc, cx, cy, tx, ty, needle_col, 3);
    draw_circle(hdc, tx, ty, 4, needle_col, RGB(255, 255, 255), 1);
    draw_text_c(hdc, cx - r, cy + r + 3, label, RGB(175, 190, 215), font);
}

inline const char* action_name_cs2(int32_t act) {
    static const char* kNames[8] = {
        "MOVER / POSICIONAR",
        "ATIRAR",
        "WALK SILENCIOSO",
        "RECARREGAR",
        "LANCAR SMOKE",
        "LANCAR FLASH",
        "LANCAR HE",
        "PLANT / DEFUSE C4",
    };
    if (act >= 0 && act < 8) {
        return kNames[act];
    }
    return "NONE";
}

inline const char* reason_name_short(int reason) {
    switch (reason) {
        case BOT_DECISION_REASON_C_GREEDY_MAX_PROB: return "GREEDY";
        case BOT_DECISION_REASON_C_SAMPLED_BY_PROBABILITY: return "ESTOC";
        case BOT_DECISION_REASON_C_REUSED_BETWEEN_DECISION_TICKS: return "REUSO";
        default: return "FALLBK";
    }
}

} // namespace detail

class CS2Window {
public:
    CS2Window() = default;
    ~CS2Window() {
        destroy();
    }
    CS2Window(const CS2Window&) = delete;
    CS2Window& operator=(const CS2Window&) = delete;

    bool create(const char* title) {
        HINSTANCE hinst = GetModuleHandleA(nullptr);
        const char* cls_name = "CS2BotInteractiveWnd";

        WNDCLASSA wc{};
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = &CS2Window::wnd_proc;
        wc.hInstance = hinst;
        wc.hCursor = LoadCursor(nullptr, IDC_CROSS);
        wc.hbrBackground = nullptr;
        wc.lpszClassName = cls_name;
        RegisterClassA(&wc);

        RECT desired{0, 0, WINDOW_W, WINDOW_H};
        AdjustWindowRect(&desired, WS_OVERLAPPEDWINDOW & ~WS_THICKFRAME & ~WS_MAXIMIZEBOX, FALSE);

        hwnd_ = CreateWindowExA(
            0,
            cls_name,
            title,
            (WS_OVERLAPPEDWINDOW & ~WS_THICKFRAME & ~WS_MAXIMIZEBOX) | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            desired.right - desired.left,
            desired.bottom - desired.top,
            nullptr,
            nullptr,
            hinst,
            this);
        if (hwnd_ == nullptr) {
            return false;
        }

        HDC screen_dc = GetDC(hwnd_);
        mem_dc_ = CreateCompatibleDC(screen_dc);
        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = WINDOW_W;
        bmi.bmiHeader.biHeight = WINDOW_H;
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 24;
        bmi.bmiHeader.biCompression = BI_RGB;
        dib_bmp_ = CreateDIBSection(screen_dc, &bmi, DIB_RGB_COLORS, &dib_bits_, nullptr, 0);
        ReleaseDC(hwnd_, screen_dc);
        if (mem_dc_ == nullptr || dib_bmp_ == nullptr || dib_bits_ == nullptr) {
            destroy();
            return false;
        }
        old_bmp_ = SelectObject(mem_dc_, dib_bmp_);

        font_title_ = CreateFontA(18, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                  OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, "Segoe UI");
        font_body_ = CreateFontA(14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                 OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, "Segoe UI");
        font_mono_ = CreateFontA(13, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                 OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, FIXED_PITCH, "Consolas");
        return true;
    }

    void destroy() {
        if (font_title_ != nullptr) { DeleteObject(font_title_); font_title_ = nullptr; }
        if (font_body_ != nullptr) { DeleteObject(font_body_); font_body_ = nullptr; }
        if (font_mono_ != nullptr) { DeleteObject(font_mono_); font_mono_ = nullptr; }
        if (mem_dc_ != nullptr) {
            if (old_bmp_ != nullptr) {
                SelectObject(mem_dc_, old_bmp_);
                old_bmp_ = nullptr;
            }
            DeleteDC(mem_dc_);
            mem_dc_ = nullptr;
        }
        if (dib_bmp_ != nullptr) {
            DeleteObject(dib_bmp_);
            dib_bmp_ = nullptr;
            dib_bits_ = nullptr;
        }
        if (hwnd_ != nullptr) {
            DestroyWindow(hwnd_);
            hwnd_ = nullptr;
        }
    }

    bool pump_messages() {
        MSG msg{};
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                closed_ = true;
                return false;
            }
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        return !closed_;
    }

    InputState& input() noexcept {
        return input_;
    }

    int active_human_agent(const cs2::CS2Arena& arena) {
        if (input_.control_mode == ControlMode::Observe) {
            return -1;
        }
        const int base = (input_.control_mode == ControlMode::ControlT) ? 0 : 2;
        int slot = ((input_.controlled_slot % 2) + 2) % 2;
        if (!arena.ops[static_cast<size_t>(base + slot)].alive &&
            arena.ops[static_cast<size_t>(base + (1 - slot))].alive) {
            slot = 1 - slot;
            input_.controlled_slot = slot;
        }
        return base + slot;
    }

    void sample_human_override(const cs2::CS2Arena& arena, cs2::OperatorOverride& out_ovr) {
        out_ovr = cs2::OperatorOverride{};
        const int idx = active_human_agent(arena);
        if (idx < 0 || hwnd_ == nullptr) {
            return;
        }
        const auto& op = arena.ops[static_cast<size_t>(idx)];
        if (!op.alive) {
            return;
        }

        const bool has_focus = (GetForegroundWindow() == hwnd_);
        auto key_down = [has_focus](int vk) -> bool {
            return has_focus && ((GetAsyncKeyState(vk) & 0x8000) != 0);
        };

        float mx = 0.0f;
        float my = 0.0f;
        if (key_down('A') || key_down(VK_LEFT)) mx -= 1.0f;
        if (key_down('D') || key_down(VK_RIGHT)) mx += 1.0f;
        if (key_down('W') || key_down(VK_UP)) my += 1.0f;
        if (key_down('S') || key_down(VK_DOWN)) my -= 1.0f;

        float cwx = 0.0f;
        float cwy = 0.0f;
        detail::screen_to_world(input_.mouse_x, input_.mouse_y, cwx, cwy);
        float ax = cwx - op.x;
        float ay = cwy - op.y;
        const float am = std::sqrt(ax * ax + ay * ay);
        if (am > 0.05f) {
            ax /= am;
            ay /= am;
        } else {
            ax = op.aim_x;
            ay = op.aim_y;
        }

        const auto mask = arena.action_mask(idx);
        int32_t act = 0;
        if ((key_down('E') || key_down(VK_SPACE)) && mask[7] == 1) {
            act = 7; // Plant or Defuse
        } else if (key_down('Q') && mask[4] == 1) {
            act = 4; // Smoke
        } else if (key_down('C') && mask[5] == 1) {
            act = 5; // Flash
        } else if (key_down('V') && mask[6] == 1) {
            act = 6; // HE
        } else if (key_down('R') && mask[3] == 1) {
            act = 3; // Reload
        } else if (((has_focus && input_.lmb_down) || key_down('J')) && mask[1] == 1) {
            act = 1; // Fire
        } else if (key_down(VK_SHIFT) && mask[2] == 1) {
            act = 2; // Walk silent
        }

        out_ovr.agent_idx = idx;
        out_ovr.move_x = mx;
        out_ovr.move_y = my;
        out_ovr.aim_x = ax;
        out_ovr.aim_y = ay;
        out_ovr.discrete_act = act;
    }

    void render(const cs2::CS2Arena& arena, const LiveTelemetry& tel) {
        if (mem_dc_ == nullptr) {
            return;
        }
        using namespace detail;

        fill_rect_c(mem_dc_, 0, 0, WINDOW_W, WINDOW_H, RGB(11, 14, 21));

        // Top match scoreboard
        draw_panel(mem_dc_, 16, 14, 800, 64, RGB(18, 22, 33), RGB(50, 60, 86));
        char top1[160];
        if (arena.bomb_planted) {
            std::snprintf(
                top1,
                sizeof(top1),
                "ROUND %d/%d  |  CT %d : %d T  |  C4 ARMADA (%.1fs)",
                tel.round,
                cs2::NUM_MATCH_ROUNDS,
                tel.score_ct,
                tel.score_t,
                static_cast<float>(arena.bomb_fuse) * 0.05f);
        } else {
            const float rem_s = static_cast<float>(std::max(0, cs2::MAX_ROUND_TICKS - arena.tick)) * 0.05f;
            std::snprintf(
                top1,
                sizeof(top1),
                "ROUND %d/%d  |  CT %d : %d T  |  TEMPO %.1fs",
                tel.round,
                cs2::NUM_MATCH_ROUNDS,
                tel.score_ct,
                tel.score_t,
                rem_s);
        }
        draw_text_c(
            mem_dc_,
            28,
            20,
            top1,
            arena.bomb_planted ? RGB(255, 118, 96) : RGB(238, 242, 255),
            font_title_);

        char top2[160];
        std::snprintf(top2, sizeof(top2), "T $%d  |  CT $%d", tel.money_t, tel.money_ct);
        draw_text_c(mem_dc_, 28, 43, top2, RGB(148, 226, 174), font_mono_);

        std::string badge = "MODO: ";
        COLORREF badge_col = RGB(96, 218, 255);
        if (tel.is_training_bridge) {
            badge = "TREINAMENTO PPO AO VIVO (CS2)";
            badge_col = RGB(178, 144, 255);
        } else if (input_.control_mode == ControlMode::Observe) {
            badge += "[1] 2v2 BOT VS BOT";
            badge_col = RGB(86, 232, 184);
        } else if (input_.control_mode == ControlMode::ControlT) {
            badge += "[2] VOCE: T" + std::to_string((input_.controlled_slot % 2) + 1);
            badge_col = RGB(255, 198, 72);
        } else {
            badge += "[3] VOCE: CT" + std::to_string((input_.controlled_slot % 2) + 1);
            badge_col = RGB(88, 196, 255);
        }
        draw_text_c(mem_dc_, 290, 43, badge, badge_col, font_mono_);

        // Map outer panel & Mirage Bombsite A canvas
        draw_panel(mem_dc_, 16, 70, 800, 654, RGB(15, 18, 27), RGB(44, 52, 76));
        const RECT mr = map_rect();
        draw_panel(mem_dc_, mr.left, mr.top, mr.right, mr.bottom, RGB(20, 24, 34), RGB(84, 96, 130));

        // Tactical grid lines
        for (int gx = -12; gx <= 12; gx += 4) {
            const POINT a = world_to_screen(static_cast<float>(gx), -cs2::HALF_H);
            const POINT b = world_to_screen(static_cast<float>(gx), cs2::HALF_H);
            draw_line_c(mem_dc_, a.x, mr.top + 2, b.x, mr.bottom - 2, RGB(28, 34, 48), 1);
        }
        for (int gy = -8; gy <= 8; gy += 4) {
            const POINT a = world_to_screen(-cs2::HALF_W, static_cast<float>(gy));
            const POINT b = world_to_screen(cs2::HALF_W, static_cast<float>(gy));
            draw_line_c(mem_dc_, mr.left + 2, a.y, mr.right - 2, b.y, RGB(28, 34, 48), 1);
        }

        // Bombsite A highlight zone
        const cs2::RectF site = cs2::bombsite_a();
        const POINT s_tl = world_to_screen(site.x1, site.y2);
        const POINT s_br = world_to_screen(site.x2, site.y1);
        draw_panel(mem_dc_, s_tl.x, s_tl.y, s_br.x, s_br.y, RGB(40, 24, 28), RGB(194, 78, 72));
        draw_text_c(mem_dc_, s_tl.x + 8, s_tl.y + 6, "BOMBSITE A", RGB(236, 118, 108), font_mono_);

        // Map spawns labels
        const POINT rmp = world_to_screen(-11.5f, -5.8f);
        const POINT pal = world_to_screen(-11.5f, 5.8f);
        const POINT cts = world_to_screen(11.8f, 0.2f);
        draw_text_c(mem_dc_, rmp.x, rmp.y, "RAMP (T)", RGB(204, 166, 92), font_mono_);
        draw_text_c(mem_dc_, pal.x, pal.y, "PALACE (T)", RGB(204, 166, 92), font_mono_);
        draw_text_c(mem_dc_, cts.x - 40, cts.y, "CT BASE", RGB(104, 178, 240), font_mono_);

        // Solid tactical covers (AABB)
        for (const auto& box : cs2::map_walls()) {
            const POINT b_tl = world_to_screen(box.x1, box.y2);
            const POINT b_br = world_to_screen(box.x2, box.y1);
            draw_panel(mem_dc_, b_tl.x, b_tl.y, b_br.x, b_br.y, RGB(48, 56, 74), RGB(114, 128, 162));
            draw_text_c(mem_dc_, b_tl.x + 6, b_tl.y + 6, box.label, RGB(205, 215, 238), font_mono_);
        }

        // Planted C4 marker
        if (arena.bomb_planted) {
            const POINT bp = world_to_screen(arena.bomb_x, arena.bomb_y);
            const int pulse_r = 12 + ((arena.tick % 10 < 5) ? 6 : 0);
            draw_circle(mem_dc_, bp.x, bp.y, pulse_r, CLR_INVALID, RGB(255, 76, 62), 2);
            draw_circle(mem_dc_, bp.x, bp.y, 7, RGB(255, 92, 68), RGB(255, 240, 180), 2);
            draw_text_c(mem_dc_, bp.x - 10, bp.y + 10, "C4", RGB(255, 224, 128), font_mono_);
        }

        // Smoke clouds
        for (const auto& sm : arena.smokes) {
            const POINT sp = world_to_screen(sm.x, sm.y);
            const int sr = std::max(12, world_len_to_px(sm.radius));
            draw_circle(mem_dc_, sp.x, sp.y, sr, RGB(88, 98, 114), RGB(166, 178, 198), 2);
            draw_text_c(mem_dc_, sp.x - 18, sp.y - 6, "SMOKE", RGB(230, 238, 248), font_mono_);
        }

        // Visual grenade pulses (Flash / HE / C4 blast)
        for (const auto& pu : arena.pulses) {
            const POINT pp = world_to_screen(pu.x, pu.y);
            const int pr = std::max(10, world_len_to_px(pu.radius));
            COLORREF col = (pu.kind == 0) ? RGB(255, 248, 178) : (pu.kind == 1 ? RGB(255, 134, 62) : RGB(255, 62, 62));
            draw_circle(mem_dc_, pp.x, pp.y, pr, CLR_INVALID, col, 2);
        }

        // Active flying grenades
        for (const auto& g : arena.grenades) {
            const POINT gp = world_to_screen(g.x, g.y);
            COLORREF gc = (g.kind == 0) ? RGB(178, 196, 224) : (g.kind == 1 ? RGB(255, 246, 134) : RGB(255, 108, 72));
            draw_circle(mem_dc_, gp.x, gp.y, 5, gc, RGB(255, 255, 255), 1);
        }

        // Bullet tracers
        for (const auto& tr : arena.tracers) {
            const POINT p1 = world_to_screen(tr.x1, tr.y1);
            const POINT p2 = world_to_screen(tr.x2, tr.y2);
            COLORREF tc = tr.headshot
                              ? RGB(255, 76, 86)
                              : (tr.team == 0 ? RGB(255, 214, 92) : RGB(96, 224, 255));
            draw_line_c(mem_dc_, p1.x, p1.y, p2.x, p2.y, tc, tr.hit ? 3 : 2);
        }

        // Operators (0,1 = T gold/amber, 2,3 = CT blue)
        const int human_idx = (input_.control_mode == ControlMode::Observe)
                                  ? -1
                                  : (((input_.control_mode == ControlMode::ControlT) ? 0 : 2) +
                                     (((input_.controlled_slot % 2) + 2) % 2));
        for (int i = 0; i < 4; ++i) {
            const auto& op = arena.ops[static_cast<size_t>(i)];
            if (!op.alive) continue;
            const POINT pt = world_to_screen(op.x, op.y);
            const POINT aim_tip = world_to_screen(op.x + op.aim_x * 1.9f, op.y + op.aim_y * 1.9f);
            const bool is_t = (op.team == 0);
            const bool is_human = (i == human_idx);

            draw_line_c(mem_dc_, pt.x, pt.y, aim_tip.x, aim_tip.y, is_t ? RGB(255, 228, 132) : RGB(152, 232, 255), 2);
            COLORREF fill = is_t ? RGB(224, 162, 52) : RGB(62, 152, 236);
            COLORREF edge = is_human ? RGB(108, 255, 168) : (op.flash_ticks > 8 ? RGB(255, 255, 255) : RGB(228, 236, 252));
            draw_circle(mem_dc_, pt.x, pt.y, 12, fill, edge, is_human ? 3 : 2);

            if (op.has_c4) {
                draw_circle(mem_dc_, pt.x + 10, pt.y - 10, 4, RGB(255, 76, 62), RGB(255, 232, 140), 1);
            }
            if (op.flash_ticks > 8) {
                draw_text_c(mem_dc_, pt.x - 20, pt.y - 32, "FLASH!", RGB(255, 255, 164), font_mono_);
            } else if (op.plant_progress > 0 || op.defuse_progress > 0) {
                const float frac = (op.team == 0)
                                       ? static_cast<float>(op.plant_progress) / static_cast<float>(cs2::BOMB_PLANT_TICKS)
                                       : static_cast<float>(op.defuse_progress) /
                                             static_cast<float>(op.has_kit ? cs2::DEFUSE_KIT_TICKS : cs2::DEFUSE_TICKS);
                draw_progress_bar(mem_dc_, pt.x - 18, pt.y - 26, 36, 5, frac, RGB(34, 38, 52), RGB(255, 214, 72), RGB(98, 108, 136));
            }

            draw_progress_bar(
                mem_dc_,
                pt.x - 16,
                pt.y - 19,
                32,
                4,
                op.hp / 100.0f,
                RGB(38, 18, 22),
                (op.hp > 35.0f) ? RGB(72, 228, 146) : RGB(242, 74, 86),
                RGB(60, 68, 92));

            char tag[24];
            std::snprintf(tag, sizeof(tag), "%s%s%d", is_human ? "*" : "", is_t ? "T" : "CT", (i % 2) + 1);
            draw_text_c(mem_dc_, pt.x - 12, pt.y + 14, tag, is_human ? RGB(112, 255, 174) : RGB(224, 232, 248), font_mono_);
        }

        // Buy Phase Overlay
        if (tel.buy_overlay_active) {
            draw_panel(mem_dc_, 64, 170, 752, 540, RGB(18, 22, 34), RGB(224, 184, 82));
            draw_text_c(mem_dc_, 84, 186, tel.buy_screen_title, RGB(255, 218, 114), font_title_);
            for (int t = 0; t < 6; ++t) {
                const int col = t % 2;
                const int row = t / 2;
                const int cx1 = 84 + col * 326;
                const int cy1 = 232 + row * 94;
                const bool t_pick = (t == tel.buy_chosen_t);
                const bool ct_pick = (t == tel.buy_chosen_ct);
                COLORREF border = (t_pick && ct_pick)
                                      ? RGB(118, 248, 186)
                                      : (t_pick ? RGB(255, 198, 72) : (ct_pick ? RGB(88, 196, 255) : RGB(68, 78, 108)));
                draw_panel(mem_dc_, cx1, cy1, cx1 + 310, cy1 + 80, RGB(26, 30, 44), border);
                const auto& tier = cs2::buy_tiers()[static_cast<size_t>(t)];
                draw_text_c(mem_dc_, cx1 + 12, cy1 + 12, tier.name, RGB(238, 244, 255), font_body_);
                std::string pick_lbl;
                if (t_pick) pick_lbl += "[T ESCOLHEU] ";
                if (ct_pick) pick_lbl += "[CT ESCOLHEU]";
                if (!pick_lbl.empty()) {
                    draw_text_c(mem_dc_, cx1 + 12, cy1 + 42, pick_lbl, border, font_mono_);
                }
            }
        }

        // Bottom keybindings strip
        draw_panel(mem_dc_, 16, 660, 800, 744, RGB(18, 22, 33), RGB(44, 52, 76));
        draw_text_c(
            mem_dc_,
            26,
            668,
            "[1] Bot vs Bot   [2] Jogar T   [3] Jogar CT   [Tab] Trocar Op   [Backsp] Reset Partida",
            RGB(196, 208, 232),
            font_body_);
        draw_text_c(
            mem_dc_,
            26,
            690,
            "[WASD] Mover  [LMB/J] Atirar  [Shift] Walk  [R] Reload  [Q] Smoke  [C] Flash  [V] HE  [E/Spc] Plant/Defuse",
            RGB(164, 182, 212),
            font_body_);
        draw_text_c(
            mem_dc_,
            26,
            712,
            "[F] Flash no Site   [G] Smoke no Site   [P] Pausar   [+/-] Vel   [T] Greedy/Estoc",
            RGB(148, 164, 196),
            font_body_);

        // Right Panel Card 1: Economy & Focused Operator
        draw_panel(mem_dc_, 814, 14, 1264, 174, RGB(18, 22, 33), RGB(50, 60, 86));
        draw_text_c(mem_dc_, 828, 22, tel.mode_badge, RGB(255, 216, 114), font_title_);

        char r1[128];
        std::snprintf(
            r1,
            sizeof(r1),
            "Vel:%.2fx%s | Pol:%s | Foco:%s%d",
            input_.speed_mult,
            input_.paused ? " [PAUSA]" : "",
            input_.stochastic ? "Estoc" : "Greedy",
            (tel.focused_agent < 2) ? "T" : "CT",
            (tel.focused_agent % 2) + 1);
        draw_text_c(mem_dc_, 828, 52, r1, RGB(224, 232, 248), font_mono_);

        const auto& fop = arena.ops[static_cast<size_t>(std::clamp(tel.focused_agent, 0, 3))];
        const auto& fwpn = cs2::weapons()[static_cast<size_t>(fop.weapon_id)];
        std::snprintf(
            r1,
            sizeof(r1),
            "HP:%.0f Arm:%.0f | %s (%d/%d)",
            fop.hp,
            fop.armor,
            fwpn.name,
            fop.ammo,
            fwpn.mag_size);
        draw_text_c(mem_dc_, 828, 76, r1, RGB(154, 224, 194), font_mono_);

        std::snprintf(
            r1,
            sizeof(r1),
            "Util: Smk:%d Fls:%d HE:%d | %s",
            fop.smokes,
            fop.flashes,
            fop.hes,
            fop.has_c4 ? "C4" : (fop.has_kit ? "KIT" : "STD"));
        draw_text_c(mem_dc_, 828, 100, r1, RGB(150, 210, 248), font_mono_);

        std::string sl = (tel.status_line.size() > 54) ? (tel.status_line.substr(0, 51) + "...") : tel.status_line;
        draw_text_c(mem_dc_, 828, 128, sl, RGB(180, 192, 218), font_body_);

        // Right Panel Card 2: Live Bot Decision Telemetry OR NonBlocking Bridge
        draw_panel(mem_dc_, 814, 186, 1264, 466, RGB(18, 22, 33), RGB(50, 60, 86));
        if (tel.is_training_bridge) {
            draw_text_c(mem_dc_, 828, 196, "BRIDGE NAO-BLOQUEANTE (TREINO PPO)", RGB(178, 144, 255), font_title_);
            char bb[128];
            std::snprintf(
                bb,
                sizeof(bb),
                "Porta:%u | %s",
                static_cast<unsigned>(tel.bridge_port),
                tel.bridge_connected ? "CONECTADO (gamebot-train)" : "AGUARDANDO CONEXAO");
            draw_text_c(mem_dc_, 828, 230, bb, tel.bridge_connected ? RGB(88, 242, 176) : RGB(255, 206, 92), font_mono_);
            std::snprintf(
                bb,
                sizeof(bb),
                "Steps Bridge:%llu | Recomp:%+.3f",
                static_cast<unsigned long long>(tel.bridge_steps),
                tel.last_reward);
            draw_text_c(mem_dc_, 828, 256, bb, RGB(224, 234, 250), font_mono_);
            draw_text_c(mem_dc_, 828, 286, "Janela responsiva mesmo sem cliente.", RGB(168, 182, 208), font_body_);
            draw_text_c(mem_dc_, 828, 308, "Use [2] ou [3] para jogar contra a IA!", RGB(255, 214, 112), font_body_);
        } else {
            draw_text_c(mem_dc_, 828, 196, "TELEMETRIA DA IA (ARVORE DE DECISAO)", RGB(116, 224, 255), font_title_);
            if (tel.has_inference) {
                char inf[128];
                std::snprintf(
                    inf,
                    sizeof(inf),
                    "Acao: %-18s | Prob:%5.1f%%",
                    action_name_cs2(tel.last_action),
                    tel.chosen_prob * 100.0f);
                draw_text_c(mem_dc_, 828, 224, inf, RGB(94, 244, 188), font_mono_);
                draw_progress_bar(mem_dc_, 828, 246, 420, 11, tel.chosen_prob, RGB(28, 32, 48), RGB(64, 214, 168), RGB(68, 80, 110));

                std::snprintf(
                    inf,
                    sizeof(inf),
                    "Entropia:%.3f | Lat:%uus | %s",
                    tel.entropy,
                    tel.latency_us,
                    reason_name_short(tel.reason_code));
                draw_text_c(mem_dc_, 828, 264, inf, RGB(224, 210, 134), font_mono_);
                draw_progress_bar(mem_dc_, 828, 285, 420, 9, tel.entropy / 2.08f, RGB(28, 32, 48), RGB(255, 168, 68), RGB(68, 80, 110));

                static const char* kTags[8] = {"MOV", "FIR", "WLK", "RLD", "SMK", "FLS", "HE ", "C4 "};
                for (int m = 0; m < 8; ++m) {
                    const int bx = 828 + m * 53;
                    const bool ok = (tel.last_mask[static_cast<size_t>(m)] == 1);
                    const bool chosen = (tel.last_action == m);
                    draw_panel(
                        mem_dc_,
                        bx,
                        304,
                        bx + 47,
                        326,
                        chosen ? RGB(42, 118, 98) : (ok ? RGB(30, 38, 54) : RGB(36, 22, 28)),
                        chosen ? RGB(96, 255, 206) : (ok ? RGB(74, 96, 132) : RGB(112, 52, 62)));
                    draw_text_c(mem_dc_, bx + 10, 308, kTags[m], ok ? RGB(236, 244, 255) : RGB(144, 90, 98), font_mono_);
                }
            } else {
                draw_text_c(mem_dc_, 828, 226, "Aguardando inferencia da rede...", RGB(170, 180, 204), font_body_);
            }
        }

        draw_compass(mem_dc_, 918, 392, 34, tel.continuous_cmd[0], tel.continuous_cmd[1], "Move (vx,vy)", RGB(84, 232, 176), font_mono_);
        draw_compass(mem_dc_, 1125, 392, 34, tel.continuous_cmd[2], tel.continuous_cmd[3], "Mira (ax,ay)", RGB(96, 212, 255), font_mono_);

        // Right Panel Card 3: Kill Feed & Match Feed
        draw_panel(mem_dc_, 814, 478, 1264, 744, RGB(18, 22, 33), RGB(50, 60, 86));
        draw_text_c(mem_dc_, 828, 488, "KILL FEED & HISTORICO DO ROUND", RGB(255, 206, 120), font_title_);
        int y_kf = 516;
        if (arena.kill_feed.empty()) {
            draw_text_c(mem_dc_, 828, y_kf, "Sem abates no round ainda.", RGB(152, 164, 192), font_mono_);
            y_kf += 20;
        } else {
            int shown = 0;
            for (const auto& k : arena.kill_feed) {
                if (shown >= 5) break;
                std::string txt = (k.text.size() > 50) ? (k.text.substr(0, 47) + "...") : k.text;
                draw_text_c(mem_dc_, 828, y_kf, txt, RGB(255, 166, 128), font_mono_);
                y_kf += 20;
                ++shown;
            }
        }
        draw_line_c(mem_dc_, 828, 622, 1250, 622, RGB(44, 52, 76), 1);
        int y_ev = 630;
        for (const auto& ev : tel.recent_events) {
            std::string trimmed = (ev.size() > 50) ? (ev.substr(0, 47) + "...") : ev;
            draw_text_c(mem_dc_, 828, y_ev, trimmed, RGB(188, 200, 224), font_mono_);
            y_ev += 20;
        }

        HDC wdc = GetDC(hwnd_);
        BitBlt(wdc, 0, 0, WINDOW_W, WINDOW_H, mem_dc_, 0, 0, SRCCOPY);
        ReleaseDC(hwnd_, wdc);
    }

    bool save_bmp(const std::string& path) const {
        if (dib_bits_ == nullptr || path.empty()) {
            return false;
        }
        const uint32_t row_bytes = static_cast<uint32_t>(((WINDOW_W * 3 + 3) / 4) * 4);
        const uint32_t img_bytes = row_bytes * static_cast<uint32_t>(WINDOW_H);

        BITMAPFILEHEADER bfh{};
        bfh.bfType = 0x4D42;
        bfh.bfOffBits = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER);
        bfh.bfSize = bfh.bfOffBits + img_bytes;

        BITMAPINFOHEADER bih{};
        bih.biSize = sizeof(BITMAPINFOHEADER);
        bih.biWidth = WINDOW_W;
        bih.biHeight = WINDOW_H;
        bih.biPlanes = 1;
        bih.biBitCount = 24;
        bih.biCompression = BI_RGB;
        bih.biSizeImage = img_bytes;

        FILE* fp = nullptr;
        if (fopen_s(&fp, path.c_str(), "wb") != 0 || fp == nullptr) {
            return false;
        }
        std::fwrite(&bfh, sizeof(bfh), 1, fp);
        std::fwrite(&bih, sizeof(bih), 1, fp);
        std::fwrite(dib_bits_, 1, img_bytes, fp);
        std::fclose(fp);
        return true;
    }

private:
    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        CS2Window* self = reinterpret_cast<CS2Window*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTA*>(lp);
            self = reinterpret_cast<CS2Window*>(cs->lpCreateParams);
            SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        }
        if (self != nullptr) {
            return self->handle_message(hwnd, msg, wp, lp);
        }
        return DefWindowProcA(hwnd, msg, wp, lp);
    }

    LRESULT handle_message(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        switch (msg) {
            case WM_CLOSE:
                closed_ = true;
                PostQuitMessage(0);
                return 0;
            case WM_DESTROY:
                closed_ = true;
                return 0;
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps{};
                HDC hdc = BeginPaint(hwnd, &ps);
                if (mem_dc_ != nullptr) {
                    BitBlt(hdc, 0, 0, WINDOW_W, WINDOW_H, mem_dc_, 0, 0, SRCCOPY);
                }
                EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_MOUSEMOVE:
                input_.mouse_x = GET_X_LPARAM(lp);
                input_.mouse_y = GET_Y_LPARAM(lp);
                return 0;
            case WM_LBUTTONDOWN:
                input_.lmb_down = true;
                input_.mouse_x = GET_X_LPARAM(lp);
                input_.mouse_y = GET_Y_LPARAM(lp);
                SetFocus(hwnd);
                return 0;
            case WM_LBUTTONUP:
                input_.lmb_down = false;
                return 0;
            case WM_RBUTTONDOWN:
                input_.rmb_down = true;
                input_.mouse_x = GET_X_LPARAM(lp);
                input_.mouse_y = GET_Y_LPARAM(lp);
                SetFocus(hwnd);
                return 0;
            case WM_RBUTTONUP:
                input_.rmb_down = false;
                return 0;
            case WM_KEYDOWN: {
                if (wp == '1') input_.control_mode = ControlMode::Observe;
                else if (wp == '2') input_.control_mode = ControlMode::ControlT;
                else if (wp == '3') input_.control_mode = ControlMode::ControlCT;
                else if (wp == VK_TAB) input_.controlled_slot = (input_.controlled_slot + 1) % 2;
                else if (wp == 'P') input_.paused = !input_.paused;
                else if (wp == 'F') input_.request_flash = true;
                else if (wp == 'G') input_.request_smoke = true;
                else if (wp == VK_BACK) input_.request_reset = true;
                else if (wp == 'T') input_.request_toggle_stochastic = true;
                else if (wp == VK_F12) input_.request_save_bmp = true;
                else if (wp == VK_OEM_PLUS || wp == VK_ADD) {
                    input_.speed_mult = std::min(4.0f, input_.speed_mult * 2.0f);
                } else if (wp == VK_OEM_MINUS || wp == VK_SUBTRACT) {
                    input_.speed_mult = std::max(0.25f, input_.speed_mult * 0.5f);
                }
                return 0;
            }
            default:
                return DefWindowProcA(hwnd, msg, wp, lp);
        }
    }

    HWND hwnd_ = nullptr;
    HDC mem_dc_ = nullptr;
    HBITMAP dib_bmp_ = nullptr;
    HGDIOBJ old_bmp_ = nullptr;
    void* dib_bits_ = nullptr;
    HFONT font_title_ = nullptr;
    HFONT font_body_ = nullptr;
    HFONT font_mono_ = nullptr;
    bool closed_ = false;
    InputState input_{};
};

} // namespace cs2_gui
