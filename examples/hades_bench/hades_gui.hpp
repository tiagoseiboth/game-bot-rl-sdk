#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <windowsx.h>

#include "gamebot.h"
#include "hades_sim.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

namespace hades_gui {

constexpr int WINDOW_W = 1280;
constexpr int WINDOW_H = 760;

enum class ControlMode {
    Observe = 1,
    EnemyControl = 2,
    HeroControl = 3,
};

struct LiveTelemetry {
    std::string mode_badge = "HADES BENCH INTERATIVO";
    std::string status_line = "Pronto";
    int run_index = 1;
    int full_clears = 0;
    float run_dmg_dealt = 0.0f;
    float run_dmg_taken = 0.0f;
    int run_dodges = 0;

    // Bot inference readout
    int32_t last_action = 0;
    float chosen_prob = 0.0f;
    float entropy = 0.0f;
    uint32_t latency_us = 0;
    int reason_code = 0;
    int backend_code = 0;
    std::array<float, 4> continuous_cmd{{0.0f, 0.0f, 1.0f, 0.0f}};
    std::array<uint8_t, 6> last_mask{{1, 1, 1, 1, 1, 0}};
    bool has_inference = false;

    // Training bridge readout (used in bridge-visual)
    bool is_training_bridge = false;
    uint16_t bridge_port = 0;
    bool bridge_connected = false;
    uint64_t bridge_steps = 0;
    float last_reward = 0.0f;

    // Build screen overlay state
    bool build_overlay_active = false;
    std::string build_screen_title;
    std::array<hades::Offer, 3> build_offers{};
    int build_chosen_idx = 0;
    int build_rerolls_used = 0;

    // Rolling event feed
    std::deque<std::string> recent_events;

    void push_event(const std::string& line) {
        recent_events.push_front(line);
        while (recent_events.size() > 8) {
            recent_events.pop_back();
        }
    }
};

struct InputState {
    ControlMode control_mode = ControlMode::Observe;
    int controlled_enemy = 0;
    bool paused = false;
    float speed_mult = 1.0f;
    bool stochastic = false;

    int mouse_x = 408;
    int mouse_y = 384;
    bool lmb_down = false;
    bool rmb_down = false;

    bool request_reset = false;
    bool request_spawn_enemy = false;
    bool request_barrage = false;
    bool request_toggle_stochastic = false;
    bool request_save_bmp = false;
};

namespace detail {

inline RECT arena_rect() {
    return RECT{98, 74, 98 + 620, 74 + 620};
}

inline POINT world_to_screen(float wx, float wy) {
    const RECT r = arena_rect();
    const float cx = 0.5f * static_cast<float>(r.left + r.right);
    const float cy = 0.5f * static_cast<float>(r.top + r.bottom);
    const float half_px = 0.5f * static_cast<float>(r.right - r.left) - 18.0f;
    const float scale = half_px / hades::ARENA_HALF;
    return POINT{
        static_cast<LONG>(std::lround(cx + wx * scale)),
        static_cast<LONG>(std::lround(cy - wy * scale)),
    };
}

inline void screen_to_world(int sx, int sy, float& out_wx, float& out_wy) {
    const RECT r = arena_rect();
    const float cx = 0.5f * static_cast<float>(r.left + r.right);
    const float cy = 0.5f * static_cast<float>(r.top + r.bottom);
    const float half_px = 0.5f * static_cast<float>(r.right - r.left) - 18.0f;
    const float scale = half_px / hades::ARENA_HALF;
    out_wx = (static_cast<float>(sx) - cx) / scale;
    out_wy = -(static_cast<float>(sy) - cy) / scale;
}

inline float world_len_to_px(float len) {
    const RECT r = arena_rect();
    const float half_px = 0.5f * static_cast<float>(r.right - r.left) - 18.0f;
    return len * (half_px / hades::ARENA_HALF);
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
    draw_text_c(hdc, cx - r, cy + r + 4, label, RGB(175, 190, 215), font);
}

inline const char* action_name_pt(int32_t act) {
    static const char* kNames[6] = {
        "MOVER / ESPERAR",
        "ATAQUE",
        "ESPECIAL",
        "CAST (PROJETIL)",
        "DASH (ESQUIVA)",
        "CHAMADO DIVINO",
    };
    if (act >= 0 && act < 6) {
        return kNames[act];
    }
    return "DESCONHECIDO";
}

inline const char* reason_name_pt(int reason) {
    switch (reason) {
        case BOT_DECISION_REASON_C_GREEDY_MAX_PROB: return "GREEDY";
        case BOT_DECISION_REASON_C_SAMPLED_BY_PROBABILITY: return "ESTOCASTICO";
        case BOT_DECISION_REASON_C_REUSED_BETWEEN_DECISION_TICKS: return "REUSO_TICK";
        default: return "FALLBACK";
    }
}

} // namespace detail

class HadesWindow {
public:
    HadesWindow() = default;
    ~HadesWindow() {
        destroy();
    }
    HadesWindow(const HadesWindow&) = delete;
    HadesWindow& operator=(const HadesWindow&) = delete;

    bool create(const char* title) {
        HINSTANCE hinst = GetModuleHandleA(nullptr);
        const char* cls_name = "HadesBotInteractiveWnd";

        WNDCLASSA wc{};
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = &HadesWindow::wnd_proc;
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
            this
        );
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

    bool is_closed() const noexcept {
        return closed_;
    }

    InputState& input() noexcept {
        return input_;
    }

    void sample_realtime_controls(
        const hades::CombatChamber& ch,
        hades::EnemyControlOverride& out_enemy_ovr,
        int32_t& out_hero_disc,
        std::array<float, 4>& out_hero_cont,
        bool& out_hero_override_active
    ) {
        out_enemy_ovr = hades::EnemyControlOverride{};
        out_hero_disc = 0;
        out_hero_cont = {{0.0f, 0.0f, 1.0f, 0.0f}};
        out_hero_override_active = false;

        if (hwnd_ == nullptr) {
            return;
        }

        // Clamp controlled enemy to a living enemy index when in EnemyControl
        if (input_.control_mode == ControlMode::EnemyControl && !ch.enemies.empty()) {
            const int n = static_cast<int>(ch.enemies.size());
            if (input_.controlled_enemy < 0 || input_.controlled_enemy >= n ||
                !ch.enemies[static_cast<size_t>(input_.controlled_enemy)].alive) {
                for (int i = 0; i < n; ++i) {
                    if (ch.enemies[static_cast<size_t>(i)].alive) {
                        input_.controlled_enemy = i;
                        break;
                    }
                }
            }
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

        float cursor_wx = 0.0f;
        float cursor_wy = 0.0f;
        detail::screen_to_world(input_.mouse_x, input_.mouse_y, cursor_wx, cursor_wy);

        if (input_.control_mode == ControlMode::EnemyControl &&
            input_.controlled_enemy >= 0 &&
            input_.controlled_enemy < static_cast<int>(ch.enemies.size()) &&
            ch.enemies[static_cast<size_t>(input_.controlled_enemy)].alive) {
            const auto& e = ch.enemies[static_cast<size_t>(input_.controlled_enemy)];
            out_enemy_ovr.enemy_index = input_.controlled_enemy;
            out_enemy_ovr.move_x = mx;
            out_enemy_ovr.move_y = my;
            float ax = cursor_wx - e.x;
            float ay = cursor_wy - e.y;
            const float am = std::sqrt(ax * ax + ay * ay);
            if (am > 0.05f) {
                out_enemy_ovr.aim_x = ax / am;
                out_enemy_ovr.aim_y = ay / am;
            }
            out_enemy_ovr.trigger_primary = (has_focus && input_.lmb_down) || key_down('J');
            out_enemy_ovr.trigger_burst = (has_focus && input_.rmb_down) || key_down('K');
        } else if (input_.control_mode == ControlMode::HeroControl) {
            out_hero_override_active = true;
            float ax = cursor_wx - ch.px;
            float ay = cursor_wy - ch.py;
            const float am = std::sqrt(ax * ax + ay * ay);
            if (am > 0.05f) {
                ax /= am;
                ay /= am;
            } else {
                ax = 1.0f;
                ay = 0.0f;
            }
            out_hero_cont = {{mx, my, ax, ay}};
            const auto mask = ch.action_mask();
            if ((key_down(VK_SPACE) || key_down(VK_SHIFT)) && mask[4] == 1) {
                out_hero_disc = 4; // Dash
            } else if ((key_down('Q')) && mask[5] == 1) {
                out_hero_disc = 5; // Call
            } else if ((key_down('E')) && mask[3] == 1) {
                out_hero_disc = 3; // Cast
            } else if (((has_focus && input_.rmb_down) || key_down('K')) && mask[2] == 1) {
                out_hero_disc = 2; // Special
            } else if (((has_focus && input_.lmb_down) || key_down('J')) && mask[1] == 1) {
                out_hero_disc = 1; // Attack
            } else {
                out_hero_disc = 0; // Move/Idle
            }
        }
    }

    void render(const hades::CombatChamber& ch, const LiveTelemetry& tel) {
        if (mem_dc_ == nullptr) {
            return;
        }
        using namespace detail;

        // Global backdrop
        fill_rect_c(mem_dc_, 0, 0, WINDOW_W, WINDOW_H, RGB(12, 14, 22));

        // Top HUD bar over arena
        draw_panel(mem_dc_, 16, 14, 800, 64, RGB(20, 24, 36), RGB(48, 56, 82));
        const auto& wpn = hades::weapons()[static_cast<size_t>(std::clamp(ch.build.weapon_id, 0, 2))];

        char header_buf[160];
        std::snprintf(
            header_buf,
            sizeof(header_buf),
            "CAMARA %d/%d  |  %s  |  OURO: %dg  |  REROLLS: %d",
            ch.chamber_idx,
            hades::NUM_CHAMBERS,
            wpn.name,
            ch.build.gold,
            ch.build.rerolls);
        draw_text_c(mem_dc_, 28, 22, header_buf, RGB(236, 242, 255), font_title_);

        const float hp_frac = ch.build.hp / std::max(1.0f, ch.build.max_hp);
        draw_progress_bar(
            mem_dc_,
            28,
            46,
            240,
            12,
            hp_frac,
            RGB(42, 18, 24),
            (hp_frac > 0.35f) ? RGB(54, 214, 138) : RGB(242, 72, 84),
            RGB(75, 86, 118));
        char hp_txt[64];
        std::snprintf(hp_txt, sizeof(hp_txt), "HP %.0f / %.0f", ch.build.hp, ch.build.max_hp);
        draw_text_c(mem_dc_, 278, 43, hp_txt, RGB(220, 230, 248), font_mono_);

        std::string badge = "MODO: ";
        COLORREF badge_col = RGB(96, 218, 255);
        if (tel.is_training_bridge) {
            badge = "TREINAMENTO PPO AO VIVO";
            badge_col = RGB(166, 138, 255);
        } else if (input_.control_mode == ControlMode::Observe) {
            badge += "[1] BOT AUTONOMO";
            badge_col = RGB(82, 226, 178);
        } else if (input_.control_mode == ControlMode::EnemyControl) {
            badge += "[2] VOCE CONTROLA INIMIGO #" + std::to_string(input_.controlled_enemy + 1);
            badge_col = RGB(255, 198, 72);
        } else {
            badge += "[3] VOCE CONTROLA HEROI";
            badge_col = RGB(92, 206, 255);
        }
        draw_text_c(mem_dc_, 435, 43, badge, badge_col, font_mono_);

        // Arena outer card + tactical grid
        draw_panel(mem_dc_, 16, 70, 800, 698, RGB(16, 19, 29), RGB(44, 52, 76));
        const RECT ar = arena_rect();
        draw_panel(mem_dc_, ar.left, ar.top, ar.right, ar.bottom, RGB(18, 22, 34), RGB(112, 76, 148));
        for (int g = -12; g <= 12; g += 4) {
            const POINT a = world_to_screen(static_cast<float>(g), -hades::ARENA_HALF);
            const POINT b = world_to_screen(static_cast<float>(g), hades::ARENA_HALF);
            draw_line_c(mem_dc_, a.x, ar.top + 2, b.x, ar.bottom - 2, RGB(28, 34, 50), 1);
            const POINT c = world_to_screen(-hades::ARENA_HALF, static_cast<float>(g));
            const POINT d = world_to_screen(hades::ARENA_HALF, static_cast<float>(g));
            draw_line_c(mem_dc_, ar.left + 2, c.y, ar.right - 2, d.y, RGB(28, 34, 50), 1);
        }

        // Visual FX under entities
        for (const auto& fx : ch.vfx) {
            const POINT p = world_to_screen(fx.x, fx.y);
            const int rpx = std::max(6, static_cast<int>(std::lround(world_len_to_px(fx.radius))));
            COLORREF col = RGB(90, 225, 255);
            if (fx.kind == 1) col = RGB(192, 118, 255);
            else if (fx.kind == 2) col = RGB(255, 215, 92);
            else if (fx.kind == 3) col = RGB(66, 232, 188);
            else if (fx.kind == 4) col = RGB(255, 108, 72);
            draw_circle(mem_dc_, p.x, p.y, rpx, CLR_INVALID, col, 2);
        }

        // Enemies
        for (size_t i = 0; i < ch.enemies.size(); ++i) {
            const auto& e = ch.enemies[i];
            if (!e.alive) {
                continue;
            }
            const POINT ep = world_to_screen(e.x, e.y);
            const int er = (e.kind == 2) ? 22 : 14;
            COLORREF fill = RGB(224, 72, 86);
            if (e.kind == 1) fill = RGB(204, 78, 198);
            else if (e.kind == 2) fill = RGB(238, 128, 52);

            if (e.telegraph > 0) {
                const float blast_r = (e.kind == 2) ? 3.2f : (e.kind == 0 ? 2.5f : 1.6f);
                const int ring_px = static_cast<int>(std::lround(world_len_to_px(blast_r)));
                draw_circle(mem_dc_, ep.x, ep.y, ring_px, CLR_INVALID, RGB(255, 152, 54), 2);
            }

            const bool is_user_enemy = (input_.control_mode == ControlMode::EnemyControl &&
                                        static_cast<int>(i) == input_.controlled_enemy);
            draw_circle(
                mem_dc_,
                ep.x,
                ep.y,
                er,
                fill,
                is_user_enemy ? RGB(255, 232, 92) : RGB(255, 196, 196),
                is_user_enemy ? 3 : 2);

            if (is_user_enemy) {
                draw_circle(mem_dc_, ep.x, ep.y, er + 6, CLR_INVALID, RGB(255, 232, 92), 2);
                draw_text_c(mem_dc_, ep.x - 16, ep.y - er - 24, "VOCE", RGB(255, 232, 92), font_mono_);
                float cwx = 0.0f;
                float cwy = 0.0f;
                screen_to_world(input_.mouse_x, input_.mouse_y, cwx, cwy);
                const float adx = cwx - e.x;
                const float ady = cwy - e.y;
                const float am = std::max(0.01f, std::sqrt(adx * adx + ady * ady));
                const POINT aim_pt = world_to_screen(e.x + (adx / am) * 3.0f, e.y + (ady / am) * 3.0f);
                draw_line_c(mem_dc_, ep.x, ep.y, aim_pt.x, aim_pt.y, RGB(255, 224, 96), 2);
            }

            // Enemy mini HP bar
            draw_progress_bar(
                mem_dc_,
                ep.x - 20,
                ep.y - er - 9,
                40,
                5,
                e.hp / std::max(1.0f, e.max_hp),
                RGB(34, 16, 20),
                RGB(244, 88, 96),
                RGB(64, 34, 42));
        }

        // Projectiles
        for (const auto& pr : ch.projectiles) {
            if (!pr.active) {
                continue;
            }
            const POINT pp = world_to_screen(pr.x, pr.y);
            const POINT tail = world_to_screen(pr.x - pr.vx * 0.04f, pr.y - pr.vy * 0.04f);
            const COLORREF pcol = pr.from_player ? RGB(82, 236, 255) : RGB(255, 96, 72);
            draw_line_c(mem_dc_, tail.x, tail.y, pp.x, pp.y, pcol, 3);
            draw_circle(mem_dc_, pp.x, pp.y, pr.from_player ? 5 : 6, pcol, RGB(255, 255, 255), 1);
        }

        // Hero (Zagreus / Bot or Human)
        const POINT hp = world_to_screen(ch.px, ch.py);
        const POINT aim_tip = world_to_screen(ch.px + ch.aim_x * 2.1f, ch.py + ch.aim_y * 2.1f);
        draw_line_c(mem_dc_, hp.x, hp.y, aim_tip.x, aim_tip.y, RGB(140, 245, 255), 3);
        const bool invuln = ch.iframe_ticks > 0;
        draw_circle(
            mem_dc_,
            hp.x,
            hp.y,
            15,
            invuln ? RGB(114, 255, 232) : RGB(54, 212, 184),
            invuln ? RGB(255, 238, 128) : RGB(230, 255, 250),
            invuln ? 3 : 2);
        draw_text_c(
            mem_dc_,
            hp.x - 16,
            hp.y + 18,
            (input_.control_mode == ControlMode::HeroControl) ? "VOCE" : "BOT",
            RGB(142, 245, 224),
            font_mono_);

        // Build / Shop 3-card overlay when selecting an offer
        if (tel.build_overlay_active) {
            draw_panel(mem_dc_, 54, 210, 762, 540, RGB(22, 20, 38), RGB(224, 178, 86));
            draw_text_c(mem_dc_, 76, 226, tel.build_screen_title, RGB(255, 220, 118), font_title_);
            for (int c = 0; c < 3; ++c) {
                const int cx1 = 74 + c * 224;
                const int cx2 = cx1 + 210;
                const bool picked = (c == tel.build_chosen_idx);
                draw_panel(
                    mem_dc_,
                    cx1,
                    270,
                    cx2,
                    505,
                    picked ? RGB(34, 48, 66) : RGB(24, 26, 40),
                    picked ? RGB(78, 242, 186) : RGB(78, 82, 116));
                const auto& off = tel.build_offers[static_cast<size_t>(c)];
                std::string title_line = "#" + std::to_string(c + 1) + " " + off.name;
                if (title_line.size() > 26) {
                    title_line = title_line.substr(0, 24) + "..";
                }
                draw_text_c(mem_dc_, cx1 + 10, 286, title_line, RGB(240, 244, 255), font_body_);
                char det[96];
                std::snprintf(det, sizeof(det), "Sinergia: %.2f", off.synergy_score);
                draw_text_c(mem_dc_, cx1 + 10, 322, det, RGB(170, 212, 255), font_mono_);
                if (off.atk_delta > 0.0f) {
                    std::snprintf(det, sizeof(det), "+%.0f%% Ataque", off.atk_delta * 100.0f);
                    draw_text_c(mem_dc_, cx1 + 10, 346, det, RGB(148, 232, 176), font_mono_);
                }
                if (off.spec_delta > 0.0f) {
                    std::snprintf(det, sizeof(det), "+%.0f%% Especial", off.spec_delta * 100.0f);
                    draw_text_c(mem_dc_, cx1 + 10, 368, det, RGB(188, 168, 255), font_mono_);
                }
                if (off.grants_deflect_dash) {
                    draw_text_c(mem_dc_, cx1 + 10, 390, "Deflect no Dash!", RGB(255, 224, 110), font_mono_);
                }
                if (off.gold_cost > 0) {
                    std::snprintf(det, sizeof(det), "Custo: %dg", off.gold_cost);
                    draw_text_c(mem_dc_, cx1 + 10, 414, det, RGB(255, 206, 84), font_mono_);
                }
                if (picked) {
                    draw_text_c(mem_dc_, cx1 + 12, 472, ">> BOT ESCOLHEU <<", RGB(86, 248, 192), font_mono_);
                }
            }
        }

        // Bottom controls legend
        draw_text_c(
            mem_dc_,
            26,
            706,
            "[1] Observar Bot   [2] Controlar Inimigo (WASD + Mouse + LMB/RMB + Tab)   [3] Controlar Heroi",
            RGB(192, 204, 228),
            font_body_);
        draw_text_c(
            mem_dc_,
            26,
            726,
            "[F] Spawn Inimigo   [G] Rajada de Projeteis   [P] Pausar   [+/-] Velocidade   [T] Greedy/Estocastico   [R] Resetar Run",
            RGB(150, 164, 192),
            font_body_);

        // Right column: Card 1 - Controls & Score
        draw_panel(mem_dc_, 814, 14, 1264, 162, RGB(20, 24, 36), RGB(52, 62, 88));
        draw_text_c(mem_dc_, 828, 22, tel.mode_badge, RGB(255, 218, 116), font_title_);
        char sim_stats[160];
        std::snprintf(
            sim_stats,
            sizeof(sim_stats),
            "Run #%d | Clears:%d | Vel:%.2fx%s | %s",
            tel.run_index,
            tel.full_clears,
            input_.speed_mult,
            input_.paused ? " [PAUSA]" : "",
            input_.stochastic ? "Estoc" : "Greedy");
        draw_text_c(mem_dc_, 828, 52, sim_stats, RGB(224, 232, 248), font_mono_);
        std::snprintf(
            sim_stats,
            sizeof(sim_stats),
            "Dano: %.0f  |  Sofrido: %.0f  |  Esquivas: %d",
            tel.run_dmg_dealt,
            tel.run_dmg_taken,
            tel.run_dodges);
        draw_text_c(mem_dc_, 828, 76, sim_stats, RGB(164, 216, 196), font_mono_);
        draw_text_c(mem_dc_, 828, 102, tel.status_line, RGB(180, 192, 218), font_body_);

        // Resource bars in Card 1 bottom
        char res_buf[128];
        std::snprintf(
            res_buf,
            sizeof(res_buf),
            "Dash:%d/%d  Cast:%d/3  Chamado:%.0f%%  %s",
            ch.dash_charges,
            ch.build.dash_charges_max,
            ch.cast_ammo,
            ch.call_gauge * 100.0f,
            wpn.name);
        draw_text_c(mem_dc_, 828, 130, res_buf, RGB(144, 212, 248), font_mono_);

        // Card 2 - Live Inference OR Training Bridge Telemetry
        draw_panel(mem_dc_, 814, 174, 1264, 434, RGB(20, 24, 36), RGB(52, 62, 88));
        if (tel.is_training_bridge) {
            draw_text_c(mem_dc_, 828, 184, "BRIDGE NAO-BLOQUEANTE (TREINAMENTO PPO)", RGB(178, 146, 255), font_title_);
            char b_buf[160];
            std::snprintf(
                b_buf,
                sizeof(b_buf),
                "Porta TCP: %u   |   Cliente: %s",
                static_cast<unsigned>(tel.bridge_port),
                tel.bridge_connected ? "CONECTADO (gamebot-train)" : "AGUARDANDO CONEXAO");
            draw_text_c(
                mem_dc_,
                828,
                218,
                b_buf,
                tel.bridge_connected ? RGB(88, 242, 176) : RGB(255, 206, 92),
                font_mono_);
            std::snprintf(
                b_buf,
                sizeof(b_buf),
                "Steps via Bridge: %llu   |   Ultima Recompensa: %+.3f",
                static_cast<unsigned long long>(tel.bridge_steps),
                tel.last_reward);
            draw_text_c(mem_dc_, 828, 246, b_buf, RGB(224, 234, 250), font_mono_);
            draw_text_c(
                mem_dc_,
                828,
                278,
                "A janela continua responsiva a 60 FPS mesmo antes de conectar.",
                RGB(168, 182, 208),
                font_body_);
            draw_text_c(
                mem_dc_,
                828,
                300,
                "Use [2] para controlar um inimigo durante o treino!",
                RGB(255, 214, 112),
                font_body_);
        } else {
            draw_text_c(mem_dc_, 828, 184, "TELEMETRIA DA IA (ARVORE DE DECISAO AO VIVO)", RGB(118, 224, 255), font_title_);
            if (tel.has_inference) {
                char inf1[160];
                std::snprintf(
                    inf1,
                    sizeof(inf1),
                    "Acao: %-15s  |  Confianca: %5.1f%%",
                    action_name_pt(tel.last_action),
                    tel.chosen_prob * 100.0f);
                draw_text_c(mem_dc_, 828, 214, inf1, RGB(94, 244, 188), font_mono_);

                draw_progress_bar(
                    mem_dc_,
                    828,
                    238,
                    420,
                    12,
                    tel.chosen_prob,
                    RGB(28, 32, 48),
                    RGB(64, 214, 168),
                    RGB(68, 80, 110));

                std::snprintf(
                    inf1,
                    sizeof(inf1),
                    "Entropia: %.3f nats | Latencia: %u us | %s",
                    tel.entropy,
                    tel.latency_us,
                    reason_name_pt(tel.reason_code));
                draw_text_c(mem_dc_, 828, 258, inf1, RGB(224, 210, 134), font_mono_);

                draw_progress_bar(
                    mem_dc_,
                    828,
                    280,
                    420,
                    10,
                    tel.entropy / 1.8f,
                    RGB(28, 32, 48),
                    RGB(255, 168, 68),
                    RGB(68, 80, 110));

                static const char* kMaskTags[6] = {"NON", "ATK", "SPC", "CST", "DSH", "CAL"};
                for (int m = 0; m < 6; ++m) {
                    const int bx = 828 + m * 70;
                    const bool ok = (tel.last_mask[static_cast<size_t>(m)] == 1);
                    const bool chosen = (tel.last_action == m);
                    draw_panel(
                        mem_dc_,
                        bx,
                        298,
                        bx + 62,
                        322,
                        chosen ? RGB(42, 118, 98) : (ok ? RGB(30, 38, 54) : RGB(36, 22, 28)),
                        chosen ? RGB(96, 255, 206) : (ok ? RGB(74, 96, 132) : RGB(112, 52, 62)));
                    draw_text_c(
                        mem_dc_,
                        bx + 15,
                        303,
                        kMaskTags[m],
                        ok ? RGB(236, 244, 255) : RGB(144, 90, 98),
                        font_mono_);
                }
            } else {
                draw_text_c(mem_dc_, 828, 220, "Aguardando primeira inferencia...", RGB(170, 180, 204), font_body_);
            }
        }

        // Move & Aim Compasses inside Card 2 bottom
        draw_compass(
            mem_dc_,
            915,
            378,
            34,
            tel.continuous_cmd[0],
            tel.continuous_cmd[1],
            "Move (vx,vy)",
            RGB(84, 232, 176),
            font_mono_);
        draw_compass(
            mem_dc_,
            1125,
            378,
            34,
            tel.continuous_cmd[2],
            tel.continuous_cmd[3],
            "Mira (ax,ay)",
            RGB(96, 212, 255),
            font_mono_);

        // Card 3 - Build Boons & Rolling Decision Feed
        draw_panel(mem_dc_, 814, 446, 1264, 744, RGB(20, 24, 36), RGB(52, 62, 88));
        draw_text_c(mem_dc_, 828, 456, "BUILD ATIVA & HISTORICO DE DECISOES", RGB(255, 208, 122), font_title_);
        char mults[128];
        std::snprintf(
            mults,
            sizeof(mults),
            "Atk x%.2f  Spec x%.2f  Cst x%.2f  Vel x%.2f  Crit %.0f%% %s",
            ch.build.atk_mult,
            ch.build.special_mult,
            ch.build.cast_mult,
            ch.build.speed_mult,
            ch.build.crit_chance * 100.0f,
            ch.build.deflect_dash ? "[DEFLECT]" : "");
        draw_text_c(mem_dc_, 828, 484, mults, RGB(180, 230, 198), font_mono_);

        std::string boons_line = "Bencaos: ";
        if (ch.build.boon_tags.empty()) {
            boons_line += "(nenhuma ainda)";
        } else {
            for (size_t i = 0; i < ch.build.boon_tags.size(); ++i) {
                if (i > 0) boons_line += ", ";
                boons_line += ch.build.boon_tags[i];
            }
        }
        if (boons_line.size() > 62) {
            boons_line = boons_line.substr(0, 59) + "...";
        }
        draw_text_c(mem_dc_, 828, 508, boons_line, RGB(202, 214, 238), font_body_);

        draw_line_c(mem_dc_, 828, 534, 1250, 534, RGB(46, 54, 78), 1);
        int ly = 544;
        for (const auto& ev : tel.recent_events) {
            std::string trimmed = (ev.size() > 56) ? (ev.substr(0, 53) + "...") : ev;
            draw_text_c(mem_dc_, 828, ly, trimmed, RGB(188, 200, 224), font_mono_);
            ly += 22;
        }

        // Blit DIB backbuffer to visible window client area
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
        bfh.bfType = 0x4D42; // "BM"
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
        HadesWindow* self = reinterpret_cast<HadesWindow*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTA*>(lp);
            self = reinterpret_cast<HadesWindow*>(cs->lpCreateParams);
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
                const WPARAM key = wp;
                if (key == '1') input_.control_mode = ControlMode::Observe;
                else if (key == '2') input_.control_mode = ControlMode::EnemyControl;
                else if (key == '3') input_.control_mode = ControlMode::HeroControl;
                else if (key == VK_TAB) input_.controlled_enemy += 1;
                else if (key == 'P') input_.paused = !input_.paused;
                else if (key == 'F') input_.request_spawn_enemy = true;
                else if (key == 'G') input_.request_barrage = true;
                else if (key == 'R') input_.request_reset = true;
                else if (key == 'T') input_.request_toggle_stochastic = true;
                else if (key == VK_F12) input_.request_save_bmp = true;
                else if (key == VK_OEM_PLUS || key == VK_ADD) {
                    input_.speed_mult = std::min(4.0f, input_.speed_mult * 2.0f);
                } else if (key == VK_OEM_MINUS || key == VK_SUBTRACT) {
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

} // namespace hades_gui
