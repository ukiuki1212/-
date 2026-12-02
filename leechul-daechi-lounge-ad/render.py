"""
이철헤어커커 대치라운지점 수험생 할인 모션 광고 렌더러.

원칙: 포스터 원본 픽셀은 절대 다시 그리지 않는다.
포스터는 카메라 변환(스케일/이동)만 받고, 모든 효과는 포스터 바깥이나
글자 보호 마스크를 피해서 합성한다.

usage: python3 render.py <poster.jpg> <out.mp4> <width> <height> [--preview t1,t2,...]
"""
import sys
import math
import subprocess
import numpy as np
import cv2

FPS = 24
DUR = 15.0
RNG = np.random.default_rng(7)

# ---------------------------------------------------------------- 포스터 좌표 (원본 1206x1677 기준)
PW, PH = 1206, 1677
# 글자 보호 영역 (x0, y0, x1, y1) — 효과가 이 위를 덮지 않는다
PROTECT = [
    (280, 95, 925, 165),     # LEE CHUL HAIR KERKER
    (495, 190, 710, 240),    # 대치라운지점
    (120, 278, 1085, 405),   # 수험생들 할인받자!
    (165, 420, 1050, 597),   # 펌.염색.탈색
    (640, 612, 1085, 700),   # ※수험표 지참 필수!
    (200, 1120, 1025, 1525), # 50%
    (305, 1528, 895, 1605),  # 동반 1인도 50% 할인
    (300, 1625, 905, 1677),  # 부분펌·뿌리염색 제외 | 기간
]
C50 = (612, 1300)  # 50% 중심

GOLD = np.array([0.35, 0.78, 1.0], np.float32)       # BGR
GOLD_W = np.array([0.75, 0.93, 1.0], np.float32)
PINK = np.array([0.45, 0.16, 0.95], np.float32)       # 포스터 마젠타 계열
MINT = np.array([0.80, 0.95, 0.55], np.float32)


def ease(x):  # easeInOutCubic
    x = min(max(x, 0.0), 1.0)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_in(x):
    x = min(max(x, 0.0), 1.0)
    return x ** 3


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def window(t, a, b, fade=0.25):
    """a~b 구간 1, 앞뒤 fade."""
    if t < a - fade or t > b + fade:
        return 0.0
    if t < a:
        return smooth((t - (a - fade)) / fade)
    if t > b:
        return 1 - smooth((t - b) / fade)
    return 1.0


class Renderer:
    def __init__(self, poster_path, W, H):
        self.W, self.H = W, H
        p = cv2.imread(poster_path).astype(np.float32) / 255.0
        assert p.shape[:2] == (PH, PW), p.shape
        self.poster = p
        # 50% 글리프 마스크 (마젠타 픽셀)
        b, g, r = [p[..., i] for i in range(3)]
        glyph = ((r > 0.59) & (g < 0.47) & (r - g > 0.35) & (b > 0.23)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(glyph)
        keep = np.zeros_like(glyph)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] > 3000:
                keep[lab == i] = 1
        self.glyph = cv2.GaussianBlur(cv2.dilate(keep, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2)
        self.glyph_halo = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 28)
        prot = np.zeros((PH, PW), np.float32)
        for x0, y0, x1, y1 in PROTECT:
            prot[y0:y1, x0:x1] = 1
        self.protect = cv2.GaussianBlur(prot, (0, 0), 10)
        self.ones = np.ones((PH, PW), np.float32)

        # 카메라 키프레임 (t, cx, cy, zoom 배율: 화면 px / 포스터 px)
        zf = min(W * 0.86 / PW, H * 0.82 / PH)
        self.zf = zf
        zt = W / 1000.0                          # 타이틀 클로즈업: 헤드라인 폭이 화면에 꼭 맞게
        z50 = W * 0.95 / 800.0                   # 50% 클로즈업: 숫자가 화면 폭 95%
        z_mid = max(zf * 1.15, W / 1150.0)
        # 50% 클로즈업 시 수험표 배지(y<=700)가 잘려 보이지 않도록 화면 위쪽 경계를 600 이하로 내리지 않음
        cy50 = max(C50[1], 715 + H / 2 / z50)
        self.keys = [
            (0.0, 603, 838, zf * 0.34),
            (1.4, 603, 838, zf * 0.40),
            (2.6, 603, 470, zt),
            (5.4, 603, min(660, 260 + H / 2 / zt), zt),  # 가로형에서 헤드라인 잘림 방지
            (6.6, C50[0], cy50, z50),
            (8.0, C50[0], cy50 + 10, z50 * 1.03),
            (10.1, 603, 838, zf),
            (15.0, 603, 838, zf * 0.965),
        ]
        self.ease_kind = [None, 'in', 'io', 'io', 'io', 'io', 'io', 'lin']

        self.build_background()
        self.build_particles()

    def clamp_cy(self, cy, z):
        half = self.H / 2 / z
        if 2 * half >= PH:
            return PH / 2
        return min(max(cy, half), PH - half)

    # ------------------------------------------------------------ camera
    def camera(self, t):
        k = self.keys
        for i in range(1, len(k)):
            if t <= k[i][0]:
                a, b = k[i - 1], k[i]
                x = (t - a[0]) / (b[0] - a[0])
                kind = self.ease_kind[i]
                e = ease_in(x) if kind == 'in' else (x if kind == 'lin' else ease(x))
                # zoom은 로그 공간에서 보간 → 자연스러운 돌진감
                z = math.exp(math.log(a[3]) + (math.log(b[3]) - math.log(a[3])) * e)
                cx = a[1] + (b[1] - a[1]) * e
                cy = a[2] + (b[2] - a[2]) * e
                break
        else:
            _, cx, cy, z = k[-1]
        # 펌.염색.탈색 펀치 줌 (3.5s, 6프레임)
        if 3.45 <= t < 3.75:
            u = (t - 3.45) / 0.3
            z *= 1 + 0.05 * math.sin(math.pi * u) * (1 - u)
        # 미세 핸드헬드 드리프트 (최종 정지 구간 제외)
        drift = 1 - window(t, 10.1, 15, 0.4)
        cx += drift * 3 * math.sin(t * 1.3)
        cy += drift * 3 * math.cos(t * 1.1)
        return cx, cy, z

    def to_screen(self, z, cx, cy, px, py):
        return (px - cx) * z + self.W / 2, (py - cy) * z + self.H / 2

    # ------------------------------------------------------------ background
    def build_background(self):
        W, H = self.W, self.H
        S = 1.3
        BW, BH = int(W * S), int(H * S)
        yy, xx = np.mgrid[0:BH, 0:BW].astype(np.float32)
        base = np.zeros((BH, BW, 3), np.float32)
        # 깊은 자주-검정 그라데이션
        top = np.array([0.045, 0.02, 0.05], np.float32)
        bot = np.array([0.02, 0.015, 0.02], np.float32)
        f = (yy / BH)[..., None]
        base += top * (1 - f) + bot * f
        # 중앙 스포트라이트
        d = np.sqrt(((xx - BW / 2) / (BW * 0.55)) ** 2 + ((yy - BH * 0.48) / (BH * 0.5)) ** 2)
        base += (np.clip(1 - d, 0, 1) ** 2)[..., None] * np.array([0.05, 0.05, 0.07], np.float32)
        # 바닥 반사광
        floor_y = BH * 0.80
        fl = np.clip((yy - floor_y) / (BH - floor_y), 0, 1)
        pool = np.exp(-((xx - BW / 2) / (BW * 0.35)) ** 2) * np.exp(-((yy - floor_y) / (BH * 0.05)) ** 2)
        base += pool[..., None] * np.array([0.10, 0.14, 0.18], np.float32) * 0.6
        base += (fl * 0.02)[..., None]
        # 살롱 거울 스테이션 실루엣(세로 아치) + 따뜻한 보케
        bok = np.zeros((BH, BW, 3), np.float32)
        for _ in range(70):
            x = RNG.uniform(0, BW)
            y = RNG.uniform(BH * 0.12, BH * 0.85)
            rad = RNG.uniform(6, 26) * W / 1080
            col = GOLD * RNG.uniform(0.2, 0.6) if RNG.random() < 0.7 else PINK * RNG.uniform(0.2, 0.5)
            cv2.circle(bok, (int(x), int(y)), int(rad), col.tolist(), -1, cv2.LINE_AA)
        bok = cv2.GaussianBlur(bok, (0, 0), 6 * W / 1080)
        for i, xr in enumerate([0.08, 0.27, 0.73, 0.92]):
            x0 = int(BW * xr - BW * 0.06)
            x1 = int(BW * xr + BW * 0.06)
            y0, y1 = int(BH * 0.28), int(BH * 0.78)
            cv2.rectangle(base, (x0, y0), (x1, y1), (0.06, 0.05, 0.06), -1)
            cv2.rectangle(base, (x0, y0), (x1, y1), (0.12, 0.13, 0.16), max(2, W // 400), cv2.LINE_AA)
        base = cv2.GaussianBlur(base, (0, 0), 3 * W / 1080)
        self.bg = base + bok * 0.55
        # 천장 마젠타 네온 라인 3개 (순차 점등)
        self.neons = []
        for i, (yr, x0r, x1r) in enumerate([(0.06, 0.05, 0.95), (0.11, 0.12, 0.88), (0.155, 0.2, 0.8)]):
            n = np.zeros((BH, BW, 3), np.float32)
            y = int(BH * yr)
            cv2.line(n, (int(BW * x0r), y), (int(BW * x1r), y), (1, 1, 1), max(3, W // 300), cv2.LINE_AA)
            core = n.copy()
            glow = cv2.GaussianBlur(n, (0, 0), 18 * W / 1080)
            n = core[..., :1] * np.array([0.9, 0.7, 1.0], np.float32) + glow[..., :1] * PINK * 3.0
            self.neons.append(n)
        self.BW, self.BH = BW, BH

    def background(self, t, z):
        # 카메라 줌에 따라 약한 패럴랙스
        par = (math.log(z / self.zf) + 2) / 4  # 0~1
        s = 1.0 + 0.22 * min(max(par, 0), 1)
        M = np.array([[s, 0, self.W / 2 - s * self.BW / 2],
                      [0, s, self.H / 2 - s * self.BH / 2]], np.float32)
        img = self.bg.copy()
        for i, n in enumerate(self.neons):
            on = smooth((t - (0.45 + 0.35 * i)) / 0.12)
            flick = 1.0 if t > 0.75 + 0.35 * i else (0.5 + 0.5 * (math.sin(t * 90 + i) > 0))
            img += n * on * flick * 0.8
        return cv2.warpAffine(img, M, (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # ------------------------------------------------------------ poster warp
    def warp(self, img, cx, cy, z, interp=None):
        W, H = self.W, self.H
        if z < 0.999:
            # 축소 시 INTER_AREA로 미리 축소 → 글자 앨리어싱 방지
            sw, sh = max(1, round(PW * z)), max(1, round(PH * z))
            small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
            zx, zy = sw / PW, sh / PH
            M = np.array([[1, 0, W / 2 - cx * zx], [0, 1, H / 2 - cy * zy]], np.float32)
            return cv2.warpAffine(small, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        M = np.array([[z, 0, W / 2 - cx * z], [0, z, H / 2 - cy * z]], np.float32)
        return cv2.warpAffine(img, M, (W, H), flags=interp or cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # ------------------------------------------------------------ particles
    def build_particles(self):
        W, H = self.W, self.H
        n = 260
        self.dust = dict(x=RNG.uniform(0, W, n), y=RNG.uniform(0, H, n), vy=RNG.uniform(-40, -12, n) * H / 1920,
                         vx=RNG.uniform(-8, 8, n), r=RNG.uniform(1.0, 3.2, n) * W / 1080,
                         ph=RNG.uniform(0, 6.28, n), sp=RNG.uniform(2, 6, n), a=RNG.uniform(0.3, 1.0, n))
        # 폭죽: (시작 t, 화면상 위치 비율 x, y, 색, 크기)
        fw = []
        fw += [(3.45, 0.12, 0.10, GOLD, 1.0), (3.6, 0.88, 0.12, GOLD, 1.0)]
        fw += [(8.0, 0.14, 0.86, PINK, 1.0), (8.1, 0.86, 0.88, GOLD, 1.1), (8.35, 0.5, 0.06, GOLD, 0.8)]
        # 최종 구간: 포스터 위·아래 여백에서
        for i, t0 in enumerate(np.arange(9.6, 14.6, 0.75)):
            top = i % 2 == 0
            fw.append((float(t0), float(RNG.uniform(0.15, 0.85)), 0.06 if top else 0.95,
                       GOLD if i % 3 else PINK, 0.65))
        self.fireworks = []
        for t0, xr, yr, col, size in fw:
            m = 110
            ang = RNG.uniform(0, 2 * np.pi, m)
            spd = RNG.uniform(0.5, 1.0, m) * 520 * size * W / 1080
            self.fireworks.append(dict(t0=t0, x=xr * W, y=yr * H, vx=np.cos(ang) * spd, vy=np.sin(ang) * spd,
                                       col=col, life=RNG.uniform(0.9, 1.5, m)))
        # 컨페티
        m = 140
        self.conf = dict(x=RNG.uniform(0, W, m), y0=RNG.uniform(-H * 1.2, 0, m), vy=RNG.uniform(160, 330, m) * H / 1920,
                         sw=RNG.uniform(20, 60, m) * W / 1080, sf=RNG.uniform(0.6, 1.6, m),
                         rot=RNG.uniform(0, 6.28, m), rs=RNG.uniform(-5, 5, m), flip=RNG.uniform(3, 9, m),
                         sz=RNG.uniform(7, 15, m) * W / 1080,
                         col=[[GOLD, GOLD_W, PINK, MINT, GOLD][RNG.integers(0, 5)] for _ in range(m)])

    def draw_dust(self, layer, t, amt):
        d = self.dust
        x = (d['x'] + d['vx'] * t) % self.W
        y = (d['y'] + d['vy'] * t) % self.H
        tw = 0.5 + 0.5 * np.sin(d['ph'] + d['sp'] * t)
        for i in range(len(x)):
            a = d['a'][i] * tw[i] * amt
            if a < 0.03:
                continue
            cv2.circle(layer, (int(x[i] * 4), int(y[i] * 4)), int(d['r'][i] * 4), (GOLD_W * a).tolist(), -1,
                       cv2.LINE_AA, shift=2)

    def draw_fireworks(self, layer, t, over=None, alpha=None):
        g = 260 * self.H / 1920
        for f in self.fireworks:
            dt = t - f['t0']
            if dt < 0 or dt > 1.8:
                continue
            drag = 2.2
            def pos(tt):
                k = (1 - np.exp(-drag * tt)) / drag
                return f['x'] + f['vx'] * k, f['y'] + f['vy'] * k + 0.5 * g * tt * tt
            x1, y1 = pos(dt)
            x0, y0 = pos(max(dt - 0.12, 0))
            fade = np.clip(1 - dt / f['life'], 0, 1) ** 1.5
            if dt < 0.08:  # 섬광
                cv2.circle(layer, (int(f['x']), int(f['y'])), int(16 * self.W / 1080), (GOLD_W * 1.2).tolist(), -1, cv2.LINE_AA)
            for i in range(len(x1)):
                a = fade[i]
                if a < 0.02:
                    continue
                spark = 1.0 if (dt < 0.6 or ((i * 7 + int(t * 24)) % 3)) else 0.3
                col = (f['col'] * 0.7 + 0.3) * a * spark * 1.4
                p0, p1 = (int(x0[i]), int(y0[i])), (int(x1[i]), int(y1[i]))
                cv2.line(layer, p0, p1, col.tolist(), max(1, int(2 * self.W / 1080)), cv2.LINE_AA)
                if over is not None:
                    oc = np.minimum(f['col'] * 0.85, 1.0)
                    cv2.line(over, p0, p1, oc.tolist(), max(2, int(3 * self.W / 1080)), cv2.LINE_AA)
                    cv2.line(alpha, p0, p1, float(a * spark), max(2, int(3 * self.W / 1080)), cv2.LINE_AA)

    def draw_confetti(self, layer, alpha, t, amt):
        if amt <= 0:
            return
        c = self.conf
        tt = t - 3.45
        if tt < 0:
            return
        for i in range(len(c['x'])):
            y = c['y0'][i] + c['vy'][i] * tt
            if y < -30 or y > self.H + 30:
                continue
            x = c['x'][i] + c['sw'][i] * math.sin(c['sf'][i] * tt + i)
            ang = c['rot'][i] + c['rs'][i] * tt
            w = c['sz'][i] * abs(math.cos(c['flip'][i] * tt + i)) + 1.5
            h = c['sz'][i] * 0.45
            box = cv2.boxPoints(((x, y), (w * 2, h * 2), math.degrees(ang)))
            shade = 0.55 + 0.45 * abs(math.cos(c['flip'][i] * tt + i))
            col = np.minimum(c['col'][i] * shade, 1.0)
            cv2.fillPoly(layer, [np.int32(box)], col.tolist(), cv2.LINE_AA)
            cv2.fillPoly(alpha, [np.int32(box)], amt, cv2.LINE_AA)

    def draw_ring(self, glow, t, t0, t1, z, cx, cy, pad):
        """포스터 바깥 테두리를 따라 도는 금빛 광선."""
        if not (t0 <= t <= t1 + 0.3):
            return
        u = ease((t - t0) / (t1 - t0))
        fade = 1 - smooth((t - t1) / 0.3) if t > t1 else 1.0
        x0, y0 = -pad, -pad
        x1, y1 = PW + pad, PH + pad
        per = 2 * ((x1 - x0) + (y1 - y0))

        def pt(s):
            s = (s % 1.0) * per
            for (ax, ay, bx, by) in [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]:
                L = abs(bx - ax) + abs(by - ay)
                if s <= L:
                    r = s / L
                    return self.to_screen(z, cx, cy, ax + (bx - ax) * r, ay + (by - ay) * r)
                s -= L
            return self.to_screen(z, cx, cy, x0, y0)
        head = 0.12 + u * 1.0
        tail = 0.45
        steps = 70
        prev = pt(head - tail)
        for k in range(1, steps + 1):
            s = head - tail + tail * k / steps
            cur = pt(s)
            a = (k / steps) ** 2 * fade
            cv2.line(glow, (int(prev[0]), int(prev[1])), (int(cur[0]), int(cur[1])), (GOLD_W * 2.2 * a).tolist(),
                     max(2, int(5 * self.W / 1080)), cv2.LINE_AA)
            prev = cur
        cv2.circle(glow, (int(prev[0]), int(prev[1])), int(10 * self.W / 1080), (GOLD_W * 3 * fade).tolist(), -1, cv2.LINE_AA)

    def draw_neon(self, layer, t, z, cx, cy):
        """50% 숫자 외곽선을 따라 흐르는 핑크 네온 (6.5~8.0s). 숫자 바깥쪽 6px에서만 그린다."""
        t0, t1 = 6.5, 7.8
        if not (t0 <= t <= t1 + 0.6):
            return 0.0
        u = ease((t - t0) / (t1 - t0))
        fade = 1 - smooth((t - t1) / 0.6) if t > t1 else 1.0
        if not hasattr(self, '_contours'):
            m = (self.glyph > 0.5).astype(np.uint8)
            m = cv2.dilate(m, np.ones((15, 15), np.uint8))
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            self._contours = [c[:, 0, :].astype(np.float32) for c in cs if len(c) > 200]
        w = max(4, int(8 * z))
        for ci, c in enumerate(self._contours):
            n = len(c)
            head = (u * 1.15 + 0.13 * ci) * n
            tail = 0.6 * n
            idx = np.arange(int(head - tail), int(head)) % n
            pts = c[idx]
            sx = (pts[:, 0] - cx) * z + self.W / 2
            sy = (pts[:, 1] - cy) * z + self.H / 2
            seg = len(idx)
            step = max(1, seg // 160)
            for k in range(step, seg, step):
                a = (k / seg) ** 1.4 * fade
                cv2.line(layer, (int(sx[k - step]), int(sy[k - step])), (int(sx[k]), int(sy[k])),
                         (PINK * 3.0 * a + 0.55 * a).tolist(), w, cv2.LINE_AA)
            if seg:
                cv2.circle(layer, (int(sx[-1]), int(sy[-1])), int(w * 1.6), (np.array([1, 1, 1.0]) * 1.5 * fade).tolist(), -1, cv2.LINE_AA)
        return fade

    def draw_sparkles(self, layer, t, z, cx, cy):
        """※수험표 지참 필수! 주변 4점 별 (4.5~5.6s)."""
        spots = [(640, 600, 0.0), (1088, 640, 0.15), (700, 712, 0.3), (1060, 708, 0.45), (870, 596, 0.6),
                 (160, 430, 0.2), (1060, 420, 0.5)]
        for px, py, d in spots:
            u = (t - 4.5 - d) / 0.55
            if not 0 <= u <= 1:
                continue
            s = math.sin(math.pi * u)
            x, y = self.to_screen(z, cx, cy, px, py)
            L = 28 * s * z
            w = max(1, int(3 * z))
            col = (GOLD_W * 2.5 * s).tolist()
            cv2.line(layer, (int(x - L), int(y)), (int(x + L), int(y)), col, w, cv2.LINE_AA)
            cv2.line(layer, (int(x), int(y - L)), (int(x), int(y + L)), col, w, cv2.LINE_AA)
            cv2.circle(layer, (int(x), int(y)), max(2, int(5 * z * s)), col, -1, cv2.LINE_AA)

    # ------------------------------------------------------------ frame
    def frame(self, t):
        W, H = self.W, self.H
        cx, cy, z = self.camera(t)
        img = self.background(t, z)

        # 배경 골드 더스트(포스터 뒤)
        back = np.zeros((H, W, 3), np.float32)
        self.draw_dust(back, t * 0.7 + 3, 0.35)
        img += cv2.GaussianBlur(back, (0, 0), 2.5)

        # 포스터 점등 (2.15~2.45s), 그 전엔 실루엣
        light = 0.06 + 0.94 * smooth((t - 2.15) / 0.3)
        if 2.15 < t < 2.45:
            light *= 0.85 + 0.15 * (math.sin(t * 140) > -0.3)

        # 라이트박스 헤일로 (포스터 뒤)
        pad = 90
        halo_src = np.zeros((PH + 2 * pad, PW + 2 * pad), np.float32) if not hasattr(self, '_halo') else None
        if halo_src is not None:
            halo_src[pad:-pad, pad:-pad] = 1
            self._halo = cv2.GaussianBlur(halo_src, (0, 0), 38)
        Mh_z = z
        Mh = np.array([[Mh_z, 0, W / 2 - (cx + pad) * Mh_z], [0, Mh_z, H / 2 - (cy + pad) * Mh_z]], np.float32)
        halo = cv2.warpAffine(self._halo, Mh, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        img += halo[..., None] * np.array([0.30, 0.36, 0.42], np.float32) * light

        # ★ 원본 포스터 ★ (픽셀 내용 불변, 카메라 변환 + 점등 밝기만)
        P = self.warp(self.poster, cx, cy, z)
        A = self.warp(self.ones, cx, cy, z, cv2.INTER_LINEAR)
        prot = self.warp(self.protect, cx, cy, z, cv2.INTER_LINEAR)
        A3 = A[..., None]
        img = img * (1 - A3) + P * light * A3
        # 라이트박스 프레임 (얇은 금속 테두리)
        (sx0, sy0) = self.to_screen(z, cx, cy, 0, 0)
        (sx1, sy1) = self.to_screen(z, cx, cy, PW, PH)
        bw = max(2, int(6 * z))
        cv2.rectangle(img, (int(sx0) - bw, int(sy0) - bw), (int(sx1) + bw, int(sy1) + bw),
                      (0.16 * light + 0.05, 0.17 * light + 0.05, 0.19 * light + 0.05), bw, cv2.LINE_AA)

        # 효과 레이어 (가산 합성) — 보호 마스크 적용
        final_w = window(t, 10.1, 16, 0.6)
        # 보호 강도: 글자 위 0.92, 최종 구간엔 포스터 전체 차단
        block = np.maximum(prot * 0.92, A * final_w)

        # 타이틀 라이트 스윕 (2.6~3.3s) — 포스터 지면(글자 제외)에만
        if 2.55 < t < 3.4:
            u = (t - 2.55) / 0.85
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            band_x = -0.3 * W + u * 1.6 * W
            dist = (xx + (yy - H * 0.3) * 0.45) - band_x
            band = np.exp(-(dist / (0.09 * W)) ** 2) * 0.35
            img += (band * A * (1 - prot))[..., None] * np.array([0.75, 0.9, 1.0], np.float32)

        fx = np.zeros((H, W, 3), np.float32)
        ov = np.zeros((H, W, 3), np.float32)
        oa = np.zeros((H, W), np.float32)
        self.draw_fireworks(fx, t, ov, oa)
        conf_amt = window(t, 3.5, 15, 0.3)
        self.draw_confetti(ov, oa, t, conf_amt)
        k = (oa * (1 - block) * (1 - 0.6 * A))[..., None]
        img = img * (1 - k) + ov * k
        self.draw_dust(fx, t, 0.55 + 0.45 * window(t, 0, 2.6, 0.5))
        self.draw_sparkles(fx, t, z, cx, cy)

        glow = np.zeros((H, W, 3), np.float32)
        self.draw_ring(glow, t, 1.75, 2.55, z, cx, cy, pad=22)
        self.draw_ring(glow, t, 9.15, 10.25, z, cx, cy, pad=22)
        fx += glow
        bloom = cv2.resize(cv2.GaussianBlur(cv2.resize(fx, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 3),
                           (W, H), interpolation=cv2.INTER_LINEAR)
        img += (fx + bloom * 1.6) * (1 - block)[..., None]

        # 핑크 네온: 50% 숫자 '뒤'로 지나가도록 글리프 마스크로 가림
        neon = np.zeros((H, W, 3), np.float32)
        nf = self.draw_neon(neon, t, z, cx, cy)
        if nf > 0 or 7.4 < t < 8.6:
            g = self.warp(self.glyph, cx, cy, z, cv2.INTER_LINEAR)
            other = np.clip(prot - g * 0, 0, 1)
            # 50% 이외 글자(동반 1인도 등)도 보호
            neon_bloom = cv2.resize(cv2.GaussianBlur(cv2.resize(neon, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 4),
                                    (W, H), interpolation=cv2.INTER_LINEAR)
            m = (1 - g)
            # 동반 1인도 문구 영역 보호
            x0, y0 = self.to_screen(z, cx, cy, 305, 1528)
            x1, y1 = self.to_screen(z, cx, cy, 895, 1677)
            m2 = np.ones((H, W), np.float32)
            cv2.rectangle(m2, (int(x0), int(y0)), (int(x1), int(y1)), 0, -1)
            m2 = cv2.GaussianBlur(m2, (0, 0), 6)
            img += (neon + neon_bloom * 2.2) * (m * m2)[..., None]
            # 숫자 외곽 핑크 글로우 펄스 (7.5~8.4s) — 숫자 내부는 건드리지 않음
            pulse = math.sin(math.pi * min(max((t - 7.5) / 0.9, 0), 1))
            if pulse > 0:
                hal = self.warp(self.glyph_halo, cx, cy, z, cv2.INTER_LINEAR)
                img += (hal * (1 - g) * m2 * pulse * 0.9)[..., None] * PINK

        # 비네트 (가장자리만)
        if not hasattr(self, '_vig'):
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
            self._vig = (1 - 0.35 * np.clip(d - 0.75, 0, 1) ** 1.5)[..., None]
        img = img * (self._vig * (1 - A3) + A3)  # 포스터 위에는 비네트 미적용

        # 페이드 인
        img *= smooth(t / 0.35)
        return np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)


def main():
    poster, out, W, H = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    r = Renderer(poster, W, H)
    if len(sys.argv) > 5 and sys.argv[5] == '--preview':
        for ts in sys.argv[6].split(','):
            cv2.imwrite(f'{out}_{float(ts):05.2f}.jpg', r.frame(float(ts)))
        return
    n = int(DUR * FPS)
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS),
           '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
           '-profile:v', 'high', '-movflags', '+faststart', out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(r.frame(i / FPS).tobytes())
        if i % 48 == 0:
            print(f'{out}: {i}/{n}', flush=True)
    proc.stdin.close()
    proc.wait()


if __name__ == '__main__':
    main()
