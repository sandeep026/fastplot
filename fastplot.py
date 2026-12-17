import io
import math
import cairo
import numpy as np

PALETTE = [
    (0.12, 0.47, 0.71),  # Blue
    (0.85, 0.37, 0.01),  # Orange
    (0.17, 0.63, 0.17),  # Green
    (0.58, 0.40, 0.74),  # Purple
    (0.09, 0.75, 0.81),  # Cyan
]


def _downsample_minmax(x, y, max_buckets=2000):
    n = len(x)
    if n <= max_buckets * 2:
        return x, y
    trim = (n // max_buckets) * max_buckets
    xb = x[:trim].reshape(max_buckets, -1)
    yb = y[:trim].reshape(max_buckets, -1)
    idx_min = np.argmin(yb, axis=1)
    idx_max = np.argmax(yb, axis=1)
    rows = np.arange(max_buckets)
    first = np.minimum(idx_min, idx_max)
    second = np.maximum(idx_min, idx_max)
    out_x = np.column_stack([xb[rows, first], xb[rows, second]]).ravel()
    out_y = np.column_stack([yb[rows, first], yb[rows, second]]).ravel()
    return out_x, out_y


class Plot:
    def __init__(self, xlabel="", ylabel="", title="", logy=False, legend="top-left", xlim=None, ylim=None):
        self.xlabel, self.ylabel, self.title = xlabel, ylabel, title
        self.logy, self.legend = logy, legend
        self.xlim, self.ylim = xlim, ylim
        self.series = []

    def line(self, x, y, label=None, dashed=False, color=None, max_points=4000):
        self.series.append(("line", np.asarray(x), np.asarray(y), label, (dashed, max_points), color))

    def step(self, x, y, label=None, dashed=False, color=None):
        self.series.append(("step", np.asarray(x), np.asarray(y), label, (dashed, None), color))

    def scatter(self, x, y, label=None, color=None, radius=2.5):
        self.series.append(("scatter", np.asarray(x), np.asarray(y), label, (radius, None), color))


class SpyPlot:
    def __init__(self, rows, cols, shape, title="Sparsity"):
        self.rows, self.cols = np.asarray(rows), np.asarray(cols)
        self.shape, self.title = shape, title


class PDFReport:
    def __init__(self, filename="report.pdf", width=760, row_height=310, inline=True):
        self.width, self.row_height, self.inline = width, row_height, inline
        self.surface = cairo.PDFSurface(filename, width, row_height)
        self.ctx = cairo.Context(self.surface)
        self.ctx.set_font_size(11)
        self.items = []
        self._has_pages = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.save()

    def add_plot(self, xlabel="", ylabel="", title="", logy=False, legend="top-left", xlim=None, ylim=None):
        p = Plot(xlabel, ylabel, title, logy, legend, xlim, ylim)
        self.items.append(p)
        return p

    def add_spy(self, rows, cols, shape, title="Sparsity"):
        self.items.append(SpyPlot(rows, cols, shape, title))

    def new_page(self):
        if not self.items:
            return
        if self._has_pages:
            self.ctx.show_page()
        self._has_pages = True

        page_h = len(self.items) * self.row_height
        self.surface.set_size(self.width, page_h)
        self.ctx.set_source_rgb(1, 1, 1)
        self.ctx.paint()

        for row, item in enumerate(self.items):
            if isinstance(item, Plot):
                self._render_plot(item, row * self.row_height)
            else:
                self._render_spy(item, row * self.row_height)

        if self.inline:
            self._display_inline()
        self.items.clear()

    def save(self):
        self.new_page()
        self.surface.finish()

    def _display_inline(self):
        try:
            from IPython.display import Image, display

            buf = io.BytesIO()
            self.surface.write_to_png(buf)
            display(Image(data=buf.getvalue()))
        except ImportError:
            pass

    def _clean_xy(self, x, y, logy):
        mask = np.isfinite(x) & np.isfinite(y)
        if logy:
            mask &= y > 0
        x, y = x[mask], y[mask]
        if logy and len(y):
            y = np.log10(y)
        return x, y

    def _render_plot(self, p, y_top):
        ctx = self.ctx
        x0, y0 = 72, y_top + (28 if p.title else 16)
        pw = self.width - x0 - 24
        ph = self.row_height - (y0 - y_top) - (44 if p.xlabel else 28)

        cleaned = []
        for s in p.series:
            cx, cy = self._clean_xy(s[1], s[2], p.logy)
            cleaned.append((s[0], cx, cy, s[3], s[4], s[5]))

        valid_x = [c[1] for c in cleaned if len(c[1]) > 0]
        valid_y = [c[2] for c in cleaned if len(c[2]) > 0]
        if not valid_x:
            return

        xs, ys = np.concatenate(valid_x), np.concatenate(valid_y)
        xmin, xmax = p.xlim if p.xlim else (float(xs.min()), float(xs.max()))
        if p.ylim:
            ymin, ymax = (math.log10(p.ylim[0]), math.log10(p.ylim[1])) if p.logy else p.ylim
        else:
            ymin, ymax = float(ys.min()), float(ys.max())

        dx, dy = (xmax - xmin) or 1.0, (ymax - ymin) or 1.0
        if not p.xlim:
            xmin, xmax = xmin - 0.03 * dx, xmax + 0.03 * dx
        if not p.ylim:
            ymin, ymax = ymin - 0.05 * dy, ymax + 0.05 * dy

        map_x = lambda v: x0 + (v - xmin) / (xmax - xmin) * pw
        map_y = lambda v: (y0 + ph) - (v - ymin) / (ymax - ymin) * ph

        xticks = np.linspace(xmin, xmax, 6) if p.xlim else np.linspace(xmin + 0.03 * dx, xmax - 0.03 * dx, 6)
        yticks = (
            np.arange(math.ceil(ymin), math.floor(ymax) + 1)
            if p.logy
            else (
                np.linspace(ymin, ymax, 5)
                if p.ylim
                else np.linspace(ymin + 0.05 * dy, ymax - 0.05 * dy, 5)
            )
        )

        ctx.set_line_width(0.8)
        for tx in xticks:
            px = map_x(tx)
            ctx.set_source_rgb(0.9, 0.9, 0.9)
            ctx.move_to(px, y0)
            ctx.line_to(px, y0 + ph)
            ctx.stroke()
            ctx.set_source_rgb(0.15, 0.15, 0.15)
            ctx.move_to(px, y0 + ph)
            ctx.line_to(px, y0 + ph - 5)
            ctx.stroke()
            lbl = f"{tx:.3g}"
            ctx.move_to(px - ctx.text_extents(lbl).width / 2, y0 + ph + 15)
            ctx.show_text(lbl)

        for ty in yticks:
            py = map_y(ty)
            ctx.set_source_rgb(0.9, 0.9, 0.9)
            ctx.move_to(x0, py)
            ctx.line_to(x0 + pw, py)
            ctx.stroke()
            ctx.set_source_rgb(0.15, 0.15, 0.15)
            ctx.move_to(x0, py)
            ctx.line_to(x0 + 5, py)
            ctx.stroke()
            lbl = f"1e{int(ty)}" if p.logy else f"{ty:.3g}"
            ctx.move_to(x0 - ctx.text_extents(lbl).width - 6, py + 4)
            ctx.show_text(lbl)

        ctx.save()
        ctx.rectangle(x0, y0, pw, ph)
        ctx.clip()

        for i, (kind, sx, sy, _, (param, max_pts), color) in enumerate(cleaned):
            if len(sx) == 0:
                continue
            if kind == "line" and max_pts:
                sx, sy = _downsample_minmax(sx, sy, max_pts // 2)
            elif kind == "step":
                sx, sy = np.repeat(sx, 2)[1:], np.repeat(sy, 2)[:-1]

            px, py = map_x(sx), map_y(sy)
            ctx.set_source_rgb(*(color or PALETTE[i % len(PALETTE)]))

            if kind in ("line", "step"):
                ctx.set_line_width(1.6)
                ctx.set_dash([6.0, 4.0] if param else [])
                ctx.move_to(px[0], py[0])
                for xi, yi in zip(px[1:], py[1:]):
                    ctx.line_to(xi, yi)
                ctx.stroke()
            elif kind == "scatter":
                for xi, yi in zip(px, py):
                    ctx.arc(xi, yi, param, 0, 6.2832)
                    ctx.fill()

        ctx.restore()
        ctx.set_dash([])

        ctx.set_source_rgb(0.15, 0.15, 0.15)
        ctx.set_line_width(1.0)
        ctx.rectangle(x0, y0, pw, ph)
        ctx.stroke()

        if p.title:
            ctx.move_to(x0 + (pw - ctx.text_extents(p.title).width) / 2, y0 - 8)
            ctx.show_text(p.title)
        if p.xlabel:
            ctx.move_to(x0 + (pw - ctx.text_extents(p.xlabel).width) / 2, y0 + ph + 34)
            ctx.show_text(p.xlabel)
        if p.ylabel:
            ctx.save()
            ctx.translate(18, y0 + ph / 2)
            ctx.rotate(-math.pi / 2)
            ctx.move_to(-ctx.text_extents(p.ylabel).width / 2, 0)
            ctx.show_text(p.ylabel)
            ctx.restore()

        labeled = [(i, s) for i, s in enumerate(cleaned) if s[3]]
        if labeled and p.legend:
            lx = x0 + 14 if "left" in p.legend else x0 + pw - 125
            ly = y0 + 18 if "top" in p.legend else y0 + ph - len(labeled) * 18 - 6
            for i, (kind, _, _, label, (param, _), color) in labeled:
                ctx.set_source_rgb(*(color or PALETTE[i % len(PALETTE)]))
                if kind == "scatter":
                    ctx.arc(lx + 10, ly - 4, 2.8, 0, 6.2832)
                    ctx.fill()
                else:
                    ctx.set_line_width(1.6)
                    ctx.set_dash([5.0, 3.0] if param else [])
                    ctx.move_to(lx, ly - 4)
                    ctx.line_to(lx + 20, ly - 4)
                    ctx.stroke()
                    ctx.set_dash([])
                ctx.set_source_rgb(0.1, 0.1, 0.1)
                ctx.move_to(lx + 26, ly)
                ctx.show_text(label)
                ly += 18

    def _render_spy(self, s, y_top):
        ctx = self.ctx
        nrows, ncols = s.shape
        side = self.row_height - 52
        x0, y0 = (self.width - side) / 2, y_top + 40

        header = f"{s.title} ({nrows} x {ncols}, nnz={len(s.rows)})"
        ctx.set_source_rgb(0.1, 0.1, 0.1)
        ctx.move_to(x0 + (side - ctx.text_extents(header).width) / 2, y_top + 18)
        ctx.show_text(header)

        for tx in np.linspace(0, ncols, 5):
            px = x0 + (tx / ncols) * side
            lbl = f"{int(tx)}"
            ctx.move_to(px - ctx.text_extents(lbl).width / 2, y0 - 5)
            ctx.show_text(lbl)

        for ty in np.linspace(0, nrows, 5):
            py = y0 + (ty / nrows) * side
            lbl = f"{int(ty)}"
            ctx.move_to(x0 - ctx.text_extents(lbl).width - 6, py + 4)
            ctx.show_text(lbl)

        px = x0 + (s.cols / ncols) * side
        py = y0 + (s.rows / nrows) * side
        ctx.set_source_rgb(0.15, 0.25, 0.45)
        for xi, yi in zip(px, py):
            ctx.rectangle(xi, yi, 1.5, 1.5)
            ctx.fill()

        ctx.set_source_rgb(0.15, 0.15, 0.15)
        ctx.rectangle(x0, y0, side, side)
        ctx.stroke()
