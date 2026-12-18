"""GBLUP-TFM workflow. Matrix entries and the loss curve are schematic."""

import re
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch, Arc
from matplotlib.collections import LineCollection


def draw(base):
    W, H = 1600, 1170
    width_mm = 178
    S = width_mm * 72 / 25.4 / W
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "GBLUP-TFM",
            "axes.linewidth": 0.6,
            "axes.unicode_minus": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "path.simplify": False,
            "pdf.compression": 6,
            "image.composite_image": False,
        }
    )
    fig = plt.figure(figsize=(width_mm / 25.4, H / W * width_mm / 25.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_axis_off()

    INK = "#152433"
    BODY = "#24384A"
    RULE = "#AABAC4"
    BLUE = "#175C9A"
    TEAL = "#087765"
    GOLD = "#B65905"
    TRAIN = "#DCE8F1"
    TEST = "#F4BB67"
    BL = ["#EFF6FD", "#D8E9F8", "#B0D3F0", "#7FB5E4", "#4D94CD", "#286FB3", "#164F8E"]
    GR = ["#F0FAF8", "#D3F0E8", "#9DDDD0", "#67C7B5", "#39AA97", "#128775", "#056557"]
    PUR = ["#FAF5FF", "#E5DDF5", "#C8BAE4", "#A68AC9", "#8261B3", "#634991"]
    labels = []

    def txt(x, y, t, fs=24, c=INK, b=False, ha="center", style="normal", fam=None):
        kw = {"fontfamily": fam} if fam else {}
        a = ax.text(
            x,
            y,
            t,
            ha=ha,
            va="center",
            color=c,
            fontsize=fs * S,
            fontweight="bold" if b else "normal",
            fontstyle=style,
            linespacing=1.05,
            zorder=8,
            **kw,
        )
        labels.append(a)
        return a

    def line(points, c=INK, lw=2.4, dash=None, z=3):
        (ln,) = ax.plot(
            *zip(*points),
            lw=lw * S,
            color=c,
            solid_capstyle="butt",
            solid_joinstyle="round",
            zorder=z,
        )
        if dash:
            ln.set_dashes([n * S for n in dash])
        return ln

    def rect(x, y, w, h, fill="white", edge="none", lw=1.6, r=0, z=1):
        if r:
            p = FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor=fill,
                edgecolor=edge,
                linewidth=lw * S,
                zorder=z,
            )
        else:
            p = Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw * S, zorder=z)
        ax.add_patch(p)
        return p

    def dot(x, y, r, c, e="none", lw=1.5, z=5):
        ax.add_patch(Circle((x, y), r, fc=c, ec=e, lw=lw * S, zorder=z))

    def arrow(path, c=INK, lw=2.8, sz=14, dash=None):
        end = np.array(path[-1], float)
        d = end - np.array(path[-2], float)
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        line(list(path[:-1]) + [end - d * sz * 0.78], c, lw, dash, 4)
        ax.add_patch(
            Polygon(
                [end, end - d * sz + n * sz * 0.49, end - d * sz - n * sz * 0.49],
                fc=c,
                ec="none",
                zorder=5,
            )
        )

    def arr(x1, x2, y, c=INK):
        arrow([(x1, y), (x2, y)], c)

    def grid(x, y, cell, values, pal, edge="#34516A", lw=1.3, frame=1.9):
        h = len(values)
        w = len(values[0])
        cx, cy = (cell, cell) if np.isscalar(cell) else cell
        for i, row in enumerate(values):
            assert len(row) == w
            for j, k in enumerate(row):
                rect(x + cx * j, y + cy * i, cx, cy, pal[k], z=2)
        lines = [[(x + cx * j, y), (x + cx * j, y + h * cy)] for j in range(1, w)]
        lines += [[(x, y + cy * i), (x + w * cx, y + cy * i)] for i in range(1, h)]
        ax.add_collection(LineCollection(lines, colors=edge, linewidths=lw * S, zorder=3))
        rect(x, y, w * cx, h * cy, "none", edge, frame, z=4)

    def vec(cx, y, width, dy, values, pal, edge):
        grid(cx - width / 2, y, (width, dy), [[k] for k in values], pal, edge, 1.35, 1.9)

    def bracket(x1, x2, y):
        line([(x1, y), (x1, y + 9), (x2, y + 9), (x2, y)], BODY, 1.9)

    def square_matrix(n, groups):
        M = np.empty((n, n), int)
        for i in range(n):
            for j in range(n):
                lo, hi = min(i, j), max(i, j)
                if i == j:
                    k = 6
                elif groups[i] == groups[j]:
                    k = 3 + ((lo * 3 + hi * 7 + lo * hi) % 3)
                else:
                    k = (lo + hi + lo * 7 * hi) % 3
                M[i, j] = k
        assert np.all(M == M.T)
        return M

    def panel(k, y, x=15):
        txt(x, y, k, 43, INK, True, "left")

    def lock2(cx, cy):
        ax.add_patch(
            Arc((cx, cy - 7), 21, 26, theta1=180, theta2=360, color=TEAL, lw=4.7 * S, zorder=4)
        )
        for i in [-1, 1]:
            line([(cx + i * 10.5, cy - 8), (cx + i * 10.5, cy)], TEAL, 4.7)
        rect(cx - 17, cy - 5, 34, 27, TEAL, GR[6], 1.3, 4, 5)
        dot(cx, cy + 6, 3.9, "white", z=6)
        rect(cx - 2, cy + 6, 4, 9, "white", z=6)

    def missing(x, y, w, h, n, fs=20):
        grid(x, y, (w, h), [[0]] * n, ["#FFFAF2"], GOLD, 1.25, 1.8)
        for i in range(n):
            txt(x + w / 2, y + (i + 0.5) * h, "?", fs, GOLD, True)

    def stacks(x, y, rows, cols, cw, ch, pal, offset=0):
        grid(
            x,
            y,
            (cw, ch),
            [
                [(i * i + 3 * j + 4 * i * j + offset + i + j * j) % 6 for j in range(cols)]
                for i in range(rows)
            ],
            pal,
            edge="#557184",
            lw=1.05,
            frame=1.55,
        )

    def bracket_v(x, y1, y2, w=9, c=BODY):
        line([(x + w, y1), (x, y1), (x, y2), (x + w, y2)], c, 1.9)

    VIO = "#694593"
    TMINT = "#E7F6F2"
    TSKY = "#EAF3FC"

    # a. Labeled task data, queries and a pretrained function. No task-specific update.
    panel("a", 30)
    # The same color coding and symbols carry over to the genomic task in b.
    txt(333, 76, "Feature columns", 25.5, BODY, True)
    txt(513, 76, "Target", 25.5, VIO, True)
    xx = 204
    context = [
        [1, 4, 0, 2, 3, 5, 2, 1],
        [5, 2, 0, 2, 1, 3, 0, 4],
        [3, 0, 4, 3, 0, 1, 4, 3],
        [0, 3, 3, 5, 2, 4, 1, 0],
        [3, 2, 1, 0, 5, 2, 4, 1],
    ]
    query = [[4, 0, 3, 2, 1, 5, 2, 1], [1, 3, 0, 4, 2, 1, 0, 5]]
    grid(xx, 106, (32, 31), context, GR, "#275E60", 1.3, 2.05)
    vec(513, 106, 48, 31, [2, 5, 3, 1, 4], PUR, "#624E7D")
    grid(xx, 284, (32, 31), query, GR, "#275E60", 1.3, 2.05)
    missing(489, 284, 48, 31, 2, 23)
    line([(195, 272), (549, 272)], RULE, 1.8, [6, 5])
    bracket_v(181, 107, 260, 10, TEAL)
    bracket_v(181, 284, 346, 10, GOLD)
    txt(98, 149, "Labeled", 24, INK, True)
    txt(98, 178, "context", 24, INK, True)
    txt(98, 221, r"$\tilde{X}_T,\,y_T$", 31, VIO)
    txt(98, 294, "Queries", 24, INK, True)
    txt(98, 331, r"$\tilde{X}_Q$", 31, GOLD)
    txt(367, 377, "New task with hidden query targets", 23, BODY)
    # The upstream pretraining strip is separate from each downstream task.
    stacks(632, 22, 4, 5, 14, 13, BL, 3)
    stacks(721, 35, 3, 5, 16, 13, PUR, 1)
    stacks(820, 22, 4, 4, 14, 13, GR, 1)
    txt(756, 99, "Diverse tabular tasks", 22.5, BODY)
    arr(910, 1119, 63, BODY)
    txt(1012, 36, "Pretraining", 23.5, INK, True)
    lock2(1157, 62)
    txt(1339, 61, r"Frozen parameters $\theta$", 26, TEAL, True)
    arrow([(1157, 91), (1157, 141)], TEAL, 2.6, 13)
    # Context and query features are fed to one frozen predictor. Two calls are
    # pictured side by side conceptually, one for each query in the task table.
    arr(557, 628, 210, TEAL)
    arr(557, 628, 315, GOLD)
    rect(636, 148, 590, 242, TMINT, r=18)
    txt(931, 178, "Tabular foundation model (TFM)", 27.5, TEAL, True)
    # Labeled rows and query tokens fan into the same conditional predictor.
    for i, z in enumerate([2, 5, 3, 1, 4]):
        by = 205 + 16 * i
        grid(679, by, (10, 11), [context[i]], GR, "#3B716D", 0.85, 1.1)
        rect(768, by, 15, 11, PUR[z], VIO, 1.0, 0, 3)
        for yn in [237, 315]:
            line([(786, by + 5.5), (1030, yn)], "#6A9E9A", 1.35, z=2)
    for i, yn in enumerate([237, 315]):
        by = 299 + i * 24
        grid(679, by, (10, 16), [query[i]], GR, "#3B716D", 0.95, 1.3)
        rect(768, by, 15, 16, "#FFFFFF", GOLD, 1.2, 0, 3)
        arrow([(788, by + 8), (847, by + 8), (1001, yn + 6)], GOLD, 2.4, 11)
        dot(1037, yn, 29, "white", TEAL, 2.6)
        txt(1037, yn - 1, r"$f_\theta$", 32, TEAL)
        arr(1076, 1152, yn, TEAL)
        txt(1182, yn - 1, r"$t_" + str(i + 1) + "$", 33, TEAL)
    txt(931, 366, "In-context prediction", 24, TEAL, True)
    arr(1236, 1294, 268, TEAL)
    txt(1435, 198, "Predicted targets", 26, INK, True)
    txt(1435, 263, r"$t=f_\theta(\tilde{X}_Q\mid\tilde{X}_T,y_T)$", 33, INK)
    txt(1435, 322, "No fine-tuning", 22.8, BODY)
    line([(14, 411), (1586, 411)], RULE, 2)

    # b. Phenotypes sit beside genotypes. Only the genotype columns connect to the GRM.
    panel("b", 445)
    txt(297, 453, "SNP dosages", 24, INK, True)
    txt(95.5, 453, "Folds", 20, BODY, True)
    txt(152, 453, "Trait", 21, VIO, True)
    dosages = [
        "2010212021",
        "1011202212",
        "2001102021",
        "0102121102",
        "1220011002",
        "0021121100",
        "1201201011",
        "2100101211",
        "1200120112",
        "0101101200",
    ]
    M = [[int(k) for k in row] for row in dosages]
    ycol = [1, 3, 4, 1, 5, 2, 3, 4]
    for i in range(5):
        yp = 486 + 51 * i
        rect(92, yp, 19, 44, TRAIN if i < 4 else TEST, BODY, 1.35)
        grid(
            197,
            yp,
            (20, 22),
            M[2 * i : 2 * i + 2],
            ["#FFFFFF", "#A7C9E6", "#387DBA"],
            "#456581",
            1.05,
            1.6,
        )
        if i < 4:
            vec(147, yp, 38, 22, ycol[2 * i : 2 * i + 2], PUR, VIO)
        else:
            missing(128, yp, 38, 22, 2, 19)
    bracket_v(77, 486, 683, 7)
    bracket_v(77, 690, 734, 7, GOLD)
    txt(40, 583, "Train", 20.5, BODY, True)
    txt(40, 712, "Test", 20.5, GOLD, True)
    txt(245, 764, "Outer 5-fold CV", 25.5, INK, True)
    txt(245, 793, "Random or GRM-grouped", 22.5, BODY)
    # Both relationship matrices use the training center and scale.
    arr(412, 470, 582)
    arr(412, 470, 712)
    txt(585, 453, "Training GRM", 24, INK, True)
    K = square_matrix(8, [0] * 3 + [1] * 3 + [2] * 2)
    grid(487, 486, 24.5, K, BL, "#41617E", 1.1, 1.9)
    grid(
        487,
        690,
        (24.5, 22),
        [[0, 2, 1, 4, 3, 3, 0, 1], [2, 0, 1, 0, 2, 0, 5, 4]],
        BL,
        "#41617E",
        1.1,
        1.9,
    )
    txt(585, 765, "Cross-GRM", 24, INK, True)
    txt(585, 793, "Training-set centering", 21.8, BODY)
    line([(692, 608), (726, 608)], INK, 2.9)
    dot(726, 608, 4.6, INK)
    arrow([(726, 608), (726, 512), (776, 512)], BLUE)
    arrow([(726, 608), (726, 705), (776, 705)], TEAL)
    # Full-kernel predictor and training phenotypes.
    rect(782, 434, 798, 157, TSKY, r=17)
    txt(909, 477, "Full GRM", 25.5, BLUE, True)
    txt(909, 512, "+", 26, BLUE)
    txt(909, 549, r"Phenotypes $y_T$", 23.5, VIO)
    arr(1012, 1062, 512, BLUE)
    txt(1212, 467, "GBLUP", 28, BLUE, True)
    txt(1212, 514, r"$y=X\beta+Zu+\varepsilon$", 33, INK)
    txt(1212, 561, "REML estimation", 23, BODY)
    arr(1365, 1432, 512, BLUE)
    vec(1470, 478, 35, 34, [2, 5], BL, BLUE)
    txt(1531, 509, "$g$", 41, BLUE)
    # Exactly eight labeled training rows and two queries as on the left.
    rect(782, 606, 798, 201, TMINT, r=17)
    txt(903, 630, "Dual PCA", 25, TEAL, True)
    pc = [r[:6] for r in context] + [[1, 0, 4, 3, 2, 1], [5, 1, 3, 0, 4, 2], [2, 4, 1, 3, 0, 4]]
    grid(826, 653, (18, 10), pc, GR, "#386B64", 0.95, 1.5)
    vec(957, 653, 24, 10, ycol, PUR, "#624F83")
    grid(826, 738, (18, 17), [r[:6] for r in query], GR, "#386B64", 0.95, 1.5)
    missing(945, 738, 24, 17, 2, 16.2)
    txt(904, 790, "128 standardized PCs", 21.5, BODY)
    arr(1007, 1060, 706, TEAL)
    lock2(1095, 655)
    txt(1231, 657, "Frozen TFM (a)", 26, TEAL, True)
    txt(1214, 710, "TabPFN-3.5", 24.5, INK)
    txt(1214, 746, "or TabICLv2", 24.5, INK)
    arr(1365, 1432, 706, TEAL)
    vec(1470, 672, 35, 34, [3, 5], GR, TEAL)
    txt(1531, 703, "$t$", 41, TEAL)
    line([(14, 827), (1586, 827)], RULE, 2)

    # c. Nested cross-validation. The test targets are not part of these triples.
    panel("c", 861)
    txt(171, 869, "Inner 3-fold CV", 23.5, INK, True)
    txt(171, 898, "Outer training rows", 21.5, BODY)
    grid(77, 923, (61, 41), [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [TRAIN, TEST], BODY, 1.9, 2.1)
    arr(279, 328, 986)
    for x, vl, pal, edge, sym in [
        (363, ycol, PUR, "#594577", "y"),
        (421, [1, 4, 3, 1, 4, 2, 3, 5], BL, BLUE, "g"),
        (479, [2, 3, 2, 2, 4, 1, 3, 5], GR, TEAL, "t"),
    ]:
        vec(x, 923, 33, 15.375, vl, pal, edge)
        txt(x, 892, "$" + sym + "$", 33, edge)
    arr(511, 561, 986)
    arrow([(583, 1045), (583, 909)], INK, 2.3, 11)
    arrow([(582, 1045), (796, 1045)], INK, 2.3, 11)
    txt(588, 886, "MSE", 22.6, INK, True)
    xx = np.linspace(598, 780, 101)
    opt = 700
    curve = 1008 - 0.0084 * (xx - opt) ** 2
    line(list(zip(xx, curve)), GOLD, 4.6)
    line([(opt, 1008), (opt, 1045)], GOLD, 2.2, [6, 5])
    dot(opt, 1008, 8.7, GOLD, "white", 2.0)
    txt(598, 1064, "0", 20.5)
    txt(780, 1064, "1", 20.5)
    txt(opt, 1064, "$w$", 29, GOLD)
    txt(167, 1080, "Repeat b for each", 23, INK, True)
    txt(167, 1112, "inner split", 22.3, BODY)
    txt(421, 1080, "Pool out-of-fold", 23, INK, True)
    txt(421, 1112, "targets and predictions", 21.5, BODY)
    txt(688, 1112, "Minimize pooled MSE", 22, BODY)
    line([(824, 842), (824, 1124)], RULE, 1.8)

    # d. Each outer split and each TFM gets a separate, frozen scalar weight.
    panel("d", 861, 842)
    txt(1002, 893, "Repeat b using the", 23, INK, True)
    txt(1002, 923, "full outer training set", 22.3, BODY)
    rect(883, 954, 231, 56, TSKY, BLUE, 2.1, 8)
    rect(883, 1037, 231, 56, TMINT, TEAL, 2.1, 8)
    txt(980, 982, "GBLUP", 24.5, BLUE, True)
    txt(980, 1066, "Frozen TFM", 23.5, TEAL, True)
    txt(1081, 980, "$g$", 32, BLUE)
    txt(1081, 1063, "$t$", 32, TEAL)
    line([(1114, 982), (1153, 982), (1153, 1024)], BLUE, 2.6)
    line([(1114, 1065), (1153, 1065), (1153, 1024)], TEAL, 2.6)
    arr(1153, 1190, 1024)
    txt(1387, 880, "GBLUP-TFM", 28.5, INK, True)
    txt(1387, 917, "GBLUP-TabPFN-3.5", 23, TEAL)
    txt(1387, 946, "or GBLUP-TabICLv2", 23, TEAL)
    rect(1200, 973, 374, 131, "#FFF6E6", "#C6792F", 2.4, 12)
    txt(1387, 1017, r"$ŷ=(1-w)\,g+w\,t$", 42, INK)
    txt(1387, 1073, "Outer test predictions", 22.7, BODY)
    line([(700, 1128), (700, 1142), (845, 1142)], GOLD, 2.6)
    txt(1089, 1142, r"Hold $w$ fixed for this fold, $0\leq w\leq 1$", 24, GOLD, True)
    arrow([(1334, 1142), (1387, 1142), (1387, 1111)], GOLD, 2.6, 13)

    # The matrices illustrate the algorithm and do not encode measurements.
    contents = "".join(a.get_text() for a in labels)
    assert contents.count(r"\tilde{X}_T") == contents.count(r"\tilde{X}_Q") == 2
    assert r"$t=f_\theta(\tilde{X}_Q\mid\tilde{X}_T,y_T)$" in contents
    assert r"$y=X\beta+Zu+\varepsilon$" in contents and "Folds" in contents
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(renderer) for a in labels]
    for i, (a, bb) in enumerate(zip(labels, boxes)):
        assert fig.bbox.contains(*bb.p0) and fig.bbox.contains(*bb.p1), a.get_text()
        for p, b in zip(labels[:i], boxes[:i]):
            if bb.overlaps(b):
                raise ValueError(("Label overlap", a.get_text(), p.get_text()))
    geometry = {
        "width_mm": width_mm,
        "height_mm": H / W * width_mm,
        "text_count": len(boxes),
        "overlaps": 0,
        "clipped": 0,
        "errorbars": 0,
        "heatmaps": 0,
        "colorbars": 0,
        "heat_labels": 0,
        "min_font_pt": min(tx.get_fontsize() for tx in labels),
    }
    fig.savefig(
        base.with_suffix(".svg"),
        dpi=600,
        metadata={"Title": "GBLUP-TFM genomic prediction workflow"},
    )
    # Common local fallbacks keep the editable SVG usable without bundled STIX fonts.
    svg = base.with_suffix(".svg")

    # Browser shaping otherwise moves combining tildes over the preceding "(" and "|".
    # Use a spacing accent at the original math-text anchor with an adjusted bearing.
    def svg_tildes(match):
        style, x, y, glyphs = match.groups()
        size = float(re.search(r"([\d.]+)px", style).group(1))
        x, y = x.split(), y.split()
        assert len(x) == len(y) == len(glyphs)
        for i, glyph in enumerate(glyphs):
            if glyph == "\u0303":
                x[i] = f"{float(x[i])-.43*size:.6f}"
                y[i] = f"{float(y[i])+.02*size:.6f}"
            if glyph == "∣":
                # Leave room for the wider italic Times New Roman X in the SVG fallback.
                x[i] = f"{float(x[i])-.38*size:.6f}"
        glyphs = glyphs.replace("\u0303", "\u02dc")
        return f'<tspan style="{style}" x="{" ".join(x)}" y="{" ".join(y)}">{glyphs}</tspan>'

    sv = svg.read_text(encoding="utf8").replace(
        "'STIXGeneral'", "'STIXGeneral', 'Times New Roman', serif"
    )
    sv = re.sub(
        r'<tspan style="([^"]+)" x="([^"]+)" y="([^"]+)">([^<]*\u0303[^<]*)</tspan>', svg_tildes, sv
    )
    assert sv.count("\u02dc") == 4 and "\u0303" not in sv
    svg.write_text(sv, encoding="utf8")
    fig.savefig(
        base.with_suffix(".pdf"),
        dpi=600,
        metadata={"Title": "GBLUP-TFM genomic prediction workflow"},
    )
    fig.savefig(base.with_suffix(".png"), dpi=600)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})

    plt.close(fig)
    return geometry
