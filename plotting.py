"""动力系统辨识图形。统一版心宽度、字体、子图排版和导出格式。

figsize、newfig 和 savefig 参考 M. Raissi 的 Multistep Neural Networks。
许可声明见 docs/NOTICE-MLNN.txt。
"""
import subprocess
from pathlib import Path
from shutil import which

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def figsize(scale=1.0, nplots=1.0):
    """版心宽 390 pt，按黄金比例计算高度。"""
    width = 390.0 / 72.27 * scale
    height = width * (np.sqrt(5.0) - 1.0) / 2.0 * nplots
    return [width, height]


# 字体与数学排版设置。pgf.preamble 接收单个字符串。
pgf_with_latex = {
    "pgf.texsystem": "pdflatex",
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": [],
    "font.sans-serif": [],
    "font.monospace": [],
    "axes.labelsize": 10,
    "font.size": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.figsize": figsize(1.0),
    "pgf.preamble": "\n".join((r"\usepackage[utf8x]{inputenc}", r"\usepackage[T1]{fontenc}")),
}


def style(tex=None):
    """优先使用 LaTeX。没有 TeX 工具时使用 Matplotlib 的 Computer Modern 数学字体。"""
    if tex is None:
        tex = all(which(cmd) for cmd in ("latex", "dvipng", "pdflatex"))
    params = pgf_with_latex.copy()
    # 恢复默认线宽、图例边框和分辨率，避免沿用旧内核的覆盖值。
    for key in ("figure.dpi", "lines.linewidth", "legend.frameon", "axes.titlesize"):
        params[key] = mpl.rcParamsDefault[key]
    params["mathtext.fontset"] = "cm"
    if not tex:
        params["text.usetex"] = False
        for key in ("font.serif", "font.sans-serif", "font.monospace"):
            params[key] = mpl.rcParamsDefault[key]
    mpl.rcParams.update(params)


style()


def newfig(width=1.0, nplots=1.0, *, rows=1, cols=1, **kwargs):
    """按宽度和子图数创建画布，多子图使用相同的尺寸换算。"""
    return plt.subplots(rows, cols, figsize=figsize(width, nplots), **kwargs)


def savefig(filename, crop=True, *, fig=None, formats=("pdf", "eps")):
    """按紧边距导出。默认生成 PDF 和 EPS，笔记本另指定 PDF 和 PNG。"""
    if fig is None:
        fig = plt.gcf()
    paths = [Path(f"{filename}.{ext}") for ext in formats]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"{path} 已存在，请改用新图名")
    options = dict(bbox_inches="tight", pad_inches=0) if crop else {}
    # TeX Live 的 pdftops 能从同一份 PDF 生成带字体与边界框的 EPS。
    pdftops = which("pdftops") if "eps" in formats and "pdf" in formats else None
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        if pdftops and path.suffix == ".eps":
            continue
        fig.savefig(path, dpi=600, **options)
    if pdftops:
        pdf = Path(f"{filename}.pdf")
        eps = Path(f"{filename}.eps")
        subprocess.run([pdftops, "-eps", str(pdf.resolve()), str(eps.resolve())],
                       check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def finish(fig, name=None, formats=("pdf", "png")):
    """显示当前实验的图。只有传入文件名才另存。"""
    if name:
        savefig(Path("figures") / name, fig=fig, formats=formats)
    plt.show()


def forecast(ax, split, end, label=None):
    if split is not None and split < end:
        ax.axvline(x=split, color="k", linestyle=":", linewidth=1)
        ax.axvspan(split, end, alpha=0.3, color="#A4DDD3", label=label, zorder=-2)


def training_loss(values, *, original=False, label="Train loss"):
    """蓝色训练曲线，纵轴取对数。"""
    iterations = np.arange(len(values)) if original else np.arange(1, len(values) + 1)
    fig, ax = newfig(1.6)
    ax.plot(iterations, values, color="b", label=label)
    ax.set(xlabel="Iteration", ylabel="Loss", yscale="log", title="Loss vs. Iteration")
    ax.grid(True)
    ax.legend(loc="upper right")
    return fig


def phase(t, ref, pred, labels=("$x$", "$y$"), split=None, title=None):
    """双栏显示时间序列和相图，图例放在下方。"""
    fig, (ax, portrait) = newfig(1.0, 0.9, cols=2)
    fig.subplots_adjust(top=.85 if not title else .77, bottom=.25, left=.1, right=.95, wspace=.3)
    x, y = (s.strip("$") for s in labels)
    ax.plot(t, ref[:, 0], "r", label=labels[0])
    ax.plot(t, ref[:, 1], "b", label=labels[1])
    ax.plot(t, pred[:, 0], "k--", label="learned model")
    ax.plot(t, pred[:, 1], "k--")
    forecast(ax, split, t[-1])
    ax.set(xlabel="$t$", ylabel=f"${x}, {y}$")
    ax.set_title("Trajectories", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(.9, -.25), ncol=3, frameon=False)
    portrait.plot(*ref.T, "m", label=f"$({x},{y})$")
    portrait.plot(*pred.T, "k--")
    portrait.set(xlabel=labels[0], ylabel=labels[1])
    portrait.set_title("Phase Portrait", fontsize=10)
    portrait.legend(loc="upper center", bbox_to_anchor=(.4, -.25), frameon=False)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def linear_prediction(t, ref, pred, *, split=1.0):
    """绘制线性系统的解析解与预测轨迹，训练终点之后标为外推段。"""
    fig, ax = newfig(1.6)
    ax.plot(t, pred[:, 0], "m--", label="learned $y_1$", linewidth=2)
    ax.plot(t, pred[:, 1], "g--", label="learned $y_2$", linewidth=2)
    ax.plot(t, ref[:, 0], color="r", label="$y_1$", linewidth=1)
    ax.plot(t, ref[:, 1], color="b", label="$y_2$", linewidth=1)
    forecast(ax, split, t[-1], label="Prediction Region")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$x(t), y(t)$")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.legend(loc="upper center")
    return fig


def noise_observations(t, ref, noisy, train, method=None):
    """展示含噪观测、参考解及选用的滤波结果。"""
    fig, axes = newfig(1.5, .85, rows=2, sharex=True, layout="constrained")
    for j, (ax, color, label) in enumerate(zip(axes, ("r", "b"), ("$x$", "$y$"))):
        ax.scatter(t, noisy[:, j], s=4, color="0.65", alpha=.55, label="Noisy")
        ax.plot(t, ref[:, j], color, label="Reference")
        if method:
            ax.plot(t, train[:, j], "k--", label=method)
        ax.set_ylabel(label)
        ax.grid(True, ls=":", alpha=.4)
    axes[-1].set_xlabel("$t$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    return fig


def opinion_trajectories(t, ref, pred, split=None):
    """并排绘制全部个体的参考轨迹和预测轨迹。"""
    fig, axes = newfig(1.85, .65, cols=2, layout="constrained")
    for ax, path, label in zip(axes, (ref, pred), ("$x$", r"$x_{\mathrm{nn}}$")):
        ax.plot(t, path, linewidth=.8)
        ax.set_title(f"{label} of {path.shape[1]} Trajectories over Time", fontsize=10)
        forecast(ax, split, t[-1])
    return fig


def prediction_errors(t_step, step_error, t_test, path_error, split):
    """逐时刻取各分量绝对误差的最大值。零误差不在对数轴上画点。"""
    fig, axes = newfig(1.45, .84, rows=2, layout="constrained")
    for ax, t, error, label in zip(axes, (t_step, t_test), (step_error, path_error),
                                  ("One-step prediction", "Continuous integration")):
        values = np.max(np.abs(error), axis=1)
        if np.any(values > 0):
            ax.set_yscale("log")
            values = np.ma.masked_equal(values, 0.)
        ax.plot(t, values, color="b")
        ax.set(title=label, xlabel="$t$", ylabel=r"$\|e(t)\|_\infty$")
        ax.grid(True, ls=":", alpha=.5)
        if len(t) > 1:
            ax.set_xlim(t[0], t[-1])
    forecast(axes[1], split, t_test[-1])
    return fig


def losses(curves, ylabel="Residual MSE"):
    many = len(curves) > 3
    fig, ax = newfig(1.35 if many else 1., .85, layout="constrained")
    for i, (label, values) in enumerate(curves.items()):
        ax.semilogy(np.arange(1, len(values)+1), values, label=label,
                    ls="--" if many and i >= len(curves)//2 else "-")
    ax.set(xlabel="Iteration", ylabel=ylabel)
    ax.grid(True, ls=":", alpha=.45)
    if many:
        fig.legend(loc="outside lower center", ncol=3)
    else:
        ax.legend()
    return fig


def comparison(t, ref, paths, labels):
    """二维系统按轨迹和相图成对排版，四维系统逐分量分行。"""
    planar = ref.shape[1] == 2
    cols = 2 if planar else 3
    rows = (len(paths) + cols - 1) // cols
    fig = plt.figure(figsize=figsize(1.85, rows*(.34 if planar else .66) + .08),
                     layout="constrained")
    groups = fig.add_gridspec(rows, cols, hspace=.1, wspace=.08)
    for i, (title, path) in enumerate(paths.items()):
        group = groups[i//cols, i % cols]
        if planar:
            gs = group.subgridspec(1, 2)
            a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
            a.plot(t, ref[:, 0], "r", label=labels[0])
            a.plot(t, ref[:, 1], "b", label=labels[1])
            a.plot(t, path, "k--", lw=.9)
            b.plot(*ref.T, "m", label="Reference phase")
            b.plot(*path.T, "k--", label="Learned", lw=.9)
            a.set_title(f"{title} - Trajectories", fontsize=9)
            b.set_title(f"{title} - Phase", fontsize=9)
            if i//cols == rows-1:
                a.set_xlabel("$t$")
                b.set_xlabel(labels[0])
            if i % cols == 0:
                a.set_ylabel(", ".join(labels))
            b.set_ylabel(labels[1])
        else:
            gs = group.subgridspec(len(labels), 1)
            for j, label in enumerate(labels):
                ax = fig.add_subplot(gs[j])
                ax.plot(t, ref[:, j], "r", label="Reference")
                ax.plot(t, path[:, j], "k--", label="Learned", lw=.9)
                if j == 0:
                    ax.set_title(title)
                if i % cols == 0:
                    ax.set_ylabel(label)
                if j == len(labels)-1:
                    ax.set_xlabel("$t$")
                else:
                    ax.tick_params(labelbottom=False)
                ax.locator_params(axis="y", nbins=3)
    handles = {line.get_label(): line for ax in fig.axes for line in ax.lines
               if not line.get_label().startswith("_")}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=4, frameon=False)
    return fig


def network_losses(results):
    """以迭代轮数和耗时分别为横轴。每条曲线只画该网络实际完成的训练轮数。"""
    fig, axes = newfig(1.85, .73, cols=2, layout="constrained")
    for name, color in (("KAN", "b"), ("DNN", "r")):
        model = results[name]
        loss = model.train_loss_list
        axes[0].plot(np.arange(1, len(loss)+1), loss, color=color, label=name, lw=1.2)
        axes[1].plot(model.times, loss, color=color, label=name, lw=1.2)
    for ax, label, title in zip(axes, ("Iteration", "Time (seconds)"),
                                ("Loss vs. Iteration", "Loss vs. Time")):
        ax.set(xlabel=label, ylabel="Loss", yscale="log", title=title)
        ax.grid(True, alpha=0.5)
        ax.legend(loc="upper right")
    return fig


def sampling_losses(curves):
    """两档学习率共用纵轴。同一颜色代表相同的采样点数。"""
    from matplotlib.lines import Line2D

    fig, axes = newfig(1.85, .75, cols=2, sharey=True, layout="constrained")
    count = sorted({n for _, n in next(iter(curves.values()))})
    colors = {n: f"C{i}" for i, n in enumerate(count)}
    styles = {"KAN": "-", "DNN": "--"}
    for ax, (lr, runs) in zip(axes, curves.items()):
        for (model, n), loss in runs.items():
            ax.semilogy(np.arange(1, len(loss)+1), loss, color=colors[n], ls=styles[model])
        ax.set(title=f"Learning rate = {lr:g}", xlabel="Iteration")
        ax.grid(True, ls=":", alpha=.55)
    axes[0].set_ylabel("Training loss")
    legend = [Line2D([], [], color=c, label=f"N = {n}") for n, c in colors.items()]
    legend += [Line2D([], [], color="k", ls=ls, label=name) for name, ls in styles.items()]
    fig.legend(handles=legend, loc="outside lower center", ncol=len(legend), frameon=False)
    return fig


def original_components(t, ref, pred, split=None):
    """Lorenz 按三行排版，糖酵解按三行两列和居中的第七幅图排版。"""
    if ref.shape[1] == 3:
        fig, axes = newfig(1., 1.5, rows=3)
        fig.subplots_adjust(top=.95, bottom=.15, left=.1, right=.95, hspace=.5)
        labels, color = ("$x$", "$y$", "$z$"), "r"
    elif ref.shape[1] == 7:
        fig, grid = newfig(1., 1.55, rows=3, cols=2)
        fig.subplots_adjust(top=.95, bottom=.35, left=.1, right=.95, hspace=.5, wspace=.3)
        axes = [*grid.flat, fig.add_axes((.325, .105, .375, .145))]
        labels, color = [f"$S_{j}$" for j in range(1, 8)], "purple"
    else:
        raise ValueError("原分量图适用于 3 维 Lorenz 或 7 维糖酵解系统")
    for j, (ax, label) in enumerate(zip(axes, labels)):
        ax.plot(t, ref[:, j], color=color, label="Exact Dynamics")
        ax.plot(t, pred[:, j], "k--", label="Learned Dynamics")
        ax.set(xlabel="$t$", ylabel=label)
        forecast(ax, split, t[-1])
    axes[-1].legend(loc="upper center", bbox_to_anchor=(.5, -.4), ncol=2, frameon=False)
    return fig


def original_lorenz(ref, pred):
    """并排绘制 Lorenz 三维轨迹，固定坐标范围，使用白色背景和 ocean 时间配色。"""
    fig, axes = newfig(1., .8, cols=2, subplot_kw={"projection": "3d"})
    fig.subplots_adjust(top=.95, bottom=.1, left=0., right=.9, wspace=.15)
    for ax, path, title in zip(axes, (ref, pred), ("Exact Dynamics", "Learned Dynamics")):
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1., 1., 1., 1.))
        skip = max(1, len(path) // 100)
        for i in range(0, len(path) - 1, skip):
            ax.plot(*path[i:i+skip+1].T, color=plt.cm.ocean(int(255*i/len(path))))
        ax.grid(False)
        ax.set(xlim=(-20, 20), ylim=(-50, 50), zlim=(0, 50),
               xticks=(-20, 0, 20), yticks=(-40, 0, 40), zticks=(0, 25, 50),
               xlabel="$x$", ylabel="$y$", zlabel="$z$")
        ax.set_title(title, fontsize=10)
    return fig
