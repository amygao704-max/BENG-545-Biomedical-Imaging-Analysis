"""From repo root load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0 and matplotlib/3.9.2-gfbf-2024a.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 MPLCONFIGDIR=$PWD/results/qualitative80k/cache .venv-gpu/bin/python -Bu scripts/brats_qualitative.py
This CPU screen creates the intermediate cache. Next run
sbatch --wait scripts/brats_qualitative.slurm
then repeat the Python command above with the argument render.
With an existing verified cache only render is needed.
"""

import csv
import json
import sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
D = R / "brats2020.Gn0VgQ/resume-80000.XqEiaz/mri-noise-robustness"
U = R / "brats-unet-noise-36678788"
O = R / "qualitative80k"
C = O / "cache"
C.mkdir(parents=True, exist_ok=True)


def read(p):
    return json.loads(p.read_text())


protocol = read(D / "protocol.json")
patients = protocol["test"]
levels = protocol["levels"]
ref = read(U / "protocol.json")["reference_protocol"]
assert (
    levels == [0, 0.1, 0.25, 0.5]
    and protocol["mri_seed"] == ref["noise_seed_base"] == 17021
)
assert len(patients) == 49 and set(patients) == set(ref["test"])
assert (
    Path(protocol["checkpoint"])
    == D.resolve().parent / "emasavedmodel_0.9999_079999.pt"
)
assert Path(protocol["checkpoint"]).is_file()
sel = read(Path(ref["baseline_checkpoint"]).parent / "selection.json")
assert (
    sel["steps"] == 600
    and sel["refiner_checkpoint"] == ref["baseline_checkpoint"]
    and ref["threshold"] == 0.5
)


def rows(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


dr = {
    (r["patient"], float(r["mri_noise_sd"])): float(r["dice"])
    for r in rows(D / "test_per_patient.csv")
    if r["readout"] == "calibrated_3d"
    and int(r["width"]) == 3
    and float(r["threshold"]) == 0.35
}
ur = {
    (r["patient"], l): float(r["baseline_dice"])
    for l in levels
    for r in rows(
        R / "brats-prob-unet-36677001/test_per_patient.csv"
        if l == 0.25
        else U / f"test_sd_{l:g}.csv"
    )
}
stats = {p: np.array([[m[p, l] for l in levels] for m in [dr, ur]]) for p in patients}
avg = np.mean(list(stats.values()), 0)


def dice(t, m):
    return 2 * np.count_nonzero(t & m) / (t.sum() + m.sum())


def screen():
    from scipy import ndimage as ndi
    import torch
    from brats_mri_refiner import load_refiner, add_mri_noise

    model = load_refiner(ref["baseline_checkpoint"], "cpu")
    print(avg)
    for p in patients:
        v = np.load(Path(protocol["volumes"]) / (p + ".npy"), mmap_mode="r")
        truth = v[:, 4] > 0
        areas = truth.sum((1, 2))
        brain = np.count_nonzero(v[:, 3], axis=(1, 2))
        quality = np.zeros(len(v))
        for z in np.flatnonzero(
            (areas >= max(550, 0.55 * areas.max())) & (brain > 0.72 * brain.max())
        ):
            t, f = truth[z], v[z, 3]
            ring = ndi.binary_dilation(t, iterations=4) & ~t & (f != 0)
            if ring.sum() < 100:
                continue
            contrast = np.median(f[t]) - np.median(f[ring])
            edge = (t & ~ndi.binary_erosion(t)).sum() / np.sqrt(areas[z])
            quality[z] = (
                0.32 * min(areas[z] / 2000, 1)
                + 0.32 * np.clip(contrast / 2, 0, 1)
                + 0.20 * brain[z] / brain.max()
                + 0.16 * np.exp(-abs(edge - 4.9) / 3)
            )
        if not quality.any():
            print(p, "no eligible slice")
            continue
        start = quality.argmax() // 8 * 8
        zz = np.arange(start, start + 8)
        T = truth[zz]
        masks = []
        for l in levels:
            s = np.load(D / "scores/test" / f"{p}-sd{l:.2f}.npy", mmap_mode="r")
            m = ndi.uniform_filter(s[start - 1 : start + 9], 3, mode="nearest")[
                1:-1
            ] > np.float32(0.35)
            masks.append(m)
        seed = 17021 + int(p[-3:])

        # Both evaluators consume CPU random draws even on zero-valued pixels.
        def generator(step, size):
            g = torch.Generator().manual_seed(seed)
            for _ in range(0, start, step):
                torch.randn((step, 4, size, size), generator=g)
            return g

        x = torch.from_numpy(v[zz, :4].copy())
        g = generator(4, 256)
        noise = torch.cat(
            [torch.randn((4, 4, 256, 256), generator=g) for _ in range(2)]
        )[:, :, 8:-8, 8:-8]
        noise.masked_fill_(x == 0, 0)
        dg = [(x[:, 3] + l * noise[:, 3]).numpy() for l in levels]
        ug = []
        state = generator(8, 240).get_state()
        with torch.inference_mode():
            for l in levels:
                y = add_mri_noise(x, l, torch.Generator().set_state(state))
                ug.append(y[:, 3].numpy())
                masks.append((model(y)[:, 0] > 0).numpy())
        np.savez(
            C / f"{p}.npz",
            z=zz,
            t=T,
            q=quality[zz],
            m=np.array(masks).reshape(2, 4, 8, 240, 240),
            f=np.array([dg, ug]),
        )
        print(p, start)


if not set(sys.argv) & {"render", "verify"}:
    screen()
    sys.exit()


def rank():
    candidates = []
    for p in patients:
        if not (C / f"{p}.npz").exists():
            continue
        if np.max(abs(stats[p][:, -1] - stats[p][:, 0])) > 0.10:
            continue
        a = dict(np.load(C / f"{p}.npz"))
        choices = []
        for i, q in enumerate(a["q"]):
            if q == 0:
                continue
            t = a["t"][i]
            m = a["m"][:, :, i]
            d = np.array([[dice(t, b) for b in row] for row in m])
            # Prefer typical absolute performance, paired differences and noise response.
            loss = lambda x: np.abs(x).mean()
            cost = (
                loss(stats[p] - avg)
                + loss(d - avg)
                + 1.45 * loss(np.diff(d - avg, axis=0))
                + 3.5 * loss((d - avg)[:, 3] - (d - avg)[:, 0])
                + 0.85 * loss(np.diff(d, axis=1))
                - 0.31 * q
                - 0.35 * min(0.10, np.count_nonzero(m[0, -1] ^ m[1, -1]) / t.sum())
            )
            choices.append((cost, p, i, int(a["z"][i]), d))
        candidates.append(min(choices))
    return sorted(candidates)


ranked = rank()
if "list" in sys.argv:
    for cost, p, i, z, d in ranked[:15]:
        print(
            round(cost, 3),
            p[-3:],
            z,
            d.round(3).ravel(),
            stats[p][:, [0, -1]].round(3).ravel(),
        )
    sys.exit()
assert (
    len(list(C.glob("BraTS20_Training_*.npz"))) == 47
), "Run the full CPU screen first"
best = ranked[:5]


def verify():
    import torch
    from scipy.ndimage import uniform_filter
    from brats_mri_refiner import load_refiner, add_mri_noise

    torch.backends.cudnn.allow_tf32 = True
    net = load_refiner(ref["baseline_checkpoint"], "cuda")
    print(torch.cuda.get_device_name())
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), (
        O / "verification.csv"
    ).open("w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "patient",
                "sigma",
                "diffusion_3D",
                "reference_D",
                "unet_3D",
                "reference_U",
            ]
        )
        for _, p, i, z, d in best:
            v = np.load(Path(protocol["volumes"]) / (p + ".npy"))
            t = v[:, 4] > 0
            a = dict(np.load(C / f"{p}.npz"))
            for j, l in enumerate(levels):
                s = np.load(D / "scores/test" / f"{p}-sd{l:.2f}.npy")
                m = uniform_filter(s, 3, mode="nearest") > np.float32(0.35)
                g = torch.Generator().manual_seed(17021 + int(p[-3:]))
                parts = []
                for k in range(0, len(v), 8):
                    batch = torch.from_numpy(v[k : k + 8].copy())
                    images = add_mri_noise(batch[:, :4], l, g)
                    if k <= z < k + 8:
                        assert np.array_equal(images[z - k, 3].numpy(), a["f"][1, j, i])
                    parts.append((net(images.cuda())[:, 0] > 0).cpu().numpy())
                u = np.concatenate(parts)
                assert np.array_equal(a["m"][0, j, i], m[z])
                np.save(C / f"{p}-cuda{j}.npy", u[z])
                w.writerow([p, l, dice(t, m), dr[p, l], dice(t, u), ur[p, l]])
                fp.flush()
                print(p, l, dice(t, m) - dr[p, l], dice(t, u) - ur[p, l])
                assert abs(dice(t, m) - dr[p, l]) < 1e-10


if "verify" in sys.argv:
    verify()
    sys.exit()

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

mpl.rcParams.update(
    {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "text.color": "#18232e"}
)
colors = np.array([[0, 210, 102], [255, 44, 46], [30, 101, 255]])


def panel(f, t, m=None):
    lo, hi = np.arcsinh(np.array([-2.4, 7.2]) / 1.5)
    gray = np.clip((np.arcsinh(f / 1.5) - lo) / (hi - lo), 0, 1) * 255
    gray[f == 0] = 0
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    if t is not None:
        if m is None:
            m = t
        for b, c in zip([t & m, m & ~t, t & ~m], colors):
            rgb[b] = 0.32 * rgb[b] + 0.68 * c
    return rgb.astype("uint8").transpose(1, 0, 2)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))

    def txt(x, y, s, size=9, bold=False, align="center", **kw):
        fig.text(
            x / w,
            1 - y / h,
            s,
            ha=align,
            va="center",
            fontsize=size,
            weight="bold" if bold else "normal",
            **kw,
        )

    def draw(x, y, b, img, score=None):
        ax = fig.add_axes([x / w, 1 - (y + b) / h, b / w, b / h])
        ax.imshow(img, interpolation="nearest")
        ax.set_axis_off()
        if score is not None:
            fig.add_artist(
                Rectangle(
                    (x / w, 1 - (y + b + 0.17) / h),
                    b / w,
                    0.18 / h,
                    color="black",
                    lw=0,
                )
            )
            txt(
                x + b * 0.5,
                y + b + 0.065,
                f"2D Dice  {score:.3f}",
                8.3,
                True,
                color="white",
                bbox=dict(facecolor="black", edgecolor="none", pad=1.5),
            )

    def legend(y):
        for x, c, label in zip(
            [0.115, 0.45, 0.70],
            colors,
            ["Ground truth / true positive", "False positive", "False negative"],
        ):
            fig.add_artist(
                Rectangle((x, (h - y - 0.047) / h), 0.094 / w, 0.094 / h, color=c / 255)
            )
            txt(x * w + 0.14, y, label, 8.5, False, "left")

    return fig, txt, draw, legend


def render():
    audit = rows(O / "verification.csv")
    assert len(audit) == 20 and {(r["patient"], float(r["sigma"])) for r in audit} == {
        (b[1], l) for b in best for l in levels
    }
    for row in audit:
        assert abs(float(row["diffusion_3D"]) - float(row["reference_D"])) < 1e-10
        assert abs(float(row["unet_3D"]) - float(row["reference_U"])) < 0.001
    main, mt, md, ml = canvas(8, 7.98)
    sheet, st, sd, sl = canvas(11, 12.6)
    for j, l in enumerate(levels):
        mt(2.06 + j * 1.68, 0.18, f"σ = {l:.2f}", 11, True)
        st(4.14 + j * 1.93, 0.21, f"σ = {l:.2f}", 11, True)
    for j, label in enumerate(
        [
            "Input MRI\n(FLAIR)",
            "Ground truth",
            "Conditional\ndiffusion\n(80k)",
            "Standalone\nU-Net",
        ]
    ):
        mt(0.605, 1.17 + 1.68 * j + 0.17 * (j == 3), label, 9.7, True)
    mt(
        4,
        7.80,
        "Rows 1–3 show the diffusion input. Noise fields differ between models at matched nonzero σ.",
        8,
    )
    ml(7.55)
    st(1.46, 0.21, "Axial FLAIR and reference", 10, True)
    sl(12.14)
    st(
        5.5,
        12.42,
        "Scores are 2D whole-tumor Dice. Within each pair, diffusion is on the left and U-Net on the right. Each overlay uses its own input.",
        8.8,
    )
    data = []
    for r, (_, p, i, z, _) in enumerate(best):
        a = dict(np.load(C / f"{p}.npz"))
        t = a["t"][i]
        f = a["f"][:, :, i]
        m = a["m"][:, :, i].copy()
        for j in range(4):
            m[1, j] = np.load(C / f"{p}-cuda{j}.npy")
        # Tight square view with a margin around all anatomy and predictions.
        support = (f[0, 0] != 0) | t | m.any((0, 1))
        coords = np.argwhere(support)
        lo, hi = coords.min(0), coords.max(0) + 1
        size = min(240, max(hi - lo) + 20)
        x, y = np.clip((lo + hi - size) // 2, 0, 240 - size)
        crop = np.s_[y : y + size, x : x + size]
        top = 0.43 + 2.32 * r
        st(0.13, top + 0.12, f"{r+1}   {p}", 10, True, "left")
        st(
            0.13,
            top + 0.375,
            f"z = {z}    ·    {t.sum():,} tumor pixels",
            9,
            False,
            "left",
        )
        sd(0.13, top + 0.63, 1.35, panel(f[0, 0], None)[crop])
        sd(1.51, top + 0.63, 1.35, panel(f[0, 0], t)[crop])
        for j, l in enumerate(levels):
            scores = [dice(t, b) for b in m[:, j]]
            data.append([r + 1, p, z, t.sum(), l, *scores])
            if r == 0:
                for k, g in enumerate([None, t]):
                    md(1.23 + 1.68 * j, 0.34 + 1.68 * k, 1.66, panel(f[0, j], g)[crop])
            for k, name in enumerate(["Diffusion", "U-Net"]):
                img = panel(f[k, j], t, m[k, j])[crop]
                if r == 0:
                    md(1.23 + 1.68 * j, 3.70 + 1.85 * k, 1.66, img, scores[k])
                xx = 3.19 + 1.93 * j + 0.94 * k
                st(xx + 0.46, top + 0.14, name, 8.6, True)
                sd(xx, top + 0.32, 0.925, img)
                st(xx + 0.46, top + 1.39, f"{scores[k]:.3f}", 9.2, True)
                # Error detail uses the same tumor-centered field in every column.
                center = np.argwhere(t)
                side = int(max(np.ptp(center, axis=0)) + 22)
                u, v = np.clip(
                    (center.min(0) + center.max(0) - side) // 2, 0, 240 - side
                )
                sd(
                    xx + 0.12,
                    top + 1.54,
                    0.685,
                    panel(f[k, j], t, m[k, j])[v : v + side, u : u + side],
                )
        st(1.5, top + 2.13, "Bottom insets show the tumor region", 8)
    with (O / "slices.csv").open("w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "rank",
                "patient",
                "z_zero_based",
                "tumor_pixels",
                "sigma",
                "diffusion_dice_2d",
                "unet_dice_2d",
            ]
        )
        w.writerows(data)
    caption = (
        f"Whole-tumor segmentation in BraTS 2020 ({best[0][1]}, zero-based axial slice {best[0][3]}). "
        "Columns show increasing Gaussian noise in standardized four-channel MRI. Rows show FLAIR, the reference mask, conditional diffusion (80,000 updates), and standalone U-Net (600 updates). "
        "Green marks the reference tumor or true positives, red false positives, and blue false negatives. "
        "Rows 1–3 use the diffusion FLAIR image. The U-Net overlay uses its own FLAIR input at the same noise level. "
        "Dice scores measure 2D slice overlap.\n"
    )
    (O / "caption.txt").write_text(caption)
    results = (
        f"Both models retained the main tumor region through σ = 0.50. At the highest noise level, the diffusion model missed more of the anterior tumor margin. "
        f"From σ = 0 to 0.50, slice Dice decreased from {data[0][-2]:.3f} to {data[3][-2]:.3f} for diffusion and from {data[0][-1]:.3f} to {data[3][-1]:.3f} for U-Net. "
        f"This slice had higher overlap than the cohort average, but the changes were similar in magnitude to the declines in mean 3D Dice across 49 patients "
        f"({avg[0,0]:.3f} to {avg[0,-1]:.3f} for diffusion and {avg[1,0]:.3f} to {avg[1,-1]:.3f} for U-Net).\n"
    )
    (O / "results.txt").write_text(results)
    main.savefig(O / "comparison.pdf", dpi=600)
    main.savefig(O / "comparison.png", dpi=600)
    sheet.savefig(O / "candidates.png", dpi=300)
    for fig, name in [(main, "comparison"), (sheet, "candidates")]:
        fig.savefig(O / (name + "-preview.png"), dpi=125)


render()
