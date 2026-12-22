"""Recalculate key ENCORE statistics from the accompanying Excel files.

Run with Python 3.11 and NumPy 1.26.4. The script reads only the original
worksheets in these workbooks and does not use Excel or any rendering assets.
"""
from pathlib import Path
from collections import defaultdict
from statistics import mean, median
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np

folder = Path(__file__).resolve().parent


def read(book, sheet):
    """Read a rectangular table in a supplied workbook, retaining blanks."""
    with ZipFile(folder / f"Source_Data_{book}.xlsx") as f:
        names = [s.get("name") for s in ET.fromstring(f.read("xl/workbook.xml")).findall(".//{*}sheet")]
        strings = ["".join(t.text or "" for t in s.iterfind(".//{*}t"))
                   for s in ET.fromstring(f.read("xl/sharedStrings.xml"))]
        xml = ET.fromstring(f.read(f"xl/worksheets/sheet{names.index(sheet) + 1}.xml"))
    # These data tables have fewer than 26 columns. A blank cell may be omitted in XML.
    rows = []
    for row in xml.findall(".//{*}row"):
        cells = {}
        for c in row.findall("{*}c"):
            v = c.findtext("{*}v")
            if v:
                cells[ord(c.get("r")[0]) - ord("A")] = strings[int(v)] if c.get("t") == "s" else (v if c.get("t") == "str" else float(v))
        if not rows:
            width = max(cells) + 1
        rows.append([cells.get(j) for j in range(width)])
    return rows[1:]


def check(value, target):
    if not np.allclose(value, target, rtol=1e-8, atol=1e-7):
        raise ValueError(f"Recalculated {value}, expected {target}")


def reduction(test, reference):
    return 100 * (1 - test / reference)


def group(rows, key):
    out = defaultdict(list)
    for row in rows:
        out[key(row)].append(row)
    return out


def by_asset(rows, asset_col, gain):
    groups = group(rows, lambda row: row[asset_col])
    return [mean(gain(row) for row in groups[asset]) for asset in sorted(groups)]


def fig3_avatar_draws():
    """Replay the nominal-budget bootstrap in the original comparison order."""
    rng = np.random.default_rng(0)
    draws = {}
    for rep, control in (("HRAvatar", "relighting"), ("HRAvatar", "animation"),
                         ("GaussianAvatars", "animation")):
        # Four consecutive blocks covered U, P and two auxiliary comparisons.
        # Only the first two enter Fig. 3. All four advance the same random stream.
        indices = rng.integers(7, size=(4, 20_000, 7))
        for ref, block in zip(("U", "P"), indices[:2]):
            draws[rep, control, "GSCodec-based", ref] = block
    return draws


def pairing_results(book, panel):
    """Average MAEs within a file before taking the L versus E reduction."""
    raw = read(book, panel + " Observations")
    observations = group(raw, lambda r: (r[0], r[2], r[3], r[4]))
    def rank(light, animation):
        if light == animation == 0:
            return "Same depths"
        if light > 0 and animation < 0:
            return "Reversal"
        if light < 0 and animation > 0:
            return "Opposite reversal"
        return "L wins both" if light > 0 else "E wins both"

    def classify(values):
        ll, el, la, ea = values
        l, a = reduction(ll, el), reduction(la, ea)
        return l, a, rank(l, a)

    view_scores = {}
    images = {}
    for b, _, name, yaw, light, expr, label, animation in read(book, panel + " Viewpoints"):
        key = (b, name, yaw)
        image_rows, lights, expressions = [observations[key + (c,)]
                                           for c in ("Image", "Relighting", "Animation")]
        check([len(image_rows), len(lights), len(expressions)], [10, 5, 20])
        scores = [mean(r[j] for r in subset) for subset in (lights, expressions) for j in (9, 10)]
        ll, el, la, ea = scores
        check([reduction(ll, el), reduction(ea, la), reduction(la, ea)], [light, expr, animation])
        if classify(scores)[2] != label:
            raise ValueError(f"Ranking mismatch for {name} at {b:g} bits, yaw {yaw:g}")
        view_scores[key] = scores
        images[key] = {tuple(r[4:9]): r[9] for r in image_rows + lights}

    ranks = read(book, panel + " Rankings")
    for budget, rows in group(ranks, lambda r: r[0]).items():
        reversals = consistent = 0
        for _, _, name, label, agreement, light, animation, _, bl, be in rows:
            by_view = [s for (b, u, y), s in view_scores.items() if (b, u) == (budget, name)]
            check(len(by_view), 5)
            l, a, result = classify([mean(x) for x in zip(*by_view)])
            check([l, a], [light, animation])
            if result != label or (result == "Same depths") != (bl == be):
                raise ValueError(f"Unexpected ranking for {name} at {budget:g} bits")
            n = sum(classify(z)[2] == result for z in by_view)
            check(n, agreement)
            if result == "Reversal":
                reversals += 1
                consistent += int(n == 5)
        print(f"{panel}   {budget:g} bits per Gaussian: {reversals}/{len(rows)} reversals, "
              f"{consistent} held at all five views.")
    return images


def paired_images():
    images = pairing_results("Fig2", "2b")
    extended = pairing_results("Extended_Data_Fig1", "ED1")
    if images != {k: v for k, v in extended.items() if k[0] == 176}:
        raise ValueError("The middle budget differs between Fig. 2 and Extended Data Fig. 1")
    identity, = [r[2] for r in read("Fig2", "2b Rankings") if r[1] == 5]
    full = {r[1]: r[6:9] for r in read("Fig2", "2d Regions") if r[0] == "full"}
    a, b = "quadrangle_cloudy", "story_studio_01"
    pairs = read("Fig2", "2c Pairs")
    count = 0
    for yaw, frame, *x in pairs:
        l, image = x[3::2], x[4::2]
        gains = [reduction(v, w) for v, w in zip(l, image)]
        check(gains, x[:3])
        records = images[176, identity, yaw]
        check(l, [records["Image", a, frame, None, None], records["Image", b, frame, None, None],
                  records["Relighting", a, frame, b, frame]])
        count += int(gains[0] < 0 and gains[1] < 0 and gains[2] > 0)
        if yaw == 10 and frame == 211:
            check(l, full["L"])
            check(image, full["I"])
    check([len(pairs), count], [25, 25])
    print(f"Fig. 2c,d   File I wins on both images and file L wins on the change in {count}/{len(pairs)} pairs.")


def intervention_results(ga, shifts):
    """Fig. 5d is a ratio of differences of group means, with extra storage allowed."""
    errors = group(read("Fig5", "5d Paired errors"), lambda r: r[0])
    base = {(r[4], r[6]): (r[12], r[11]) for r in ga}
    interventions = {r[0]: r[1:] for r in read("Fig5", "5d Interventions")}
    labels = ["Constant colour", "Position", "Rotation", "Geometry and opacity"]
    for j, budget in enumerate((472, 590, 708)):
        rows = errors[budget]
        delta = {r[1]: r[3:7] for r in shifts["GaussianAvatars", budget]}
        check(len({r[1] for r in rows}), 7)
        for r in rows:
            check(r[2:4], base[r[1], budget])
            changes = delta[r[1]]
            check(r[9:12], [changes[0], changes[1], sum(changes)])
            if budget < 708:
                check(r[8], r[10])
        image, response, *modified = [mean(x) for x in zip(*(r[2:8] for r in rows))]
        recovery = [100 * (image - m) / (image - response) for m in modified]
        check(recovery, [interventions[name][j] for name in labels])
        print(f"Fig. 5d   {budget} bits: geometry and opacity recovered {recovery[-1]:.1f}%.")


def example_maps():
    """Compare single-edit map means with the full-frame measurements in Fig. 3c."""
    errors = {}
    for rep, asset, control, yaw, start, end, encoder, method, recorded, n, crop, m, outside, full in read("Fig3", "3c Avatar errors"):
        check(n + m, 512 * 512)
        value = (n * crop + m * outside) / (n + m)
        np.testing.assert_allclose([full, recorded], value, rtol=1e-8, atol=1e-14)
        errors[rep, asset, encoder, method] = value
    for scene, engine, level, method, view, light, packet, recorded, full, diff in read("Fig3", "3c Scene errors"):
        np.testing.assert_allclose(full, recorded, rtol=1e-8, atol=1e-14)
        errors["R3DG", scene, {"gs": "GSCodec-based", "draco": "Draco"}[engine], method] = full
    for rep, asset in (("HRAvatar", "nf_01"), ("R3DG", "jugs"), ("GaussianAvatars", "obama")):
        for encoder in ("GSCodec-based", "Draco"):
            p, r = (errors[rep, asset, encoder, method] for method in ("P", "R"))
            print(f"Fig. 3c   {rep} {encoder}   full-frame MAE P {p:.6g}, R {r:.6g}, reduction {reduction(r, p):.2f}%")


def preset_two():
    """Supplementary Note 3 uses only the identities that fit at preset 2."""
    rows = read("Supplementary_Tables", "Note 3 L-GSC preset 2")
    matched = []
    for asset, preset, limit, six_bit, status, size, ref, test, gain in rows:
        if preset != 2 or status != ("Matched" if six_bit <= limit else "Unmatched"):
            raise ValueError(f"Inconsistent preset or match status for {asset}")
        if status == "Unmatched":
            if any(x is not None for x in (size, test, gain)):
                raise ValueError(f"Unmatched identity {asset} has a paired result")
            continue
        if size > limit:
            raise ValueError(f"ENCORE exceeds the preset 2 limit for {asset}")
        check(reduction(test, ref), gain)
        matched.append((ref, test))
    check([len(rows), len(matched)], [7, 3])
    ref, test = map(mean, zip(*matched))
    print(f"Note 3   GaussianAvatars preset 2, {len(matched)}/{len(rows)} matched. "
          f"Mean animation response MAE   L-GSC {ref:.7f}, ENCORE {test:.7f}.")


def main():
    trials = read("Fig1", "1c Trials")
    for attr, symbol, value in read("Fig1", "1c Sensitivity"):
        v = by_asset([r for r in trials if r[1] == attr], 0, lambda r: r[5] / r[4])
        check(mean(v), value)
    print("Fig. 1c   Recalculated sensitivities for seven attribute groups.")

    paired_images()

    fig3_pairs = group(read("Fig3", "3ab Pairs"), lambda r: tuple(r[:4]))
    estimates = group(read("Fig3", "3ab Asset means"), lambda r: tuple(r[:4]))
    avatar_draws = fig3_avatar_draws()
    for key, rows in fig3_pairs.items():
        v = by_asset(rows, 4, lambda r: reduction(r[8], r[7]))
        recorded = {r[4]: r[5] for r in estimates[key]}
        check(v, [recorded[a] for a in sorted(recorded)])
        rep, _, encoder, _ = key
        if rep != "R3DG" and encoder == "GSCodec-based":
            draws = np.asarray(v)[avatar_draws[key]].mean(axis=1)
        else:
            seed = 20261209 if rep == "R3DG" else 42
            draws = np.random.default_rng(seed).choice(v, (20_000, len(v))).mean(axis=1)
        stats = [mean(v), *np.percentile(draws, [2.5, 97.5])]
        check([r[6:9] for r in estimates[key]], stats)
    print(f"Fig. 3   Recalculated {len(fig3_pairs)} group means and 95% bootstrap intervals from paired MAEs.")
    example_maps()

    files = read("Fig4", "4c Pairs")
    pairs = group(files, lambda r: (r[0], r[2]))
    for ref, asset, light, anim in read("Fig4", "4c Identities"):
        rows = pairs[ref, asset]
        check([mean(reduction(r[j + 1], r[j]) for r in rows) for j in (5, 8)], [light, anim])
    print(f"Fig. 4c   Recalculated relighting and animation gains for {len(pairs)} identity and reference combinations.")

    references = {"GSCodec fixed": "GSCodec (fixed precision)", "ENCORE": "GSCodec (fixed precision)",
                  "FCGS": "FC-GS (adapted)", "Qualcomm L-GSC": "L-GSC (level 0)"}
    points = group(files, lambda r: (r[0], r[1]))
    for method, setting, size, light, animation in read("Fig4", "4ab Curves"):
        rr = points[references[method], setting]
        offset = int(method == "ENCORE")
        check(len(rr), 7)
        mb, rel, anim = [mean(r[q+offset] for r in rr) for q in (3, 5, 8)]
        check([mb / 1e6, rel, anim], [size, light, animation])
    print("Fig. 4a,b   Recalculated both curves for each method from paired files.")

    book = "Supplementary_Tables"
    preset_two()
    paired = group(read(book, "S2 Paired errors"), lambda r: tuple(r[:4]))
    fig5 = {tuple(r[:3]): r[3:6] for r in read("Fig5", "5a Calibration")}
    for row in read(book, "S2 Fidelity"):
        key = tuple(row[:4])
        rows = paired[key]
        check(len(rows), row[4])
        for j, target in [(14, 6), (11, 9)]:
            available = [r for r in rows if r[j] is not None and r[j + 1] is not None]
            check(len(available), row[5 if j == 14 else 4])
            if len(available) < len(rows):
                if row[target] is not None:
                    raise ValueError("Unexpected estimate from incomplete image data")
                continue
            v = by_asset(rows, 4, lambda r: reduction(r[j], r[j+1]))
            rng = np.random.default_rng(int(row[13]))
            draws = rng.choice(v, (int(row[12]), len(v))).mean(axis=1)
            check([mean(v), *np.percentile(draws, [2.5, 97.5])], row[target:target+3])
            if j == 11 and key[0] == "a":
                check([mean(v), *np.percentile(draws, [2.5, 97.5])], fig5[key[1:]])
        print(f"Table S2   {' '.join(key)}: image {row[6]:.2f}%, response {row[9]:.2f}%")

    # The same R3DG response files enter both comparisons. The cap includes
    # the environment data for the response file and each reference file.
    scenes = paired["a", "R3DG", "relighting", "Draco"]
    limits = {(r[4], r[6]): r[11] for r in scenes}
    check(len(limits), 24)
    if any(max(r[9], r[10]) > r[6] for r in scenes):
        raise ValueError("R3DG file exceeds its Draco budget in Table S2")
    for ref in ("P", "fixed"):
        rows = fig3_pairs["R3DG", "relighting", "Draco", ref]
        if sorted((r[4], r[5]) for r in rows) != sorted(limits):
            raise ValueError(f"R3DG Draco limits differ between Fig. 3 ({ref}) and Table S2")
        for r in rows:
            check(r[8], limits[r[4], r[5]])
    print(f"Fig. 3b and Table S2   Matched {len(limits)} R3DG Draco full file limits and response MAEs for both references.")

    # Supplementary Note 4 tests each light condition separately.
    lights = [r for key, rows in paired.items() if key[2] == "relighting" for r in rows]
    for r in lights:
        original_r, original_i, new_r, new_i = r[17:21]
        check([(original_r + new_r) / 2, (original_i + new_i) / 2], r[14:16])
    hr = paired["a", "HRAvatar", "relighting", "GSCodec"]
    count = sum(r[11] < r[12] and r[17] > r[18] and r[19] > r[20] for r in hr)
    check([len(lights), len(hr), count], [90, 21, 7])
    print(f"Note 4   Verified {len(lights)} relighting pairs. In {count}/{len(hr)} HRAvatar GSCodec pairs, R reduced response MAE despite higher image MAE under the original light and on average over new lights.")

    # Compute the per-identity means directly from the S2a response MAEs.
    animation = [group(paired["a", rep, "animation", encoder], lambda r: r[4])
                 for encoder in ("GSCodec", "Draco")
                 for rep in ("GaussianAvatars", "HRAvatar")]
    common = sorted(set.intersection(*(set(data) for data in animation)))
    shared = read(book, "S2 Shared identities")
    if len(common) != 5 or sorted(r[0] for r in shared) != common:
        raise ValueError("Shared identities do not match the S2a test sets")
    gains = []
    for asset, *reported in sorted(shared):
        rows = [data[asset] for data in animation]
        if any(len({r[6] for r in group_rows}) != 3 or len(group_rows) != 3 for group_rows in rows):
            raise ValueError(f"Expected three budgets per encoder and representation for {asset}")
        values = [mean(reduction(r[11], r[12]) for r in group_rows) for group_rows in rows]
        check(values, reported)
        gains.append(values)
    for j, encoder in ((0, "GSCodec"), (2, "Draco")):
        ga, hr = np.mean(gains, axis=0)[j:j+2]
        larger = sum(row[j] > row[j+1] for row in gains)
        check(larger, len(common))
        print(f"Note 4   {encoder}: GaussianAvatars {ga:.1f}% vs HRAvatar {hr:.1f}%, "
              f"larger reduction in GaussianAvatars for {larger}/{len(common)} shared identities.")

    shifts = group(read("Fig5", "5c Reassignment"), lambda r: (r[0], r[2]))
    columns = ["Position", "Rotation", "Scale", "Opacity", "Albedo", "Roughness",
               "Reflectance", "DC colour", "Higher-order colour"]
    for rep, attr, _, budget, n, bits, pp in read("Fig5", "5bc Attributes"):
        rows = shifts[rep, budget]
        delta = mean(r[3 + columns.index(attr)] for r in rows)
        check([len(rows), delta, 100 * delta / budget], [n, bits, pp])
    for rep, level, budget, n, target in read("Fig5", "5c Medians"):
        rows = shifts[rep, budget]
        v = [100 * sum(max(x, 0) for x in r[3:12]) / budget for r in rows]
        check(median(v), target)
    ga = paired["a", "GaussianAvatars", "animation", "GSCodec"]
    intervention_results(ga, shifts)
    response = {(r[4], r[6]): reduction(r[11], r[12]) for r in ga}
    for row in read(book, "S3 Colour allocation"):
        identity = row[0]
        for i, budget in enumerate((472, 590, 708)):
            v, = [r for r in shifts["GaussianAvatars", budget] if r[1] == identity]
            check([-v[11], sum(v[3:7]), response[identity, budget]], [row[1], row[2+i], row[5+i]])
        check(mean(row[5:8]), row[8])
    print("Fig. 5c and Supplementary Table 3   Recalculated median shares, bit allocation changes and animation gains.")

    pairs = group(read("Extended_Data_Fig2", "ED2 Pairs"), lambda r: tuple(r[:3]))
    for row in read("Extended_Data_Fig2", "ED2 Delivery"):
        values = by_asset(pairs[tuple(row[:3])], 3, lambda r: reduction(r[8], r[7]))
        draws = np.random.default_rng(1711).choice(values, (20000, len(values))).mean(axis=1)
        check([mean(values), *np.percentile(draws, [2.5, 97.5])], row[5:8])
    print("ED Fig. 2   Recalculated all nine delivery estimates and intervals.")

    first = group(read("Table1", "Relighting and animation"), lambda r: (r[0], r[2], r[1]))
    views = group(read("Table1", "Viewpoint pairs"), lambda r: (r[0], r[1], "Viewpoint change"))
    rows = read("Table1", "Controls")
    reported = {tuple(r[:3]): r for r in read("Table1", "Reported estimates")}
    start = {"Relighting": 5, "Animation": 8, "Viewpoint change": 11}
    for row in rows:
        key = tuple(row[1:4])
        data, col = (views[key], 2) if key in views else (first[key], 3)
        v = by_asset(data, col, lambda r: reduction(r[-2], r[-3]))
        check([len(v), len(data)], [row[4], row[6]])
        draws = np.random.default_rng(20261215).choice(v, (50_000, len(v))).mean(axis=1)
        stats = [mean(v), *np.percentile(draws, [2.5, 97.5])]
        check(stats, row[11:14])
        j = start[row[3]]
        check(stats, reported[tuple(row[:3])][j:j + 3])
    limits = [("Fig. 4", files, 3), ("Table 1", read("Table1", "Relighting and animation"), 5),
             ("Table 1 views", read("Table1", "Viewpoint pairs"), 4),
             ("ED Fig. 2", read("Extended_Data_Fig2", "ED2 Pairs"), 5)]
    for label, records, col in limits:
        if any(r[col+1] > r[col] for r in records):
            raise ValueError(f"{label}: an ENCORE file exceeds its paired limit")
    print(f"Table 1   Recalculated all {len(rows)} control comparisons and their 95% bootstrap intervals.")
    print("Verified file size limits for Fig. 4, Table 1 and Extended Data Fig. 2.")


if __name__ == "__main__":
    main()

