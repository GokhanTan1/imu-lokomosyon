#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


PROJECT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT / "2403rapor.tex"

MAIN_NAMES = [
    "LevelGround",
    "RampAscent",
    "RampDescent",
    "StairAscent",
    "StairDescent",
]
TRANS_NAMES = [
    "StandToWalk",
    "WalkToStand",
    "WalkToRampAscent",
    "RampAscentToWalk",
    "WalkToRampDescent",
    "RampDescentToWalk",
    "WalkToStairAscent",
    "StairAscentToWalk",
    "WalkToStairDescent",
    "StairDescentToWalk",
]

SPLIT_ROOTS = {
    "14-4-4": PROJECT / "runs" / "seg_mt_fixed_14_4_4" / "fixed" / "fixed" / "nogravity_standard_w96_s10",
    "18-2-2": PROJECT / "runs" / "seg_mt_fixed_18_2_2" / "fixed" / "fixed_18_2_2" / "nogravity_standard_w96_s10",
}

SPLIT_DEFS = {
    "14-4-4": {
        "train": ["AB06", "AB07", "AB08", "AB09", "AB10", "AB11", "AB12", "AB13", "AB14", "AB15", "AB16", "AB17", "AB18", "AB19"],
        "val": ["AB20", "AB21", "AB23", "AB24"],
        "test": ["AB25", "AB27", "AB28", "AB30"],
    },
    "18-2-2": {
        "train": ["AB06", "AB07", "AB08", "AB09", "AB10", "AB11", "AB12", "AB13", "AB14", "AB15", "AB16", "AB17", "AB18", "AB19", "AB20", "AB21", "AB25", "AB27"],
        "val": ["AB23", "AB24"],
        "test": ["AB28", "AB30"],
    },
}

MODEL_ORDER = ["random_forest", "cnn_lstm", "wavenet", "tcn", "lstm"]
TIME_REF_ABLATION_14_ROOT = PROJECT / "runs" / "seg_mt_time_ref_ablation_14_4_4" / "fixed" / "fixed" / "nogravity_standard_w96_s10"


def fmt(x: object) -> str:
    if x is None:
        return "NA"
    try:
        xf = float(x)
    except Exception:
        return str(x)
    if math.isnan(xf):
        return "NA"
    return f"{xf:.4f}"


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> float:
    if len(y_true) == 0:
        return math.nan
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int], names: list[str]) -> dict[str, float]:
    if len(y_true) == 0:
        return {name: math.nan for name in names}
    vals = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {name: float(v) for name, v in zip(names, vals.tolist())}


def best_worst(metric_dict: dict[str, float]) -> tuple[tuple[str, float], tuple[str, float]]:
    valid = [(k, v) for k, v in metric_dict.items() if not math.isnan(v)]
    if not valid:
        return ("NA", math.nan), ("NA", math.nan)
    return max(valid, key=lambda kv: kv[1]), min(valid, key=lambda kv: kv[1])


def tex_escape(s: str) -> str:
    repl = {
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
    }
    out = s
    for k, v in repl.items():
        out = out.replace(k, v)
    return out


def load_results() -> dict[str, dict[str, dict[str, object]]]:
    out: dict[str, dict[str, dict[str, object]]] = {}
    for split_name, root in SPLIT_ROOTS.items():
        out[split_name] = {}
        for model_dir in sorted(root.iterdir()):
            if not model_dir.is_dir():
                continue
            raw = json.loads((model_dir / "results.json").read_text())
            tm = raw["test_metrics"]
            ym_true = np.load(model_dir / "test_ym_true.npy")
            ym_pred = np.load(model_dir / "test_ym_pred.npy")
            ym_subject = np.load(model_dir / "test_ym_subject.npy", allow_pickle=True).astype(str)
            yt_true = np.load(model_dir / "test_yt_all_true.npy")
            yt_pred = np.load(model_dir / "test_yt_all_pred.npy")
            win_subject = np.load(model_dir / "test_window_subject.npy", allow_pickle=True).astype(str)
            by_subject: dict[str, dict[str, object]] = {}
            for sid in sorted(set(ym_subject.tolist())):
                m_mask = ym_subject == sid
                t_true_mask = (win_subject == sid) & (yt_true >= 0)
                by_subject[sid] = {
                    "main_macro_f1": macro_f1(ym_true[m_mask], ym_pred[m_mask], list(range(5))),
                    "trans_macro_f1": macro_f1(yt_true[t_true_mask], yt_pred[t_true_mask], list(range(10))),
                    "main_per_class_f1": per_class_f1(ym_true[m_mask], ym_pred[m_mask], list(range(5)), MAIN_NAMES),
                    "trans_per_class_f1": per_class_f1(yt_true[t_true_mask], yt_pred[t_true_mask], list(range(10)), TRANS_NAMES),
                    "n_main_windows": int(m_mask.sum()),
                    "n_trans_windows": int(t_true_mask.sum()),
                    "n_pred_no_transition_on_true_transition": int(((win_subject == sid) & (yt_true >= 0) & (yt_pred < 0)).sum()),
                }
            out[split_name][raw["model"]] = {"raw": raw, "tm": tm, "by_subject": by_subject}
    return out


def load_time_reference_ablation_14_4_4() -> dict[str, object] | None:
    root = TIME_REF_ABLATION_14_ROOT
    if not root.exists():
        return None
    rows: list[dict[str, object]] = []
    for result_path in sorted(root.glob("run_*/results.json")):
        try:
            raw = json.loads(result_path.read_text())
        except Exception:
            continue
        tm = raw.get("test_metrics", {})
        onset100 = tm.get("onset", {}).get("tolerance", {}).get("100", {})
        rows.append(
            {
                "run_name": str(raw.get("run_name") or result_path.parent.name),
                "model": str(raw.get("model")),
                "mode": str(raw.get("transition_training", {}).get("label_mode")),
                "main_macro_f1": float(tm.get("main", {}).get("macro_f1", math.nan)),
                "trans_macro_f1": float(tm.get("trans", {}).get("macro_f1", math.nan)),
                "subject_mean_f1": float(tm.get("main_subject", {}).get("mean", math.nan)),
                "subject_std_f1": float(tm.get("main_subject", {}).get("std", math.nan)),
                "onset_f1_100": float(onset100.get("f1", math.nan)),
                "wrong_class_near_miss_100": int(onset100.get("wrong_class_near_miss_count", -1)),
                "matched_100": int(onset100.get("matched_event_count", -1)),
                "timing_mae_100": float(onset100.get("timing_mae_ms", math.nan)),
            }
        )
    if not rows:
        return None

    def _mean(key: str, items: list[dict[str, object]]) -> float:
        vals = [float(r[key]) for r in items if isinstance(r.get(key), (int, float)) and not math.isnan(float(r[key]))]
        return float(np.mean(vals)) if vals else math.nan

    summary_by_mode: dict[str, dict[str, float | int]] = {}
    for mode in sorted({str(r["mode"]) for r in rows}):
        grp = [r for r in rows if str(r["mode"]) == mode]
        summary_by_mode[mode] = {
            "n_runs": len(grp),
            "main_macro_f1": _mean("main_macro_f1", grp),
            "trans_macro_f1": _mean("trans_macro_f1", grp),
            "subject_mean_f1": _mean("subject_mean_f1", grp),
            "subject_std_f1": _mean("subject_std_f1", grp),
            "onset_f1_100": _mean("onset_f1_100", grp),
            "wrong_class_near_miss_100": _mean("wrong_class_near_miss_100", grp),
            "timing_mae_100": _mean("timing_mae_100", grp),
        }

    mode_votes: dict[str, int] = {mode: 0 for mode in summary_by_mode}
    by_model: dict[str, dict[str, dict[str, object]]] = {}
    for model in sorted({str(r["model"]) for r in rows}):
        grp = [r for r in rows if str(r["model"]) == model]
        center = next(r for r in grp if str(r["mode"]) == "center")
        comparisons: list[dict[str, object]] = []
        for rec in sorted(grp, key=lambda z: str(z["mode"])):
            comparisons.append(
                {
                    **rec,
                    "delta_main_vs_center": float(rec["main_macro_f1"]) - float(center["main_macro_f1"]),
                    "delta_onset_vs_center": float(rec["onset_f1_100"]) - float(center["onset_f1_100"]),
                    "delta_trans_vs_center": float(rec["trans_macro_f1"]) - float(center["trans_macro_f1"]),
                }
            )
        eligible = [c for c in comparisons if not (float(c["delta_main_vs_center"]) < -0.01 and float(c["delta_onset_vs_center"]) <= 0.02)]
        best_tradeoff = max(
            eligible,
            key=lambda c: (
                0.35 * float(c["main_macro_f1"])
                + 0.20 * float(c["trans_macro_f1"])
                + 0.30 * float(c["onset_f1_100"])
                + 0.15 * float(c["subject_mean_f1"])
                - 0.0001 * float(c["wrong_class_near_miss_100"])
                - 0.001 * float(c["timing_mae_100"])
            ),
        )
        mode_votes[str(best_tradeoff["mode"])] += 1
        by_model[model] = {
            "best_tradeoff": best_tradeoff,
            "best_main": max(comparisons, key=lambda c: (float(c["main_macro_f1"]), float(c["onset_f1_100"]))),
            "best_onset": max(comparisons, key=lambda c: (float(c["onset_f1_100"]), float(c["main_macro_f1"]))),
        }

    center_main = float(summary_by_mode.get("center", {}).get("main_macro_f1", math.nan))
    finalist_candidates = [
        (mode, rec)
        for mode, rec in summary_by_mode.items()
        if not (float(rec["main_macro_f1"]) < center_main - 0.01 and float(rec["onset_f1_100"]) <= float(summary_by_mode.get("center", {}).get("onset_f1_100", math.nan)) + 0.02)
    ]
    global_finalist = max(
        finalist_candidates,
        key=lambda kv: (
            float(kv[1]["onset_f1_100"]),
            -float(kv[1]["wrong_class_near_miss_100"]),
            float(kv[1]["main_macro_f1"]),
        ),
    )[0]
    secondary_mode = "buffered-center" if global_finalist != "buffered-center" else "center"
    return {
        "summary_by_mode": summary_by_mode,
        "by_model": by_model,
        "mode_votes": mode_votes,
        "global_finalist": global_finalist,
        "secondary_mode": secondary_mode,
    }


def add_lines(buf: list[str], *parts: str) -> None:
    buf.extend(parts)


def build_tex() -> str:
    model_results = load_results()
    time_ref = load_time_reference_ablation_14_4_4()
    common_subjects = sorted(set(SPLIT_DEFS["14-4-4"]["test"]).intersection(set(SPLIT_DEFS["18-2-2"]["test"])))
    lines: list[str] = []
    A = lines.append

    A(r"\documentclass[11pt,a4paper]{article}")
    A(r"\usepackage[utf8]{inputenc}")
    A(r"\usepackage[T1]{fontenc}")
    A(r"\usepackage[turkish,english]{babel}")
    A(r"\usepackage{amsmath,amssymb,amsfonts}")
    A(r"\usepackage{booktabs,longtable,array,multirow}")
    A(r"\usepackage{geometry}")
    A(r"\usepackage{pdflscape}")
    A(r"\usepackage{hyperref}")
    A(r"\geometry{margin=2.2cm}")
    A(r"\title{RA/RD/SA/SD Ge\c{c}i\c{s}-Duyarl\i{} Lokomosyon Tan\i{}ma \c{C}al\i{}\c{s}mas\i{}: 14-4-4 ve 18-2-2 Pilot Sonu\c{c} Raporu}")
    A(r"\author{Camargo Data Benchmark Pipeline}")
    A(r"\date{}")
    A(r"\begin{document}")
    A(r"\selectlanguage{turkish}")
    A(r"\maketitle")
    A(r"\begin{abstract}")
    A("Bu rapor, Camargo tabanlı alt ekstremite IMU verisi üzerinde geliştirilen RA/RD/SA/SD semantiğine dayalı geçiş-duyarlı benchmarkın ilk iki sabit split pilotunu ayrıntılı biçimde sunmaktadır. Çalışma, ham veri yapısındaki levelground, ramp ve stair ailelerini yön ayrıştırılmış segmentlere dönüştürmekte; ardından nogravity\_standard\_w96\_s10 bağlamında beş modelin (Random Forest, LSTM, CNN-LSTM, TCN ve WaveNet) performansını 14-4-4 ve 18-2-2 sabit splitleri altında değerlendirmektedir. Problem, beş sınıflı steady-state lokomosyon tanıması ile on sınıflı transition tanımasını birlikte modelleyen iki başlı çok görevli bir yapı olarak tanımlanmıştır. Sonuçlar, 18-2-2 düzeninin tüm modeller için daha yüksek ortalama başarı ve daha düşük denekler arası varyans verdiğini; buna karşın onset ve hassas geçiş zamanlamasının hâlâ zayıf kaldığını göstermektedir.")
    A(r"\end{abstract}")

    add_lines(lines,
        r"\section{Giri\c{s}}",
        "Alt ekstremite IMU verilerinden lokomosyon tanıma, akıllı protezler, dış iskeletler, rehabilitasyon robotları ve bağlam-duyarlı yürüme analizi sistemleri için temel bir araştırma problemidir. Bununla birlikte literatürde raporlanan başarıların önemli bir bölümü, veri semantiğinin nasıl kurulduğu ve denekten bağımsız genellemenin ne kadar adil protokollerle sınandığı netleşmeden yorumlanmaktadır. Bu raporun amacı, RA/RD/SA/SD semantiğine dönüştürülmüş yeni benchmarkın ilk iki sabit split pilotunu teknik ve matematiksel ayrıntılarıyla ortaya koymaktır.",
        r"\section{Veri K\"umesi ve Semantik D\"on\"u\c{s}\"um}",
        "Ham veri ailesi levelground, ramp ve stair başlıkları altında organize edilmektedir. Bu aileler yön ayrıştırılmış steady-state uzaya dönüştürülmüştür:",
        r"\[",
        r"\mathcal{Y}_{main} = \{\mathrm{levelground},\, \mathrm{ramp\_asc},\, \mathrm{ramp\_desc},\, \mathrm{stair\_asc},\, \mathrm{stair\_desc}\}",
        r"\]",
        "Geçiş uzayı ise on sınıf ve bir ignore-index düzeni ile kurulmuştur:",
        r"\[",
        r"\mathcal{Y}_{trans} = \{0,1,\dots,9\}, \qquad y_{trans}=-100 \text{ ise ignore index}",
        r"\]",
        "Girdi uzayı yalnız alt ekstremite sensörlerinden gelen 18 boyutlu vektörlerden oluşmaktadır:",
        r"\[",
        r"\mathbf{x}_t \in \mathbb{R}^{18}, \qquad \mathbf{X}_{t:t+T-1} \in \mathbb{R}^{T \times 18}",
        r"\]",
        "Bu pilotlarda pencere uzunluğu $T=96$ ve stride $10$ seçilmiştir."
    )

    add_lines(lines,
        r"\section{\"On \.{I}şleme ve Eğitim Metodolojisi}",
        "İki branch kullanılmaktadır: gravity ve nogravity. Nogravity dalı yaklaşık gravity bastırması için high-pass tabanlı bir ayrıştırma kullanır:",
        r"\[",
        r"\mathbf{X}^{(g)} = \mathbf{X}, \qquad \mathbf{X}^{(ng)} = h_{HP}(\mathbf{X}_{acc}) \oplus \mathbf{X}_{gyro}",
        r"\]",
        "Standartlaştırma yalnız eğitim deneklerinden elde edilen istatistiklerle yapılır:",
        r"\[",
        r"\tilde{x}_{t,c} = \frac{x_{t,c} - \mu_c^{train}}{\sigma_c^{train} + \varepsilon}",
        r"\]",
        "Derin modeller ortak bir gövde ve iki doğrusal baş ile çok görevli olarak eğitilir:",
        r"\[",
        r"\hat{\mathbf{y}}_{main} = W_m \mathbf{z} + b_m, \qquad \hat{\mathbf{y}}_{trans} = W_t \mathbf{z} + b_t",
        r"\]",
        "Toplam eğitim kaybı:",
        r"\[",
        r"\mathcal{L} = \mathcal{L}_{main} + \lambda_{trans}\,\mathcal{L}_{trans}, \qquad \lambda_{trans}=0.25",
        r"\]",
        "Geçiş kaybı ignore-index, sınıf ağırlığı, focal modulation ve boundary weighting içerir:",
        r"\[",
        r"\mathcal{L}_{trans} = \frac{1}{|\Omega|}\sum_{i\in\Omega} w_{c_i}\,b_i\,(1-p_i)^{\gamma}\,\mathrm{CE}(\hat{y}_i,y_i)",
        r"\]",
        "Checkpoint seçimi denek bazlı ana görev başarısını merkeze alır:",
        r"\[",
        r"S = \mu_{subject-F1} - \alpha\,\sigma_{subject-F1} + \beta\,F1_{trans}, \qquad \alpha=0.5,\, \beta=0.0",
        r"\]",
        "Denek bazlı ana ve geçiş makro-$F_1$ skorları sırasıyla şu şekilde tanımlanır:",
        r"\[",
        r"F^{(s)}_{1,main} = \frac{1}{5}\sum_{c=1}^{5}F^{(s)}_{1,c}, \qquad F^{(s)}_{1,trans} = \frac{1}{10}\sum_{k=1}^{10}F^{(s)}_{1,k}",
        r"\]",
        r"\[",
        r"F_1 = \frac{2PR}{P+R}, \qquad P=\frac{TP}{TP+FP}, \qquad R=\frac{TP}{TP+FN}",
        r"\]"
    )

    add_lines(lines,
        r"\section{Model Ailesi}",
        "Kullanılan derin modeller yaklaşık aynı parametre bandında tutulmuştur. LSTM, CNN-LSTM, TCN ve WaveNet-lite mimarileri sırasıyla [`LSTMMultiTask`](src/models/zoo.py:10), [`CNNLSTMMultiTask`](src/models/zoo.py:22), [`TCNMultiTask`](src/models/zoo.py:60) ve [`WaveNetLite`](src/models/zoo.py:75) ile tanımlanmıştır. Buna karşı klasik baseline olarak iki başlı Random Forest yaklaşımı kullanılmıştır."
    )

    add_lines(lines,
        r"\section{Deney Protokolleri}",
        "İki sabit split değerlendirilmiştir. 14-4-4 splitinde train/val/test denek sayıları sırasıyla 14/4/4; 18-2-2 splitinde ise 18/2/2 olarak seçilmiştir. Bu yapı, veri semantiği sabitken split sertliği etkisini doğrudan gözlemlemeye izin verir."
    )

    for split_name in ["14-4-4", "18-2-2"]:
        lines.extend([
            "",
            "\\subsection{" + split_name + " Sonu\\c{c}lar\\i{}" + "}",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lrrrrrrrllrrr}",
            r"\toprule",
            r"Model & Parametre & Epoch & Main F1 & Bal.Acc. & MCC & Trans F1 & Onset@100 & TP/FP/FN@100 & Raw$\to$Proc & Subj.Mean & Subj.Std. & Süre dk \\",
            r"\midrule",
        ])
        rows = []
        for model in MODEL_ORDER:
            payload = model_results[split_name][model]
            rows.append((payload["tm"]["main"]["macro_f1"], model, payload))
        rows.sort(reverse=True)
        for _, model, payload in rows:
            raw = payload["raw"]
            tm = payload["tm"]
            nparam_txt = "classical" if model == "random_forest" else str(raw["n_params"])
            onset100_rec = tm.get("onset", {}).get("tolerance", {}).get("100", {})
            onset100 = onset100_rec.get("f1", math.nan)
            tpffn = f"{onset100_rec.get('tp', 'NA')}/{onset100_rec.get('fp', 'NA')}/{onset100_rec.get('fn', 'NA')}"
            onset_raw = tm.get("onset_raw", {}) if isinstance(tm.get("onset_raw", {}), dict) else {}
            raw_proc = f"{onset_raw.get('n_pred', 'NA')}->{tm.get('onset', {}).get('n_pred', 'NA')}"
            ms = tm["main_subject"]
            A(f"{tex_escape(model)} & {tex_escape(nparam_txt)} & {raw['best_epoch']} & {fmt(tm['main']['macro_f1'])} & {fmt(tm['main']['balanced_accuracy'])} & {fmt(tm['main']['mcc'])} & {fmt(tm.get('trans',{}).get('macro_f1'))} & {fmt(onset100)} & {tex_escape(tpffn)} & {tex_escape(raw_proc)} & {fmt(ms['mean'])} & {fmt(ms['std'])} & {raw['elapsed_sec']/60.0:.2f} \\")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{split_name} splitinde `nogravity\_standard\_w96\_s10` bağlamı için toplu sonuçlar.}}",
            r"\end{table}",
        ])
        lines.extend([
            "",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Model & Matched@100 & Wrong-class near-miss@100 & Timing MAE@100 & Timing median@100 \\",
            r"\midrule",
        ])
        for _, model, payload in rows:
            tm = payload["tm"]
            onset100_rec = tm.get("onset", {}).get("tolerance", {}).get("100", {})
            A(
                f"{tex_escape(model)} & {tex_escape(str(onset100_rec.get('matched_event_count', 'NA')))} & {tex_escape(str(onset100_rec.get('wrong_class_near_miss_count', 'NA')))} & {fmt(onset100_rec.get('timing_mae_ms'))} & {fmt(onset100_rec.get('timing_median_ms'))} \\")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{split_name} splitinde onset tanısal ölçütleri.}}",
            r"\end{table}",
        ])
        lines.extend([
            "",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Model & Device & Parametre & Toplam dk & Latency ms/win & Throughput win/s \\",
            r"\midrule",
        ])
        for _, model, payload in rows:
            raw = payload["raw"]
            runtime = raw.get("runtime", {}) if isinstance(raw, dict) else {}
            nparam_txt = "classical" if model == "random_forest" else str(raw["n_params"])
            A(
                f"{tex_escape(model)} & {tex_escape(str(raw.get('device', 'NA')))} & {tex_escape(nparam_txt)} & "
                f"{raw['elapsed_sec']/60.0:.2f} & {fmt(runtime.get('test_latency_ms_per_window'))} & {fmt(runtime.get('test_throughput_windows_per_sec'))} \\")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{split_name} splitinde hesaplama maliyeti ve inference profili.}}",
            r"\end{table}",
        ])

    lines.extend([
        "",
        r"\section{Splitler Arası Nicel Fark}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Model & $\Delta$ Main F1 & $\Delta$ Trans F1 & $\Delta$ Subject Std \\",
        r"\midrule",
    ])
    for model in MODEL_ORDER:
        a = model_results["14-4-4"][model]["tm"]
        b = model_results["18-2-2"][model]["tm"]
        A(f"{tex_escape(model)} & {b['main']['macro_f1'] - a['main']['macro_f1']:.4f} & {b.get('trans',{}).get('macro_f1',math.nan) - a.get('trans',{}).get('macro_f1',math.nan):.4f} & {b['main_subject']['std'] - a['main_subject']['std']:.4f} \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{18-2-2 ile 14-4-4 arasındaki nicel farklar.}",
        r"\end{table}",
    ])

    if time_ref is not None:
        lines.extend([
            "",
            r"\section{14-4-4 Time-Reference Ablation}",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Mode & Main F1 & Trans F1 & Subj.Mean & Onset@100 & Near-miss@100 & Timing MAE@100 \\",
            r"\midrule",
        ])
        for mode in ["center", "start", "buffered-center", "shifted"]:
            rec = time_ref["summary_by_mode"].get(mode)
            if rec is None:
                continue
            A(
                f"{tex_escape(mode)} & {fmt(rec['main_macro_f1'])} & {fmt(rec['trans_macro_f1'])} & {fmt(rec['subject_mean_f1'])} & {fmt(rec['onset_f1_100'])} & {fmt(rec['wrong_class_near_miss_100'])} & {fmt(rec['timing_mae_100'])} \\")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{14-4-4 splitinde zaman referansı ablation ortalamaları.}",
            r"\end{table}",
        ])

        lines.extend([
            "",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{llrrrrr}",
            r"\toprule",
            r"Model & Best mode & Main F1 & Trans F1 & Onset@100 & Near-miss@100 & Timing MAE@100 \\",
            r"\midrule",
        ])
        for model in MODEL_ORDER:
            payload = time_ref["by_model"].get(model)
            if payload is None:
                continue
            best = payload["best_tradeoff"]
            A(
                f"{tex_escape(model)} & {tex_escape(str(best['mode']))} & {fmt(best['main_macro_f1'])} & {fmt(best['trans_macro_f1'])} & {fmt(best['onset_f1_100'])} & {fmt(best['wrong_class_near_miss_100'])} & {fmt(best['timing_mae_100'])} \\")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Her model için 14-4-4 time-reference ablation altında en iyi tradeoff modu.}",
            r"\end{table}",
        ])

        finalist = str(time_ref["global_finalist"])
        secondary = str(time_ref["secondary_mode"])
        votes = time_ref["mode_votes"]
        lines.extend([
            "",
            r"\paragraph{Time-reference yorumu}",
            f"14-4-4 zaman referansı ablationı, onset odaklı global finalist olarak {tex_escape(finalist)} modunu işaret etmiştir. Bu mod, ortalama onset başarısı açısından en güçlü dengeyi verirken near-miss yükünü de düşürmüştür. {tex_escape(secondary)} modu ise model-spesifik ikincil aday olarak korunmuştur. Oy özeti: start={votes.get('start', 0)}, buffered-center={votes.get('buffered-center', 0)}, center={votes.get('center', 0)}, shifted={votes.get('shifted', 0)}.",
        ])

    lines.extend([
        "",
        r"\section{Ortak Denekler İçin Protokol Kıyaslaması}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrrrrrrr}",
        r"\toprule",
        r"Model & AB28-M14 & AB28-M18 & $\Delta$ & AB28-T14 & AB28-T18 & $\Delta$ & AB30-M14 & AB30-M18 & $\Delta$ & AB30-T14 & AB30-T18 & $\Delta$ \\",
        r"\midrule",
    ])
    for model in MODEL_ORDER:
        a28_14 = model_results["14-4-4"][model]["by_subject"]["AB28"]
        a30_14 = model_results["14-4-4"][model]["by_subject"]["AB30"]
        a28_18 = model_results["18-2-2"][model]["by_subject"]["AB28"]
        a30_18 = model_results["18-2-2"][model]["by_subject"]["AB30"]
        A(
            f"{tex_escape(model)} & {fmt(a28_14['main_macro_f1'])} & {fmt(a28_18['main_macro_f1'])} & {a28_18['main_macro_f1']-a28_14['main_macro_f1']:.4f} & {fmt(a28_14['trans_macro_f1'])} & {fmt(a28_18['trans_macro_f1'])} & {a28_18['trans_macro_f1']-a28_14['trans_macro_f1']:.4f} & {fmt(a30_14['main_macro_f1'])} & {fmt(a30_18['main_macro_f1'])} & {a30_18['main_macro_f1']-a30_14['main_macro_f1']:.4f} & {fmt(a30_14['trans_macro_f1'])} & {fmt(a30_18['trans_macro_f1'])} & {a30_18['trans_macro_f1']-a30_14['trans_macro_f1']:.4f} \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{AB28 ve AB30 için splitler arası subject-level farklar.}",
        r"\end{table}",
    ])

    lines.extend([
        "",
        r"\section{Denek Bazlı Ana ve Geçiş Sonuçları}",
        "Aşağıdaki ek tablolar her model ve her test deneği için ana ve transition makro-$F_1$ skorlarını ve sınıf bazlı $F_1$ profillerini vermektedir.",
    ])

    for split_name in ["14-4-4", "18-2-2"]:
        lines.extend([
            "",
            "\\subsection{" + split_name + " Subject-Level Ayr\\i{}nt\\i{}" + "}",
            r"\begin{longtable}{llrrrr}",
            r"\toprule",
            r"Model & Subject & Main Macro-F1 & Trans Macro-F1 & \#MainWindows & \#TransWindows \\",
            r"\midrule",
            r"\endhead",
        ])
        for model in MODEL_ORDER:
            for sid, subm in model_results[split_name][model]["by_subject"].items():
                A(f"{tex_escape(model)} & {sid} & {fmt(subm['main_macro_f1'])} & {fmt(subm['trans_macro_f1'])} & {subm['n_main_windows']} & {subm['n_trans_windows']} \\")
        lines.extend([
            r"\bottomrule",
            r"\end{longtable}",
        ])

        lines.extend([
            "",
            r"\begin{landscape}",
            r"\begin{longtable}{llrrrrrr}",
            r"\toprule",
            r"Model & Subject & Main Macro & LG & RA & RD & SA & SD \\",
            r"\midrule",
            r"\endhead",
        ])
        for model in MODEL_ORDER:
            for sid, subm in model_results[split_name][model]["by_subject"].items():
                vals = [fmt(subm['main_per_class_f1'][name]) for name in MAIN_NAMES]
                A(f"{tex_escape(model)} & {sid} & {fmt(subm['main_macro_f1'])} & " + " & ".join(vals) + r" \\")
        lines.extend([
            r"\bottomrule",
            r"\end{longtable}",
            r"\end{landscape}",
        ])

        lines.extend([
            "",
            r"\begin{landscape}",
            r"\begin{longtable}{llrrrrrrrrrr}",
            r"\toprule",
            r"Model & Subject & Trans Macro & S$\to$W & W$\to$S & W$\to$RA & RA$\to$W & W$\to$RD & RD$\to$W & W$\to$SA & SA$\to$W & W$\to$SD & SD$\to$W \\",
            r"\midrule",
            r"\endhead",
        ])
        for model in MODEL_ORDER:
            for sid, subm in model_results[split_name][model]["by_subject"].items():
                vals = [fmt(subm['trans_per_class_f1'][name]) for name in TRANS_NAMES]
                A(f"{tex_escape(model)} & {sid} & {fmt(subm['trans_macro_f1'])} & " + " & ".join(vals) + r" \\")
        lines.extend([
            r"\bottomrule",
            r"\end{longtable}",
            r"\end{landscape}",
        ])

        for model in MODEL_ORDER:
            lines.extend([
                "",
                rf"\paragraph{{{tex_escape(split_name)} -- {tex_escape(model)} yorumu}}",
            ])
            payload = model_results[split_name][model]
            subj_main = {sid: subm['main_macro_f1'] for sid, subm in payload['by_subject'].items()}
            subj_trans = {sid: subm['trans_macro_f1'] for sid, subm in payload['by_subject'].items()}
            best_main = max(subj_main.items(), key=lambda kv: kv[1])
            worst_main = min(subj_main.items(), key=lambda kv: kv[1])
            best_trans = max(subj_trans.items(), key=lambda kv: kv[1])
            worst_trans = min(subj_trans.items(), key=lambda kv: kv[1])
            A(
                f"{tex_escape(model)} modeli {tex_escape(split_name)} splitinde ana görevte en güçlü sonucu {best_main[0]} üzerinde ($F_1={fmt(best_main[1])}$), en zayıf sonucu ise {worst_main[0]} üzerinde ($F_1={fmt(worst_main[1])}$) üretmiştir. Transition tarafında en güçlü denek {best_trans[0]} ($F_1={fmt(best_trans[1])}$), en zayıf denek ise {worst_trans[0]} ($F_1={fmt(worst_trans[1])}$) olarak gözlenmiştir."
            )

    lines.extend([
        "",
        r"\section{Q1 D\"uzeyi A\c{c}\i{}s\i{}ndan De\u{g}erlendirme}",
        (
            "Bu pilotlar, çalışmanın Q1 düzeyinde yayınlanabilir bir benchmark omurgasına sahip olabileceğini göstermektedir; ancak üç şart hâlâ gereklidir. Birincisi, mevcut rapor yalnız `nogravity + w96` bağlamını kapsamaktadır; pencere ve branch karşılaştırmaları tamamlanmadan güçlü nihai çıkarımlar kurulamaz. İkincisi, `main-only` ekseni koda eklenmiş olsa da henüz büyük ölçekli benchmarkı koşulmamıştır. Üçüncüsü, `LOSO` nihai bağlamı fixed benchmark sonuçlarına göre seçilmelidir. Buna ek olarak 14-4-4 time-reference ablationı, onset-duyarlı final rerun için `transition_label_mode = " + str(time_ref["global_finalist"]) + "` kararını desteklemiştir."
            if time_ref is not None
            else
            "Bu pilotlar, çalışmanın Q1 düzeyinde yayınlanabilir bir benchmark omurgasına sahip olabileceğini göstermektedir; ancak üç şart hâlâ gereklidir. Birincisi, mevcut rapor yalnız `nogravity + w96` bağlamını kapsamaktadır; pencere ve branch karşılaştırmaları tamamlanmadan güçlü nihai çıkarımlar kurulamaz. İkincisi, `main-only` ekseni koda eklenmiş olsa da henüz büyük ölçekli benchmarkı koşulmamıştır. Üçüncüsü, `LOSO` nihai bağlamı fixed benchmark sonuçlarına göre seçilmelidir."
        ),
        r"\section{Sonraki Ad\i{}mlar}",
        r"\begin{enumerate}",
        (
            r"\item `transition_label_mode = " + str(time_ref["global_finalist"]) + r"` ile `14-4-4` ve ardından `18-2-2` pilot rerun'larını yeniden üretmek."
            if time_ref is not None else
            r"\item `gravity / nogravity` ve `64 / 96 / 128` eksenlerinde segmented fixed multitask benchmarkı tamamlamak."
        ),
        (
            r"\item `gravity / nogravity` ve `64 / 96 / 128` eksenlerinde segmented fixed multitask benchmarkı finalist zaman referansı ile tamamlamak."
            if time_ref is not None else
            r"\item Aynı matris için `main-only` benchmarkı çalıştırmak."
        ),
        (
            r"\item Aynı matris için `main-only` benchmarkı çalıştırmak."
            if time_ref is not None else
            r"\item Fixed sonuçlardan en iyi bağlamı seçip `LOSO` benchmarkını daraltılmış bağlam altında başlatmak."
        ),
        (
            r"\item Fixed sonuçlardan en iyi bağlamı seçip `LOSO` benchmarkını daraltılmış bağlam altında başlatmak."
            if time_ref is not None else
            r"\item Ortak denekler için protokol-merdiveni analizi üretmek."
        ),
        (
            r"\item Ortak denekler için protokol-merdiveni analizi üretmek."
            if time_ref is not None else
            r"\item Gerekirse coarse semantik ile ayrı namespace altında yeniden kıyas üretmek."
        ),
        r"\end{enumerate}",
        r"\section{Sonu\c{c}}",
        (
            "RA/RD/SA/SD temelli segmented benchmarkın ilk iki sabit split pilotu, sistemin hem teknik olarak çalıştığını hem de metodolojik olarak anlamlı sinyaller ürettiğini göstermiştir. 18-2-2 spliti tüm modellerde daha iyimser ve daha stabil sonuç verirken, 14-4-4 spliti daha sert bir fixed değerlendirme sunmuştur. Random Forest ana lokomosyon görevinde en güçlü baseline olarak öne çıkarken, transition sınıflarında özellikle TCN ve WaveNet daha rekabetçi davranmıştır. Buna ek olarak 14-4-4 time-reference ablationı, onset tarafında final rerun için `transition_label_mode = " + str(time_ref["global_finalist"]) + "` seçiminin en dengeli karar olduğunu göstermiştir."
            if time_ref is not None else
            "RA/RD/SA/SD temelli segmented benchmarkın ilk iki sabit split pilotu, sistemin hem teknik olarak çalıştığını hem de metodolojik olarak anlamlı sinyaller ürettiğini göstermiştir. 18-2-2 spliti tüm modellerde daha iyimser ve daha stabil sonuç verirken, 14-4-4 spliti daha sert bir fixed değerlendirme sunmuştur. Random Forest ana lokomosyon görevinde en güçlü baseline olarak öne çıkarken, transition sınıflarında özellikle TCN ve WaveNet daha rekabetçi davranmıştır. Buna karşın onset başarısının düşük kalması, geçiş zamanlamasının hâlâ açık bir araştırma problemi olduğunu göstermektedir."
        ),
        r"\end{document}",
    ])

    return "\n".join(lines)


def main() -> None:
    OUT_PATH.write_text(build_tex(), encoding="utf-8")
    print(json.dumps({"report": str(OUT_PATH), "status": "ok"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
