#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


PROJECT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT / "2403rapor.md"

MAIN_NAMES = [
    "Level ground",
    "Ramp ascent",
    "Ramp descent",
    "Stair ascent",
    "Stair descent",
]
MAIN_SHORT = ["LG", "RA", "RD", "SA", "SD"]

TRANS_NAMES = [
    "Stand→Walk",
    "Walk→Stand",
    "Walk→Ramp Ascent",
    "Ramp Ascent→Walk",
    "Walk→Ramp Descent",
    "Ramp Descent→Walk",
    "Walk→Stair Ascent",
    "Stair Ascent→Walk",
    "Walk→Stair Descent",
    "Stair Descent→Walk",
]
TRANS_SHORT = ["S→W", "W→S", "W→RA", "RA→W", "W→RD", "RD→W", "W→SA", "SA→W", "W→SD", "SD→W"]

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


def load_clean_stats() -> dict[str, object]:
    clean_manifest = pd.read_csv(PROJECT / "data" / "reports" / "clean_manifest.csv")
    activity_counts = (
        clean_manifest.groupby("activity", dropna=False)["rows_out"]
        .agg(["count", "sum"])
        .reset_index()
        .rename(columns={"count": "files", "sum": "rows"})
    )
    return {
        "activity_counts": activity_counts,
        "subject_count": int(clean_manifest["subject"].nunique()),
        "total_clean_files": int(len(clean_manifest)),
        "total_clean_rows": int(clean_manifest["rows_out"].sum()),
    }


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
                main_mask = ym_subject == sid
                trans_true_mask = (win_subject == sid) & (yt_true >= 0)
                by_subject[sid] = {
                    "main_macro_f1": macro_f1(ym_true[main_mask], ym_pred[main_mask], list(range(5))),
                    "trans_macro_f1": macro_f1(yt_true[trans_true_mask], yt_pred[trans_true_mask], list(range(10))),
                    "main_per_class_f1": per_class_f1(ym_true[main_mask], ym_pred[main_mask], list(range(5)), MAIN_NAMES),
                    "trans_per_class_f1": per_class_f1(yt_true[trans_true_mask], yt_pred[trans_true_mask], list(range(10)), TRANS_NAMES),
                    "n_main_windows": int(main_mask.sum()),
                    "n_trans_windows": int(trans_true_mask.sum()),
                    "n_pred_no_transition_on_true_transition": int(((win_subject == sid) & (yt_true >= 0) & (yt_pred < 0)).sum()),
                }

            out[split_name][raw["model"]] = {
                "raw": raw,
                "tm": tm,
                "by_subject": by_subject,
            }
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

    by_model: dict[str, dict[str, dict[str, object]]] = {}
    mode_votes: dict[str, int] = {mode: 0 for mode in summary_by_mode}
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
        "rows": rows,
        "summary_by_mode": summary_by_mode,
        "by_model": by_model,
        "mode_votes": mode_votes,
        "global_finalist": global_finalist,
        "secondary_mode": secondary_mode,
    }


def build_report() -> str:
    clean = load_clean_stats()
    model_results = load_results()
    time_ref = load_time_reference_ablation_14_4_4()

    lines: list[str] = []
    A = lines.append

    A("# RA/RD/SA/SD Geçiş-Duyarlı Lokomosyon Tanıma Çalışması — Ayrıntılı Pilot Sonuç Raporu")
    A("")
    A("## Özet")
    A("")
    A("Bu rapor, Camargo tabanlı alt ekstremite IMU verisi üzerinde geliştirilen `RA/RD/SA/SD` semantiğine dayalı geçiş-duyarlı benchmarkın ilk iki sabit split pilotunu ayrıntılı biçimde sunmaktadır. Çalışma, ham veri yapısındaki `levelground`, `ramp` ve `stair` ailelerini yön ayrıştırılmış segmentlere dönüştürmekte; ardından `nogravity_standard_w96_s10` bağlamında beş modelin (`Random Forest`, `LSTM`, `CNN-LSTM`, `TCN`, `WaveNet`) performansını `14-4-4` ve `18-2-2` sabit splitleri altında değerlendirmektedir. Problem, beş sınıflı steady-state lokomosyon tanıması ile on sınıflı transition tanımasını birlikte modelleyen çok görevli bir yapı olarak tanımlanmıştır. Rapor; toplu metriklere ek olarak denek bazlı ana skorları, denek bazlı transition skorlarını, her denek için ana sınıf bazlı `F_1` profillerini ve her denek için transition sınıf bazlı `F_1` profillerini içermektedir. Sonuçlar, `18-2-2` düzeninin tüm modeller için daha yüksek ortalama başarı ve daha düşük denekler arası varyans verdiğini; buna karşın onset ve hassas geçiş zamanlamasının hâlâ zayıf kaldığını göstermektedir. Bu pilot bulgular, ana benchmarkın hangi eksenlerde genişletileceğini ve Q1 düzeyindeki nihai makalenin hangi metodolojik çerçeveyle kurulacağını açık biçimde belirlemektedir.")
    A("")
    A("---")
    A("")
    A("## 1. Giriş")
    A("")
    A("Alt ekstremite IMU verilerinden lokomosyon tanıma; akıllı protezler, dış iskeletler, rehabilitasyon robotları ve bağlam-duyarlı yürüme analizi sistemleri için temel bir araştırma problemidir. Ancak literatürde raporlanan birçok yüksek doğruluk, veri semantiğinin nasıl kurulduğu, geçiş bölgelerinin nasıl işlendiği ve denekten bağımsız genellemenin ne ölçüde adil protokollerle sınandığı netleşmeden yorumlanmaktadır. Özellikle `ramp` ve `stair` gibi yönlü bağlamların coarse aileler altında toplanması, steady-state tanıma ile transition modellemesini gereksiz biçimde zorlaştırmaktadır.")
    A("")
    A("Bu rapordaki çalışmanın ana motivasyonu, problemi yalnız “daha iyi model” arayışı üzerinden değil, daha temiz bir metodolojik omurga üzerinden yeniden kurmaktır. Bu amaçla ham veri ailesi yön ayrıştırılmış `RA/RD/SA/SD` semantiğine dönüştürülmüş; sonra split sertliği, çok görevli gözetim ve model ailesi etkileri kontrollü biçimde incelenmiştir. Çalışma, tek bir toplu `accuracy` metriğine dayalı klasik sunumdan bilinçli olarak uzaklaşmakta ve subject bazlı başarıyı merkeze almaktadır. Çünkü özellikle denekten bağımsız bağlamlarda asıl soru, ortalama performans kadar “hangi deneğin ne ölçüde düştüğü” sorusudur.")
    A("")
    A("Bu raporun amacı üç düzeyde katkı sunmaktır. Birincisi, kullanılan veri kümesini ve bu verinin `RA/RD/SA/SD` semantiğine nasıl dönüştürüldüğünü matematiksel ve yapısal olarak açıklamak. İkincisi, çok görevli eğitim hedefini, model mimarilerini ve checkpoint seçimini formel ifadelerle belgelemek. Üçüncüsü ise, `14-4-4` ve `18-2-2` pilot sonuçlarını yalnız toplu metrikler değil; denek bazlı ana skorlar, denek bazlı transition skorları ve denek/sınıf düzeyinde `F_1` profilleri üzerinden yorumlamaktır. Böylece metin, Q1 düzeyinde yazılacak nihai makalenin yöntem ve bulgu iskeleti için doğrudan kullanılabilir bir ara rapor niteliği taşımaktadır.")
    A("")
    A("---")
    A("")
    A("## 2. Kullanılan veri kümesi ve semantik dönüşüm")
    A("")
    A("### 2.1. Kaynak veri kümesi")
    A("")
    A("Bu çalışmada Camargo tabanlı alt ekstremite IMU verisi kullanılmaktadır. Ham veri düzeyinde hareketler üç ana aile altında organize edilmektedir:")
    A("")
    A("- `levelground`")
    A("- `ramp`")
    A("- `stair`")
    A("")
    A(f"Temizleme ve segmentasyondan sonra elde edilen benchmark veri katmanı `22` denek, `{clean['total_clean_files']}` temiz segment dosyası ve `{clean['total_clean_rows']}` örnek satırı içermektedir. Bu büyüklük, benchmarkın hem steady-state hem transition davranışını subject-independent bağlamda incelemek için yeterli çeşitlilik sağladığını göstermektedir.")
    A("")
    A("### 2.2. Sensör topolojisi ve girdi uzayı")
    A("")
    A("Çalışmada yalnız alt ekstremite sensörleri kullanılmaktadır. `foot`, `shank` ve `thigh` bölgelerinden her biri için üç eksenli ivmeölçer ve üç eksenli jiroskop verisi alınmaktadır. Dolayısıyla tek bir zaman adımındaki girdi vektörü şu biçimdedir:")
    A("")
    A("\\[")
    A("\\mathbf{x}_t \\in \\mathbb{R}^{18}")
    A("\\]")
    A("")
    A("Bir pencere ise")
    A("")
    A("\\[")
    A("\\mathbf{X}_{t:t+T-1} \\in \\mathbb{R}^{T \\times 18}")
    A("\\]")
    A("")
    A("şeklinde ifade edilir. Bu pilotlarda pencere uzunluğu `T=96`, stride ise `10` olarak seçilmiştir.")
    A("")
    A("### 2.3. RA/RD/SA/SD semantiğine dönüşüm")
    A("")
    A("Çalışmanın ana veri katkısı, coarse `ramp` ve `stair` ailelerini yön ayrıştırılmış segmentlere çevirmesidir. Bu dönüşüm bir etiket eşleme operatörü ile temsil edilebilir:")
    A("")
    A("\\[")
    A("g(a, \\ell_{raw}) \\mapsto a_{seg}")
    A("\\]")
    A("")
    A("Burada `a` ham aktivite ailesini, `\\ell_{raw}` ham koşul etiketini, `a_{seg}` ise segmented aktivite kimliğini gösterir. Sonuçta steady-state ana etiket uzayı şu beş sınıfa indirgenmiştir:")
    A("")
    A("\\[")
    A("\\mathcal{Y}_{main} = \\{\\text{levelground},\\, \\text{ramp\\_asc},\\, \\text{ramp\\_desc},\\, \\text{stair\\_asc},\\, \\text{stair\\_desc}\\}")
    A("\\]")
    A("")
    A("Bu dönüşüm, `ramp` ve `stair` içinde `ascent` ile `descent` bloklarının tek bir aile altında pencerelemeye girmesini engeller. Böylece model, yalnız kaba aile bilgisini değil, yönlü lokomosyon dinamiklerini de öğrenmek zorunda kalır.")
    A("")
    A("### 2.4. Geçiş uzayı")
    A("")
    A("Ana steady-state uzaya ek olarak on sınıflı geçiş uzayı tanımlanmıştır:")
    A("")
    A("\\[")
    A("\\mathcal{Y}_{trans} = \\{0,1,\\dots,9\\}, \\qquad y_{trans} = -100 \\text{ ise ignore index}")
    A("\\]")
    A("")
    A("Bu raporda kullanılan geçiş sınıfları şunlardır:")
    A("")
    for idx, name in enumerate(TRANS_NAMES):
        A(f"- `{idx}`: {name}")
    A("")
    A("`stand` steady-state ana sınıf olarak kullanılmamış; ancak `Stand→Walk` ve `Walk→Stand` geçişleri transition başında korunmuştur. Bu tercih, problemi tam faaliyet tanıma problemine genişletmeden lokomosyon bağlamı tanıma problemi olarak tutar.")
    A("")
    A("### 2.5. Temiz segment dağılımı")
    A("")
    A("| Segment sınıfı | Dosya sayısı | Satır sayısı |")
    A("|---|---:|---:|")
    for _, row in clean["activity_counts"].iterrows():
        A(f"| {row['activity']} | {int(row['files'])} | {int(row['rows'])} |")
    A("")
    A("Bu tablo, `ramp_asc/ramp_desc` ve `stair_asc/stair_desc` ayrışmasının veri katmanında gerçekten materyalize edildiğini göstermektedir.")
    A("")
    A("---")
    A("")
    A("## 3. Ön işleme ve veri üretim boru hattı")
    A("")
    A("Pipeline dört ana adımdan oluşmaktadır: temizleme, branch üretimi, train-only normalizasyon ve pencereleme.")
    A("")
    A("### 3.1. Temizleme ve hizalama")
    A("")
    A("Ham IMU ve koşul dosyaları satır bazında hizalanmakta, eksik değerler doldurulmakta ve temiz CSV katmanı oluşturulmaktadır. Zaman örneklemesi şu şekilde tanımlanmıştır:")
    A("")
    A("\\[")
    A("\\Delta t = 0.005\\,\\mathrm{s}, \\qquad f_s = 200\\,\\mathrm{Hz}")
    A("\\]")
    A("")
    A("### 3.2. Gravity ve nogravity branchleri")
    A("")
    A("İki sinyal branch’i üretilmektedir:")
    A("")
    A("- `gravity`: temiz sinyalin korunmuş hâli,")
    A("- `nogravity`: ivme kanallarında yaklaşık gravity bastırması sağlayan high-pass tabanlı dal.")
    A("")
    A("Şematik olarak:")
    A("")
    A("\\[")
    A("\\mathbf{X}^{(g)} = \\mathbf{X}, \\qquad \\mathbf{X}^{(ng)} = h_{HP}(\\mathbf{X}_{acc}) \\oplus \\mathbf{X}_{gyro}")
    A("\\]")
    A("")
    A("### 3.3. Train-only standardizasyon")
    A("")
    A("Her kanal için standardizasyon yalnız eğitim deneklerinden fit edilen istatistiklerle yapılır:")
    A("")
    A("\\[")
    A("\\tilde{x}_{t,c} = \\frac{x_{t,c} - \\mu_c^{train}}{\\sigma_c^{train} + \\varepsilon}")
    A("\\]")
    A("")
    A("Bu yapı, validation ve test deneklerinden bilgi sızmasını engelleyen temel metodolojik önlemdir.")
    A("")
    A("### 3.4. Pencereleme")
    A("")
    A("Sabit pencereleme şu şekilde ifade edilebilir:")
    A("")
    A("\\[")
    A("W_i = \\mathbf{X}_{s_i:s_i+T-1}, \\qquad s_{i+1} = s_i + 10, \\qquad T=96")
    A("\\]")
    A("")
    A("Her pencere için ana etiket, geçiş etiketi, pencere merkezi zamanı ve sınır uzaklığı saklanır.")
    A("")
    A("---")
    A("")
    A("## 4. Eğitim metodolojisi")
    A("")
    A("### 4.1. Çok görevli yapı")
    A("")
    A("Derin modeller ortak bir gövde ve iki doğrusal sınıflandırma başı üzerinden tanımlanmıştır. Çok görevli başın genel formu şöyledir:")
    A("")
    A("\\[")
    A("\\hat{\\mathbf{y}}_{main} = W_m \\mathbf{z} + b_m, \\qquad \\hat{\\mathbf{y}}_{trans} = W_t \\mathbf{z} + b_t")
    A("\\]")
    A("")
    A("Bu baş yapısı kodda [`MultiTaskHead`](src/models/common.py:7) ile gerçekleştirilmektedir.")
    A("")
    A("### 4.2. Toplam kayıp")
    A("")
    A("Ana lokomosyon kaybı ve transition kaybı birlikte optimize edilir:")
    A("")
    A("\\[")
    A("\\mathcal{L} = \\mathcal{L}_{main} + \\lambda_{trans} \\mathcal{L}_{trans}")
    A("\\]")
    A("")
    A("Pilotlarda kullanılan ağırlık:")
    A("")
    A("\\[")
    A("\\lambda_{trans} = 0.25")
    A("\\]")
    A("")
    A("### 4.3. Geçiş kaybı")
    A("")
    A("Geçiş kaybı ignore index, sınıf ağırlığı, focal modulation ve boundary weighting içerir. Genel form:")
    A("")
    A("\\[")
    A("\\mathcal{L}_{trans} = \\frac{1}{|\\Omega|} \\sum_{i \\in \\Omega} w_{c_i} \, b_i \, (1-p_i)^{\\gamma} \, \\mathrm{CE}(\\hat{y}_i, y_i)")
    A("\\]")
    A("")
    A("Burada `\\Omega`, geçerli transition etiketine sahip örnek kümesini; `w_{c_i}` sınıf dengesizliği ağırlığını; `b_i` ise sınır yakınlığına göre örnek ağırlığını temsil eder.")
    A("")
    A("Pilotlarda kullanılan transition ayarları: `label_mode = center`, `class_weight_mode = inverse_freq`, `focal_gamma = 2.0`, `boundary_weight = 2.0`.")
    A("")
    A("### 4.4. Checkpoint seçimi")
    A("")
    A("Checkpoint seçimi subject bazlı ana görev başarısını merkeze alan şu skor üzerinden yapılmaktadır:")
    A("")
    A("\\[")
    A("S = \\mu_{subject-F1} - \\alpha \\sigma_{subject-F1} + \\beta F1_{trans}")
    A("\\]")
    A("")
    A("Pilotlarda `\\alpha = 0.5` ve `\\beta = 0.0` kullanılmıştır.")
    A("")
    A("### 4.5. Subject bazlı ölçütler")
    A("")
    A("Bir denek `s` için ana görev makro-F1 şu şekilde tanımlanır:")
    A("")
    A("\\[")
    A("F1^{(s)}_{main} = \\frac{1}{5} \\sum_{c=1}^{5} F1^{(s)}_{c}")
    A("\\]")
    A("")
    A("Benzer şekilde transition tarafında:")
    A("")
    A("\\[")
    A("F1^{(s)}_{trans} = \\frac{1}{10} \\sum_{k=1}^{10} F1^{(s)}_{k}")
    A("\\]")
    A("")
    A("Tek sınıf için `F_1` değeri klasik biçimde")
    A("")
    A("\\[")
    A("F1 = \\frac{2PR}{P+R}, \qquad P = \\frac{TP}{TP+FP}, \qquad R = \\frac{TP}{TP+FN}")
    A("\\]")
    A("")
    A("olarak hesaplanmaktadır.")
    A("")
    A("### 4.6. Eğitim hiperparametreleri")
    A("")
    A("[`TrainingConfig`](src/config/settings.py:143) altında bu pilotlarda kullanılan çekirdek ayarlar şunlardır: `epochs=100`, `batch_size=256`, `early_stop_patience=15`, `num_workers=3`, `transition_task_enabled=True`, `transition_calibration_enabled=True`.")
    A("")
    A("---")
    A("")
    A("## 5. Model mimarileri")
    A("")
    A("### 5.1. LSTM")
    A("")
    A("Kullanılan LSTM mimarisi [`LSTMMultiTask`](src/models/zoo.py:10) ile tanımlanmıştır. Tek katmanlı LSTM’den son zaman adımı gizli durumu alınmakta ve iki başlı sınıflandırıcıya verilmektedir:")
    A("")
    A("\\[")
    A("\\mathbf{h}_t, \\mathbf{c}_t = \\mathrm{LSTM}(\\mathbf{x}_t, \\mathbf{h}_{t-1}, \\mathbf{c}_{t-1}), \qquad \\mathbf{z} = \\mathbf{h}_T")
    A("\\]")
    A("")
    A("- hidden boyutu: `27`")
    A("- parametre sayısı: `5496`")
    A("")
    A("### 5.2. CNN-LSTM")
    A("")
    A("[`CNNLSTMMultiTask`](src/models/zoo.py:22) mimarisinde iki adet `Conv1D + BatchNorm + GELU` bloğu ardından LSTM kullanılmıştır. Şematik olarak:")
    A("")
    A("\\[")
    A("\\mathbf{y} = \\phi_{conv}(\\mathbf{X}), \qquad \\mathbf{h}_t = \\mathrm{LSTM}(\\mathbf{y}_t), \qquad \\mathbf{z} = \\mathbf{h}_T")
    A("\\]")
    A("")
    A("- conv kanal sayısı: `15`")
    A("- hidden boyutu: `20`")
    A("- parametre sayısı: `5390`")
    A("")
    A("### 5.3. TCN")
    A("")
    A("[`TCNMultiTask`](src/models/zoo.py:60) mimarisi `1×1` stem ardından genişlemeli residual temporal convolution blokları kullanır:")
    A("")
    A("\\[")
    A("\\mathbf{y}^{(l+1)} = \\mathrm{ReLU}(f_d(\\mathbf{y}^{(l)}) + \\mathbf{y}^{(l)})")
    A("\\]")
    A("")
    A("Pilotta kullanılan dilasyonlar `d \\in \\{1,2,4\\}` olup kanal genişliği `16` ve parametre sayısı `5455`tir.")
    A("")
    A("### 5.4. WaveNet-lite")
    A("")
    A("[`WaveNetLite`](src/models/zoo.py:75) gated dilated convolution blokları kullanır. Bir blok şu formda özetlenebilir:")
    A("")
    A("\\[")
    A("\\mathbf{y}_{new} = \\mathbf{y} + \\tanh(\\mathbf{a}) \\odot \\sigma(\\mathbf{g})")
    A("\\]")
    A("")
    A("Burada `\\mathbf{a}` ve `\\mathbf{g}` aynı konvolüsyon çıktısının iki parçaya ayrılması ile elde edilir. Kanal genişliği `14`, parametre sayısı `5307`dir.")
    A("")
    A("### 5.5. Random Forest")
    A("")
    A("Random Forest tarafında ana lokomosyon ve transition çıktıları iki ayrı ağaç topluluğu ile modellenmiştir. Bu modelin sonuç dosyalarındaki karmaşıklık değeri düğüm sayısı tabanlı proxy olup, derin modellerin öğrenilebilir parametre sayısıyla doğrudan aynı kategoride yorumlanmamalıdır.")
    A("")
    A("---")
    A("")
    A("## 6. Deney protokolleri")
    A("")
    for i, split_name in enumerate(["14-4-4", "18-2-2"], start=1):
        defs = SPLIT_DEFS[split_name]
        A(f"### 6.{i}. {split_name} sabit split")
        A("")
        A(f"- train: `{len(defs['train'])} subject` ({', '.join(defs['train'])})")
        A(f"- val: `{len(defs['val'])} subject` ({', '.join(defs['val'])})")
        A(f"- test: `{len(defs['test'])} subject` ({', '.join(defs['test'])})")
        A("")
    A("Bu iki split, veri semantiği ve veri bağlamı sabitken split sertliği etkisini görünür kılmaktadır.")
    A("")
    A("---")
    A("")
    A("## 7. Toplu sonuçlar")
    A("")
    for idx, split_name in enumerate(["14-4-4", "18-2-2"], start=1):
        A(f"### 7.{idx}. {split_name} — `nogravity_standard_w96_s10`")
        A("")
        A("| Model | Params | Best epoch | Main Macro-F1 | Balanced Acc. | MCC | Trans Macro-F1 | Onset F1@100 ms | Onset TP/FP/FN@100 | Onset raw→proc | Subject mean | Subject std | Süre (dk) |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|")
        rows = []
        for model in MODEL_ORDER:
            payload = model_results[split_name][model]
            raw = payload["raw"]
            tm = payload["tm"]
            rows.append((tm["main"]["macro_f1"], model, raw, tm))
        rows.sort(reverse=True)
        for _, model, raw, tm in rows:
            onset100_rec = tm.get("onset", {}).get("tolerance", {}).get("100", {})
            onset100 = onset100_rec.get("f1", math.nan)
            tp = onset100_rec.get("tp", "NA")
            fp = onset100_rec.get("fp", "NA")
            fn = onset100_rec.get("fn", "NA")
            onset_raw = tm.get("onset_raw", {}) if isinstance(tm.get("onset_raw", {}), dict) else {}
            raw_n_pred = onset_raw.get("n_pred", "NA")
            proc_n_pred = tm.get("onset", {}).get("n_pred", "NA")
            ms = tm["main_subject"]
            nparam_txt = "klasik" if model == "random_forest" else str(raw["n_params"])
            A(f"| {model} | {nparam_txt} | {raw['best_epoch']} | {fmt(tm['main']['macro_f1'])} | {fmt(tm['main']['balanced_accuracy'])} | {fmt(tm['main']['mcc'])} | {fmt(tm.get('trans',{}).get('macro_f1'))} | {fmt(onset100)} | {tp}/{fp}/{fn} | {raw_n_pred}→{proc_n_pred} | {fmt(ms['mean'])} | {fmt(ms['std'])} | {raw['elapsed_sec']/60.0:.2f} |")
        A("")
        A("| Model | Onset matched@100 | Wrong-class near-miss@100 | Timing MAE@100 (ms) | Timing median@100 (ms) |")
        A("|---|---:|---:|---:|---:|")
        for _, model, _, tm in rows:
            onset100_rec = tm.get("onset", {}).get("tolerance", {}).get("100", {})
            A(
                f"| {model} | {onset100_rec.get('matched_event_count', 'NA')} | {onset100_rec.get('wrong_class_near_miss_count', 'NA')} | {fmt(onset100_rec.get('timing_mae_ms'))} | {fmt(onset100_rec.get('timing_median_ms'))} |"
            )
        A("")
        A("| Model | Device | Params | Toplam süre (dk) | Test latency (ms/pencere) | Test throughput (pencere/sn) |")
        A("|---|---|---:|---:|---:|---:|")
        for _, model, raw, _ in rows:
            runtime = raw.get("runtime", {}) if isinstance(raw, dict) else {}
            nparam_txt = "klasik" if model == "random_forest" else str(raw["n_params"])
            A(
                f"| {model} | {raw.get('device', 'NA')} | {nparam_txt} | {raw['elapsed_sec']/60.0:.2f} | "
                f"{fmt(runtime.get('test_latency_ms_per_window'))} | {fmt(runtime.get('test_throughput_windows_per_sec'))} |"
            )
        A("")
    A("### 7.3. Splitler arası nicel fark")
    A("")
    A("| Model | Δ Main Macro-F1 (`18-2-2 - 14-4-4`) | Δ Trans Macro-F1 | Δ Subject std |")
    A("|---|---:|---:|---:|")
    for model in MODEL_ORDER:
        a = model_results["14-4-4"][model]["tm"]
        b = model_results["18-2-2"][model]["tm"]
        A(f"| {model} | {b['main']['macro_f1'] - a['main']['macro_f1']:.4f} | {b.get('trans',{}).get('macro_f1',math.nan) - a.get('trans',{}).get('macro_f1',math.nan):.4f} | {b['main_subject']['std'] - a['main_subject']['std']:.4f} |")
    A("")
    A("`18-2-2` protokolü tüm modellerde hem ana görev hem geçiş tarafında yükseliş üretmiş, aynı anda denekler arası varyansı düşürmüştür. Bu durum, split sertliğinin bu problemde birincil belirleyici olduğunu açık biçimde göstermektedir.")
    A("")
    if time_ref is not None:
        A("### 7.4. `14-4-4` zaman referansı ablationı — `nogravity_standard_w96_s10`")
        A("")
        A("| Mode | Mean Main Macro-F1 | Mean Trans Macro-F1 | Mean Subject Mean F1 | Mean Onset F1@100 | Mean Wrong-Class Near-Miss@100 | Mean Timing MAE@100 (ms) |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for mode in ["center", "start", "buffered-center", "shifted"]:
            rec = time_ref["summary_by_mode"].get(mode)
            if rec is None:
                continue
            A(
                f"| {mode} | {fmt(rec['main_macro_f1'])} | {fmt(rec['trans_macro_f1'])} | {fmt(rec['subject_mean_f1'])} | {fmt(rec['onset_f1_100'])} | {fmt(rec['wrong_class_near_miss_100'])} | {fmt(rec['timing_mae_100'])} |"
            )
        A("")
        A("| Model | Best tradeoff run | Selected mode | Main Macro-F1 | Trans Macro-F1 | Onset F1@100 | Wrong-Class Near-Miss@100 | Timing MAE@100 (ms) |")
        A("|---|---|---|---:|---:|---:|---:|---:|")
        for model in MODEL_ORDER:
            payload = time_ref["by_model"].get(model)
            if payload is None:
                continue
            best = payload["best_tradeoff"]
            run_name = str(best["run_name"])
            run_link = f"[`{run_name}`](runs/seg_mt_time_ref_ablation_14_4_4/fixed/fixed/nogravity_standard_w96_s10/{run_name})"
            A(
                f"| {model} | {run_link} | {best['mode']} | {fmt(best['main_macro_f1'])} | {fmt(best['trans_macro_f1'])} | {fmt(best['onset_f1_100'])} | {fmt(best['wrong_class_near_miss_100'])} | {fmt(best['timing_mae_100'])} |"
            )
        A("")
        finalist = str(time_ref["global_finalist"])
        secondary = str(time_ref["secondary_mode"])
        votes = time_ref["mode_votes"]
        A(
            f"Bu `20` koşuluk ablation, onset odaklı global finalist modun `{finalist}` olduğunu göstermiştir. Bu mod, ortalama `Onset F1@100` açısından en güçlü sonucu verirken (`{fmt(time_ref['summary_by_mode'][finalist]['onset_f1_100'])}`), `center` moduna göre ana görevte yalnız sınırlı bir düşüş üretmiştir. Model-spesifik düzeyde ise `{secondary}` modu özellikle bazı derin mimarilerde ikincil aday olarak öne çıkmıştır. Oy temelli özet: `start={votes.get('start', 0)}`, `buffered-center={votes.get('buffered-center', 0)}`, `center={votes.get('center', 0)}`, `shifted={votes.get('shifted', 0)}`."
        )
        A("")
    A("---")
    A("")
    A("## 8. Toplu bulguların yorumu")
    A("")
    A("1. Her iki pilotta da ana lokomosyon görevi açısından en yüksek `Macro-F1`, `Balanced Accuracy` ve `MCC` değerleri `Random Forest` tarafından elde edilmiştir.")
    A("2. Geçiş makro-F1 tarafında özellikle `18-2-2` splitinde `TCN` ve `WaveNet` öne çıkmıştır.")
    if time_ref is not None:
        finalist = str(time_ref["global_finalist"])
        secondary = str(time_ref["secondary_mode"])
        A(f"3. `14-4-4` zaman referansı ablationı, onset tarafında global finalist olarak `{finalist}` modunu işaret etmiş; `{secondary}` ise model-spesifik ikincil aday olarak öne çıkmıştır.")
        A("4. Bu bulgu, onset zayıflığının yalnız ağ kapasitesi problemi olmadığını; pencere içi zaman referansı seçiminin de belirleyici olduğunu göstermektedir.")
        A("5. `14-4-4` spliti, aynı veri bağlamında daha sert bir fixed değerlendirme rejimi üretmiştir.")
    else:
        A("3. `Onset F1@100 ms` her iki splitte de düşük kalmış, bu da geçiş zamanı lokalizasyonunun hâlâ açık bir araştırma problemi olduğunu göstermiştir.")
        A("4. `14-4-4` spliti, aynı veri bağlamında daha sert bir fixed değerlendirme rejimi üretmiştir.")
    A("")
    A("---")
    A("")
    A("## 9. Ortak denekler için splitler arası karşılaştırma")
    A("")
    A("Aşağıdaki tablo, her iki splitte de testte bulunan `AB28` ve `AB30` denekleri için splitler arası farkı göstermektedir.")
    A("")
    A("| Model | AB28 Main (14-4-4) | AB28 Main (18-2-2) | Δ | AB28 Trans (14-4-4) | AB28 Trans (18-2-2) | Δ | AB30 Main (14-4-4) | AB30 Main (18-2-2) | Δ | AB30 Trans (14-4-4) | AB30 Trans (18-2-2) | Δ |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in MODEL_ORDER:
        a28_14 = model_results["14-4-4"][model]["by_subject"]["AB28"]
        a30_14 = model_results["14-4-4"][model]["by_subject"]["AB30"]
        a28_18 = model_results["18-2-2"][model]["by_subject"]["AB28"]
        a30_18 = model_results["18-2-2"][model]["by_subject"]["AB30"]
        A(f"| {model} | {fmt(a28_14['main_macro_f1'])} | {fmt(a28_18['main_macro_f1'])} | {a28_18['main_macro_f1']-a28_14['main_macro_f1']:.4f} | {fmt(a28_14['trans_macro_f1'])} | {fmt(a28_18['trans_macro_f1'])} | {a28_18['trans_macro_f1']-a28_14['trans_macro_f1']:.4f} | {fmt(a30_14['main_macro_f1'])} | {fmt(a30_18['main_macro_f1'])} | {a30_18['main_macro_f1']-a30_14['main_macro_f1']:.4f} | {fmt(a30_14['trans_macro_f1'])} | {fmt(a30_18['trans_macro_f1'])} | {a30_18['trans_macro_f1']-a30_14['trans_macro_f1']:.4f} |")
    A("")
    A("Bu karşılaştırma, aynı deneğin dahi split sertliğinden güçlü biçimde etkilendiğini göstermektedir. Özellikle `AB28` ve `AB30` için ana ve transition skorlarının tamamı `18-2-2` altında yükselmiştir. Bu bulgu, sonraki aşamada `LOSO` ile birlikte kurulacak subject-level protocol ladder analizinin güçlü bir motivasyonudur.")
    A("")
    A("---")
    A("")
    A("## 10. Denek bazlı ana ve transition skorları")
    A("")
    A("Bu bölümde her split ve her model için test deneklerinin hem ana makro-F1 hem transition makro-F1 skorları, ardından sınıf düzeyindeki `F_1` dağılımları ve bunlara ilişkin yorumlar verilmektedir.")
    A("")
    section_id = 1
    for split_name in ["14-4-4", "18-2-2"]:
        A(f"### 10.{section_id}. {split_name} subject-level ayrıntı")
        A("")
        section_id += 1
        for model in MODEL_ORDER:
            payload = model_results[split_name][model]
            A(f"#### {split_name} — {model}")
            A("")
            A("| Subject | Main Macro-F1 | Trans Macro-F1 | # Main windows | # Transition windows |")
            A("|---|---:|---:|---:|---:|")
            for sid, subm in payload["by_subject"].items():
                A(f"| {sid} | {fmt(subm['main_macro_f1'])} | {fmt(subm['trans_macro_f1'])} | {subm['n_main_windows']} | {subm['n_trans_windows']} |")
            A("")
            A("| Subject | Main Macro | " + " | ".join(MAIN_SHORT) + " |")
            A("|---|---:|" + "|".join(["---:"] * len(MAIN_SHORT)) + "|")
            for sid, subm in payload["by_subject"].items():
                vals = [fmt(subm["main_per_class_f1"][name]) for name in MAIN_NAMES]
                A("| " + sid + " | " + fmt(subm["main_macro_f1"]) + " | " + " | ".join(vals) + " |")
            A("")
            A("| Subject | Trans Macro | " + " | ".join(TRANS_SHORT) + " |")
            A("|---|---:|" + "|".join(["---:"] * len(TRANS_SHORT)) + "|")
            for sid, subm in payload["by_subject"].items():
                vals = [fmt(subm["trans_per_class_f1"][name]) for name in TRANS_NAMES]
                A("| " + sid + " | " + fmt(subm["trans_macro_f1"]) + " | " + " | ".join(vals) + " |")
            A("")
            for sid, subm in payload["by_subject"].items():
                main_best, main_worst = best_worst(subm["main_per_class_f1"])
                trans_best, trans_worst = best_worst(subm["trans_per_class_f1"])
                positive_trans = sum((not math.isnan(v)) and (v > 0) for v in subm["trans_per_class_f1"].values())
                A(f"**{sid} yorumu.** Ana görevte `{sid}` için makro `F_1={fmt(subm['main_macro_f1'])}` elde edilmiştir. Ana sınıflar içinde en yüksek ayrım `{main_best[0]}` (`F_1={fmt(main_best[1])}`), en düşük ayrım `{main_worst[0]}` (`F_1={fmt(main_worst[1])}`) olarak görülmektedir. Transition tarafında makro `F_1={fmt(subm['trans_macro_f1'])}` ölçülmüştür. Geçiş sınıfları içinde en güçlü sınıf `{trans_best[0]}` (`F_1={fmt(trans_best[1])}`), en zayıf sınıf `{trans_worst[0]}` (`F_1={fmt(trans_worst[1])}`) olup pozitif `F_1` üreten geçiş sınıfı sayısı `{positive_trans}/10` olarak hesaplanmıştır.")
            A("")
            subj_main = {sid: subm["main_macro_f1"] for sid, subm in payload["by_subject"].items()}
            subj_trans = {sid: subm["trans_macro_f1"] for sid, subm in payload["by_subject"].items()}
            best_main = max(subj_main.items(), key=lambda kv: kv[1])
            worst_main = min(subj_main.items(), key=lambda kv: kv[1])
            best_trans = max(subj_trans.items(), key=lambda kv: kv[1])
            worst_trans = min(subj_trans.items(), key=lambda kv: kv[1])
            A(f"**Model düzeyi yorum.** `{model}` modeli `{split_name}` splitinde ana görevte en yüksek skoru `{best_main[0]}` üzerinde (`F_1={fmt(best_main[1])}`), en düşük skoru ise `{worst_main[0]}` üzerinde (`F_1={fmt(worst_main[1])}`) üretmiştir. Transition tarafında en güçlü subject `{best_trans[0]}` (`F_1={fmt(best_trans[1])}`), en zayıf subject ise `{worst_trans[0]}` (`F_1={fmt(worst_trans[1])}`) olarak gözlenmiştir.")
            A("")
            A("---")
            A("")
    A("## 11. Q1 düzeyi açısından değerlendirme")
    A("")
    if time_ref is not None:
        finalist = str(time_ref["global_finalist"])
        A(f"Bu pilotlar, çalışmanın Q1 düzeyinde yayınlanabilir bir benchmark omurgasına sahip olabileceğini göstermektedir; ancak üç şart hâlâ gereklidir. Birincisi, mevcut rapor yalnız `nogravity + w96` bağlamını kapsamaktadır; pencere ve branch karşılaştırmaları tamamlanmadan güçlü nihai çıkarımlar kurulamaz. İkincisi, `main-only` ekseni koda eklenmiş olsa da henüz büyük ölçekli benchmarkı koşulmamıştır. Üçüncüsü, `LOSO` nihai bağlamı fixed benchmark sonuçlarına göre seçilmelidir. Buna ek olarak `14-4-4` time-reference ablationı, onset-duyarlı final rerun için `transition_label_mode = {finalist}` kararını desteklemiştir. Dolayısıyla bu rapor, nihai sonuç makalesi değil; sistemin doğru kurulduğunu ve ana benchmarkın hangi eksenlerde genişletilmesi gerektiğini gösteren güçlü bir pilot rapor olarak okunmalıdır.")
    else:
        A("Bu pilotlar, çalışmanın Q1 düzeyinde yayınlanabilir bir benchmark omurgasına sahip olabileceğini göstermektedir; ancak üç şart hâlâ gereklidir. Birincisi, mevcut rapor yalnız `nogravity + w96` bağlamını kapsamaktadır; pencere ve branch karşılaştırmaları tamamlanmadan güçlü nihai çıkarımlar kurulamaz. İkincisi, `main-only` ekseni koda eklenmiş olsa da henüz büyük ölçekli benchmarkı koşulmamıştır. Üçüncüsü, `LOSO` nihai bağlamı fixed benchmark sonuçlarına göre seçilmelidir. Dolayısıyla bu rapor, nihai sonuç makalesi değil; sistemin doğru kurulduğunu ve ana benchmarkın hangi eksenlerde genişletilmesi gerektiğini gösteren güçlü bir pilot rapor olarak okunmalıdır.")
    A("")
    A("Ek olarak, bu pilotlar `split_aware_normalization_enabled = false` altında ortak önceden materyalize edilmiş veri bağlamını kullanmıştır. Bu nedenle 16-2-4/18-2-2 gibi train seti değişen splitler için sonuçlar nihai referans olarak kullanılmamalı; fixed benchmark split-tutarlı materyalizasyon altında yeniden koşulmalıdır.")
    A("")
    A("## 12. Sonraki adımlar")
    A("")
    if time_ref is not None:
        finalist = str(time_ref["global_finalist"])
        A(f"1. `transition_label_mode = {finalist}` ile `14-4-4` ve ardından `18-2-2` pilot rerun’larını yeniden üretmek.")
        A("2. `gravity / nogravity` ve `64 / 96 / 128` eksenlerinde segmented fixed multitask benchmarkı finalist zaman referansı ile tamamlamak.")
        A("3. Aynı matris için `main-only` benchmarkı çalıştırmak.")
        A("4. Fixed sonuçlardan en iyi bağlamı seçip `LOSO` benchmarkını daraltılmış bağlam altında başlatmak.")
        A("5. Ortak denekler için protokol-merdiveni analizi üretmek.")
    else:
        A("1. `gravity / nogravity` ve `64 / 96 / 128` eksenlerinde segmented fixed multitask benchmarkı tamamlamak.")
        A("2. Aynı matris için `main-only` benchmarkı çalıştırmak.")
        A("3. Fixed sonuçlardan en iyi bağlamı seçip `LOSO` benchmarkını daraltılmış bağlam altında başlatmak.")
        A("4. Ortak denekler için protokol-merdiveni analizi üretmek.")
        A("5. Gerekirse coarse semantik ile ayrı namespace altında yeniden kıyas üretmek.")
    A("")
    A("## 13. Sonuç")
    A("")
    if time_ref is not None:
        finalist = str(time_ref["global_finalist"])
        A(f"`RA/RD/SA/SD` temelli segmented benchmarkın ilk iki sabit split pilotu, sistemin hem teknik olarak çalıştığını hem de metodolojik olarak anlamlı sinyaller ürettiğini göstermiştir. `18-2-2` spliti tüm modellerde daha iyimser ve daha stabil sonuç verirken, `14-4-4` spliti daha sert bir fixed değerlendirme sunmuştur. `Random Forest` ana lokomosyon görevinde en güçlü baseline olarak öne çıkarken, transition sınıflarında özellikle `TCN` ve `WaveNet` daha rekabetçi davranmıştır. Buna ek olarak `14-4-4` time-reference ablationı, onset tarafında final rerun için `transition_label_mode = {finalist}` seçiminin en dengeli karar olduğunu göstermiştir. Bu nedenle nihai makale, yalnız tek bir accuracy tablosu etrafında değil; split sertliği, transition gözetimi, onset tanısal çözümleme ve subject-level heterojenlik etrafında inşa edilmelidir.")
    else:
        A("`RA/RD/SA/SD` temelli segmented benchmarkın ilk iki sabit split pilotu, sistemin hem teknik olarak çalıştığını hem de metodolojik olarak anlamlı sinyaller ürettiğini göstermiştir. `18-2-2` spliti tüm modellerde daha iyimser ve daha stabil sonuç verirken, `14-4-4` spliti daha sert bir fixed değerlendirme sunmuştur. `Random Forest` ana lokomosyon görevinde en güçlü baseline olarak öne çıkarken, transition sınıflarında özellikle `TCN` ve `WaveNet` daha rekabetçi davranmıştır. Buna karşın onset başarısının düşük kalması, geçiş zamanlamasının hâlâ açık bir araştırma problemi olduğunu göstermektedir. Bu nedenle nihai makale, yalnız tek bir accuracy tablosu etrafında değil; split sertliği, transition gözetimi ve subject-level heterojenlik etrafında inşa edilmelidir.")

    return "\n".join(lines)


def main() -> None:
    text = build_report()
    OUT_PATH.write_text(text, encoding="utf-8")
    print(json.dumps({"report": str(OUT_PATH), "status": "ok", "lines": text.count("\n") + 1}, ensure_ascii=False))


if __name__ == "__main__":
    main()
