"""
Staj Ara Raporu Görsel Üretim Betiği (plots/rapor_gorselleri/).

Bu betik, VIO Data Analyzer projesi kapsamında staj ara raporunda doğrudan
kullanılabilecek yüksek çözünürlüklü (300 DPI) Türkçe teknik diyagramları ve
analiz grafiklerini üretir:
1. 01_sistem_mimarisi_pipeline.png / .svg
2. 02_eskf_msckf_mimari_semasi.png / .svg
3. 03_ivmeolcer_zaman_serisi_tr.png
4. 04_jiroskop_zaman_serisi_tr.png
5. 05_ornekleme_araligi_jitter_tr.png
6. 06_istatistiksel_dagilimlar_tr.png
7. 07_filtre_karsilastirma_ivme_tr.png
8. 08_filtre_karsilastirma_jiroskop_tr.png
9. 09_frekans_spektrumu_psd_tr.png
10. 10_faz_gecikmesi_analizi_tr.png
11. 11_gurultu_azaltma_performans_tr.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.signal import freqz, sosfreqz, welch, butter

from src.data_loader import load_imu_csv, save_synthetic_sample_files
from src.filtering import (
    apply_butterworth_to_imu,
    apply_moving_average_to_imu,
    butterworth_lowpass_filter,
    compare_raw_and_filtered,
    moving_average_filter,
)

OUTPUT_DIR = Path("plots/rapor_gorselleri")
DPI = 300


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str = "#f0f4f8",
    edgecolor: str = "#1f4e78",
    title_color: str = "#0d253f",
    fontsize_title: float = 10.5,
    fontsize_sub: float = 8.5,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h * 0.72,
        title,
        ha="center",
        va="center",
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2.0,
        y + h * 0.32,
        subtitle,
        ha="center",
        va="center",
        fontsize=fontsize_sub,
        color="#2c3e50",
        zorder=4,
        linespacing=1.25,
    )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#34495e",
    label: str | None = None,
    label_offset: tuple[float, float] = (0.0, 0.018),
) -> None:
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=color,
        linewidth=1.8,
        shrinkA=2,
        shrinkB=2,
        zorder=5,
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(arrow)
    if label:
        mx = 0.5 * (x1 + x2) + label_offset[0]
        my = 0.5 * (y1 + y2) + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=color, linewidth=0.6, alpha=0.95),
            zorder=6,
        )


def generate_architecture_diagram(out_dir: Path) -> None:
    """1. Sistem Mimarisi ve Veri Akış Diyagramı."""
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.suptitle(
        "VIO Data Analyzer — Sistem Mimarisi ve Modüler Veri İşleme Hattı (Pipeline)",
        fontsize=14,
        fontweight="bold",
        color="#0d253f",
        y=0.96,
    )

    # Katman Arka Plan Kutuları
    layers = [
        (0.03, 0.54, 0.20, 0.36, "1. VERİ GİRİŞ KATMANI", "#eaf2f8", "#5499c7"),
        (0.27, 0.54, 0.21, 0.36, "2. DOĞRULAMA & YÜKLEME", "#e8f8f5", "#48c9b0"),
        (0.52, 0.54, 0.21, 0.36, "3. ANALİZ & FİLTRELEME", "#fef9e7", "#f4d03f"),
        (0.77, 0.54, 0.20, 0.36, "4. ÇIKTI & GÖRSELLEŞTİRME", "#f5eef8", "#af7ac5"),
    ]
    for lx, ly, lw, lh, ltitle, lbg, ledge in layers:
        panel = FancyBboxPatch(
            (lx, ly),
            lw,
            lh,
            boxstyle="round,pad=0.01,rounding_size=0.015",
            facecolor=lbg,
            edgecolor=ledge,
            linewidth=1.2,
            linestyle="--",
            alpha=0.55,
            zorder=1,
        )
        ax.add_patch(panel)
        ax.text(
            lx + lw / 2.0,
            ly + lh - 0.025,
            ltitle,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#34495e",
        )

    # 1. Veri Giriş Kutuları
    _draw_box(
        ax,
        0.045,
        0.73,
        0.17,
        0.12,
        "Standart VIO CSV",
        "timestamp [s]\nax, ay, az [m/s²]\ngx, gy, gz [rad/s]",
        facecolor="#ffffff",
        edgecolor="#2874a6",
    )
    _draw_box(
        ax,
        0.045,
        0.57,
        0.17,
        0.12,
        "EuRoC MAV Veri Seti",
        "#timestamp [ns]\nw_RS_S [rad/s], a_RS_S [m/s²]\n(ASL ETH Zürich Formatı)",
        facecolor="#ffffff",
        edgecolor="#2874a6",
    )

    # 2. Veri Yükleyici (data_loader.py)
    _draw_box(
        ax,
        0.285,
        0.62,
        0.18,
        0.20,
        "src/data_loader.py",
        "• Otomatik Şema Algılama\n• ns → s Birim Dönüşümü\n• Eksik Veri Politikaları\n  (raise / drop / interpolate)\n• Monotonluk & Δt Kontrolü",
        facecolor="#ffffff",
        edgecolor="#148f77",
        fontsize_sub=8.0,
    )

    # 3. İstatistik & Dijital Filtreleme
    _draw_box(
        ax,
        0.535,
        0.73,
        0.18,
        0.13,
        "src/imu_analysis.py\nsrc/statistics.py",
        "• Ortalama, Std, RMS, Min/Max\n• Beyaz Gürültü Yoğunluğu (σ_d)\n• Δt Jitter & Kesinti Analizi",
        facecolor="#ffffff",
        edgecolor="#b7950b",
        fontsize_title=9.5,
        fontsize_sub=7.8,
    )
    _draw_box(
        ax,
        0.535,
        0.56,
        0.18,
        0.13,
        "src/filtering.py",
        "• Hareketli Ortalama (MA)\n• Butterworth AGF (SOS)\n• Nedensel & Sıfır-Faz Modları",
        facecolor="#ffffff",
        edgecolor="#b7950b",
        fontsize_title=9.5,
        fontsize_sub=7.8,
    )

    # 4. Görselleştirme ve Çıktılar
    _draw_box(
        ax,
        0.785,
        0.73,
        0.17,
        0.13,
        "src/visualization.py",
        "• Zaman Serisi Grafikleri\n• Δt ve Dağılım Histogramları\n• Filtre Karşılaştırma (PNG)",
        facecolor="#ffffff",
        edgecolor="#7d3c98",
        fontsize_title=9.5,
        fontsize_sub=7.8,
    )
    _draw_box(
        ax,
        0.785,
        0.56,
        0.17,
        0.13,
        "PlotJuggler & CSV",
        "• İşlenmiş IMU CSV Çıktıları\n• plotjuggler_vio_layout.xml\n• Gerçek Zamanlı İnceleme",
        facecolor="#ffffff",
        edgecolor="#7d3c98",
        fontsize_title=9.5,
        fontsize_sub=7.8,
    )

    # Alt Katman: Orkestrasyon, Test ve Araştırma Altyapısı
    _draw_box(
        ax,
        0.045,
        0.12,
        0.28,
        0.28,
        "CLI Orkestrasyonu (src/main.py)",
        "• Komut Satırı Parametre Yönetimi\n  (--input, --ma-window, --bw-cutoff, --bw-order)\n• Uçtan Uca Otomatik Boru Hattı Çalıştırma\n• Konsol Mühendislik Özet Tablosu",
        facecolor="#ebf5fb",
        edgecolor="#1b4f72",
        fontsize_sub=8.2,
    )
    _draw_box(
        ax,
        0.36,
        0.12,
        0.28,
        0.28,
        "Doğrulama & Birim Testleri (tests/)",
        "• 20 Otomatik Pytest Birim Testi\n• test_data_loader.py (9 Test)\n• test_statistics.py (6 Test)\n• test_filtering.py (5 Test - Nyquist & Kenar Durumlar)",
        facecolor="#e8f8f5",
        edgecolor="#117864",
        fontsize_sub=8.2,
    )
    _draw_box(
        ax,
        0.675,
        0.12,
        0.28,
        0.28,
        "Teorik VIO & Filtre Araştırması (docs/)",
        "• KALMAN_FILTERS.md (KF, EKF, ESKF Matematiği)\n• MSCKF_RESEARCH.md (Durum Klonlama & Nullspace)\n• PLOTJUGGLER_RESEARCH.md (Mimari & Eklentiler)\n• DEVELOPMENT_LOG.md (Faz 1–7 Mühendislik Kaydı)",
        facecolor="#fef9e7",
        edgecolor="#9a7d0a",
        fontsize_sub=8.2,
    )

    # Oklar (Veri Akışı)
    _draw_arrow(ax, 0.215, 0.79, 0.285, 0.74, "#2874a6")
    _draw_arrow(ax, 0.215, 0.63, 0.285, 0.68, "#2874a6")
    _draw_arrow(ax, 0.465, 0.75, 0.535, 0.79, "#148f77", "Doğrulanmış\nDataFrame", (0.0, 0.04))
    _draw_arrow(ax, 0.465, 0.69, 0.535, 0.63, "#148f77")
    _draw_arrow(ax, 0.625, 0.73, 0.625, 0.69, "#b7950b", "fs [Hz]", (0.035, 0.0))
    _draw_arrow(ax, 0.715, 0.79, 0.785, 0.79, "#7d3c98")
    _draw_arrow(ax, 0.715, 0.625, 0.785, 0.75, "#7d3c98")
    _draw_arrow(ax, 0.715, 0.625, 0.785, 0.625, "#7d3c98")

    # Orkestrasyon bağlantı okları
    _draw_arrow(ax, 0.185, 0.40, 0.375, 0.62, "#1b4f72", "Pipeline Çağrısı", (-0.04, 0.02))
    _draw_arrow(ax, 0.50, 0.40, 0.50, 0.54, "#117864", "Pytest Doğrulaması", (0.06, 0.0))

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "01_sistem_mimarisi_pipeline.png", dpi=DPI)
    fig.savefig(out_dir / "01_sistem_mimarisi_pipeline.svg")
    plt.close(fig)


def generate_eskf_msckf_diagram(out_dir: Path) -> None:
    """2. Kalman Filtresi (ESKF) ve MSCKF Görsel-Ataletsel Odometri Şeması."""
    fig, ax = plt.subplots(figsize=(13.5, 7.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.suptitle(
        "Görsel-Ataletsel Odometri (VIO): ESKF Durum Yayılımı ve MSCKF Kamera Güncelleme Şeması",
        fontsize=13.5,
        fontweight="bold",
        color="#0d253f",
        y=0.96,
    )

    # Üst Kısım: Yüksek Frekanslı IMU Yayılımı (Propagation)
    panel_imu = FancyBboxPatch(
        (0.03, 0.53),
        0.94,
        0.37,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor="#ebf5fb",
        edgecolor="#2e86c1",
        linewidth=1.5,
        linestyle="--",
        alpha=0.6,
        zorder=1,
    )
    ax.add_patch(panel_imu)
    ax.text(
        0.50,
        0.875,
        "YÜKSEK FREKANSLI ATALETSEL YAYILIM KATMANI (IMU Strapdown Propagation — 200 Hz)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1b4f72",
    )

    _draw_box(
        ax,
        0.05,
        0.60,
        0.20,
        0.22,
        "6-Eksen IMU Ölçümü",
        "İvmeölçer: f_m = a + b_a + n_a\nJiroskop: ω_m = ω + b_g + n_g\n(Gürültü Yoğunluğu: σ_a, σ_g\nÖn-Analiz: VIO Data Analyzer)",
        facecolor="#ffffff",
        edgecolor="#1f618d",
        fontsize_sub=8.0,
    )

    _draw_box(
        ax,
        0.31,
        0.60,
        0.27,
        0.22,
        "Nominal Durum İntegrasyonu",
        "x_nom = [p_WB, v_WB, q_WB, b_a, b_g]\n• Quaternion Kinematik Yayılımı\n• Yerçekimi Telafili Hız/Konum\n• Doğrusal Olmayan Dinamikler",
        facecolor="#ffffff",
        edgecolor="#1f618d",
        fontsize_sub=8.0,
    )

    _draw_box(
        ax,
        0.64,
        0.60,
        0.30,
        0.22,
        "Hata Durumu (ESKF) Kovaryans Yayılımı",
        "δx = [δp, δv, δθ, δb_a, δb_g] ∈ R¹⁵\nP_{k+1|k} = Φ_k P_{k|k} Φ_k^T + G_k Q_d G_k^T\n• Minimal 3-DoF Yönelim Hatası (δθ ∈ so(3))\n• Tekillik (Singularity) İçermeyen Kovaryans",
        facecolor="#ffffff",
        edgecolor="#1f618d",
        fontsize_sub=8.0,
    )

    _draw_arrow(ax, 0.25, 0.71, 0.31, 0.71, "#1f618d", "200 Hz", (0.0, 0.025))
    _draw_arrow(ax, 0.58, 0.71, 0.64, 0.71, "#1f618d", "Jakobiyen (F, G)", (0.0, 0.025))

    # Alt Kısım: MSCKF Kamera Ölçüm Güncellemesi (20-30 Hz)
    panel_cam = FancyBboxPatch(
        (0.03, 0.06),
        0.94,
        0.41,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor="#e8f8f5",
        edgecolor="#17a589",
        linewidth=1.5,
        linestyle="--",
        alpha=0.6,
        zorder=1,
    )
    ax.add_patch(panel_cam)
    ax.text(
        0.50,
        0.44,
        "DÜŞÜK FREKANSLI GÖRSEL GÜNCELLEME KATMANI (MSCKF Çoklu-Durum Kısıtlamalı Güncelleme — 20–30 Hz)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#0e6251",
    )

    _draw_box(
        ax,
        0.05,
        0.12,
        0.20,
        0.26,
        "Kamera & Kayan Pencere\n(State Cloning)",
        "• Yeni Kare Geldiğinde\n  Kamera Pozu Klonlanır:\n  x_Cam = [q_{WC_i}, p_{WC_i}]\n• N Adet Geçmiş Kamera Pozu\n  Durum Vektöründe Tutulur",
        facecolor="#ffffff",
        edgecolor="#117864",
        fontsize_title=9.5,
        fontsize_sub=7.8,
    )

    _draw_box(
        ax,
        0.30,
        0.12,
        0.22,
        0.26,
        "Çoklu-Görünüm Geometrisi\n& Doğrusallaştırma",
        "• 2B Görsel Özellik İzleme\n• 3B Nokta Üçgenleme (p_f)\n• Yeniden İzdüşüm Hatası:\n  r_j ≈ H_X δx + H_f δp_f + n\n• 3B Noktalar Duruma Eklenmez!",
        facecolor="#ffffff",
        edgecolor="#117864",
        fontsize_title=9.5,
        fontsize_sub=7.8,
    )

    _draw_box(
        ax,
        0.57,
        0.12,
        0.18,
        0.26,
        "Sol Sıfır Uzayı İzdüşümü\n(Nullspace Projection)",
        "• A^T H_f = 0 Seçimiyle\n  δp_f Hatası Yok Edilir:\n  r_0 = A^T r = H_0 δx + n_0\n• O(M) Doğrusal Karmaşıklık\n  (EKF-SLAM'de O(M³))",
        facecolor="#ffffff",
        edgecolor="#117864",
        fontsize_title=9.5,
        fontsize_sub=7.8,
    )

    _draw_box(
        ax,
        0.79,
        0.12,
        0.16,
        0.26,
        "ESKF Düzeltmesi &\nHata Sıfırlama",
        "• Kalman Kazancı K Hesabı\n• Nominal Durum Enjeksiyonu:\n  x ← x ⊞ δx̂\n• δx ← 0 Sıfırlama\n• Geri Besleme (Bias Düzeltme)",
        facecolor="#ffffff",
        edgecolor="#117864",
        fontsize_title=9.5,
        fontsize_sub=7.8,
    )

    _draw_arrow(ax, 0.25, 0.25, 0.30, 0.25, "#117864")
    _draw_arrow(ax, 0.52, 0.25, 0.57, 0.25, "#117864")
    _draw_arrow(ax, 0.75, 0.25, 0.79, 0.25, "#117864")

    # Katman Arası Bağlantılar
    _draw_arrow(ax, 0.15, 0.60, 0.15, 0.38, "#2874a6", "Kamera Anında Poz Klonlama", (0.0, 0.015))
    _draw_arrow(ax, 0.87, 0.38, 0.87, 0.60, "#b03a2e", "Nominal Durum & Bias Güncelleme", (0.0, 0.015))

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "02_eskf_msckf_mimari_semasi.png", dpi=DPI)
    fig.savefig(out_dir / "02_eskf_msckf_mimari_semasi.svg")
    plt.close(fig)


def generate_turkish_standard_plots(df: pd.DataFrame, out_dir: Path) -> None:
    """3–8. Mevcut Grafiklerin Türkçe ve 300 DPI Rapor Formatında Üretimi."""
    t = df["timestamp"].to_numpy(dtype=np.float64)
    t_rel = t - t[0]

    # 3. İvmeölçer Zaman Serisi
    axes_accel = [
        ("ax", "İvmeölçer X Ekseni (ax)", "#1f77b4"),
        ("ay", "İvmeölçer Y Ekseni (ay)", "#ff7f0e"),
        ("az", "İvmeölçer Z Ekseni (az)", "#2ca02c"),
    ]
    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    fig.suptitle("IMU İvmeölçer 3-Eksen Zaman Serisi Ölçümleri (ax, ay, az)", fontsize=13, fontweight="bold")
    for ax_p, (col, label, color) in zip(axs, axes_accel):
        s = df[col].to_numpy(dtype=np.float64)
        m = float(np.mean(s))
        ax_p.plot(t_rel, s, color=color, linewidth=0.9, alpha=0.85, label=f"{label} [m/s²]")
        ax_p.axhline(m, color="#222222", linestyle="--", linewidth=1.1, label=f"Ortalama = {m:.3f} m/s²")
        ax_p.set_ylabel(f"{col} [m/s²]", fontsize=10)
        ax_p.grid(True, linestyle=":", alpha=0.6)
        ax_p.legend(loc="upper right", fontsize=9)
    axs[-1].set_xlabel("Geçen Süre [s]", fontsize=10)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_dir / "03_ivmeolcer_zaman_serisi_tr.png", dpi=DPI)
    plt.close(fig)

    # 4. Jiroskop Zaman Serisi
    axes_gyro = [
        ("gx", "Jiroskop X Ekseni (gx)", "#d62728"),
        ("gy", "Jiroskop Y Ekseni (gy)", "#9467bd"),
        ("gz", "Jiroskop Z Ekseni (gz)", "#8c564b"),
    ]
    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    fig.suptitle("IMU Jiroskop 3-Eksen Açısal Hız Zaman Serisi Ölçümleri (gx, gy, gz)", fontsize=13, fontweight="bold")
    for ax_p, (col, label, color) in zip(axs, axes_gyro):
        s = df[col].to_numpy(dtype=np.float64)
        m = float(np.mean(s))
        ax_p.plot(t_rel, s, color=color, linewidth=0.9, alpha=0.85, label=f"{label} [rad/s]")
        ax_p.axhline(m, color="#222222", linestyle="--", linewidth=1.1, label=f"Ortalama = {m:.4f} rad/s")
        ax_p.set_ylabel(f"{col} [rad/s]", fontsize=10)
        ax_p.grid(True, linestyle=":", alpha=0.6)
        ax_p.legend(loc="upper right", fontsize=9)
    axs[-1].set_xlabel("Geçen Süre [s]", fontsize=10)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_dir / "04_jiroskop_zaman_serisi_tr.png", dpi=DPI)
    plt.close(fig)

    # 5. Örnekleme Aralığı (dt) ve Jitter Analizi
    t_dt = t[1:] - t[0]
    dt_ms = np.diff(t) * 1e3
    med_dt = float(np.median(dt_ms))
    mean_dt = float(np.mean(dt_ms))
    std_us = float(np.std(dt_ms, ddof=1) * 1e3)
    fs_est = 1000.0 / med_dt

    fig, (ax_ts, ax_hist) = plt.subplots(2, 1, figsize=(11, 7.0))
    fig.suptitle("IMU Örnekleme Aralığı (Δt) Kararlılığı ve Saat Titreşimi (Jitter) Analizi", fontsize=13, fontweight="bold")
    ax_ts.plot(t_dt, dt_ms, color="#1f77b4", linewidth=0.8, alpha=0.85, label="Örnekleme Aralığı Δt [ms]")
    ax_ts.axhline(med_dt, color="#2ca02c", linestyle="--", linewidth=1.2, label=f"Medyan Δt = {med_dt:.4f} ms ({fs_est:.2f} Hz)")
    ax_ts.axhline(med_dt * 1.5, color="#d62728", linestyle=":", linewidth=1.2, label=f"Veri Kaybı Eşiği (1.5× Medyan = {med_dt * 1.5:.4f} ms)")
    ax_ts.set_title("Zamana Bağlı Örnekleme Aralığı (Δt) Değişimi", fontsize=11)
    ax_ts.set_xlabel("Geçen Süre [s]", fontsize=10)
    ax_ts.set_ylabel("Örnekleme Aralığı Δt [ms]", fontsize=10)
    ax_ts.grid(True, linestyle=":", alpha=0.6)
    ax_ts.legend(loc="upper right", fontsize=9)

    ax_hist.hist(dt_ms, bins=35, color="#4c72b0", edgecolor="white", alpha=0.85, label=f"Δt Dağılımı (Jitter σ = {std_us:.2f} µs)")
    ax_hist.axvline(mean_dt, color="#ff7f0e", linestyle="--", linewidth=1.3, label=f"Ortalama Δt = {mean_dt:.4f} ms")
    ax_hist.set_title("Örnekleme Aralığı (Δt) Dağılım Histogramı", fontsize=11)
    ax_hist.set_xlabel("Örnekleme Aralığı Δt [ms]", fontsize=10)
    ax_hist.set_ylabel("Örnek Sayısı [adet]", fontsize=10)
    ax_hist.grid(True, linestyle=":", alpha=0.6)
    ax_hist.legend(loc="upper right", fontsize=9)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_dir / "05_ornekleme_araligi_jitter_tr.png", dpi=DPI)
    plt.close(fig)

    # 6. İstatistiksel Dağılım Histogramları
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    fig.suptitle("IMU Sensör Ölçümlerinin İstatistiksel Dağılım Histogramları (İvmeölçer ve Jiroskop)", fontsize=13, fontweight="bold")
    configs = [
        (axs[0, 0], "ax", "m/s²", "#1f77b4"),
        (axs[0, 1], "ay", "m/s²", "#ff7f0e"),
        (axs[0, 2], "az", "m/s²", "#2ca02c"),
        (axs[1, 0], "gx", "rad/s", "#d62728"),
        (axs[1, 1], "gy", "rad/s", "#9467bd"),
        (axs[1, 2], "gz", "rad/s", "#8c564b"),
    ]
    for ax_p, col, unit, color in configs:
        vals = df[col].to_numpy(dtype=np.float64)
        mv = float(np.mean(vals))
        sv = float(np.std(vals, ddof=1))
        ax_p.hist(vals, bins=32, color=color, edgecolor="white", alpha=0.80, label=f"{col} örnekleri")
        ax_p.axvline(mv, color="#111111", linestyle="--", linewidth=1.2, label=f"μ = {mv:.3f} {unit}")
        ax_p.axvline(mv - sv, color="#555555", linestyle=":", linewidth=1.0, label=f"±1σ = {sv:.3f} {unit}")
        ax_p.axvline(mv + sv, color="#555555", linestyle=":", linewidth=1.0)
        ax_p.set_title(f"{col} Dağılımı [{unit}]", fontsize=10.5)
        ax_p.set_xlabel(f"{col} [{unit}]", fontsize=9.5)
        ax_p.set_ylabel("Frekans [adet]", fontsize=9.5)
        ax_p.grid(True, linestyle=":", alpha=0.5)
        ax_p.legend(loc="upper right", fontsize=8)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_dir / "06_istatistiksel_dagilimlar_tr.png", dpi=DPI)
    plt.close(fig)

    # 7 & 8. Ham vs. Filtrelenmiş Karşılaştırma Grafikleri
    ma_df = apply_moving_average_to_imu(df, window_size=11, mode="centered")
    bw_df = apply_butterworth_to_imu(df, cutoff_hz=5.0, sampling_rate_hz=fs_est, order=4, zero_phase=True)

    for group_name, cols, unit, fname, title_str in [
        (
            "accel",
            ("ax", "ay", "az"),
            "m/s²",
            "07_filtre_karsilastirma_ivme_tr.png",
            "Ham ve Filtrelenmiş İvmeölçer Sinyallerinin Karşılaştırması (ax, ay, az)",
        ),
        (
            "gyro",
            ("gx", "gy", "gz"),
            "rad/s",
            "08_filtre_karsilastirma_jiroskop_tr.png",
            "Ham ve Filtrelenmiş Jiroskop Sinyallerinin Karşılaştırması (gx, gy, gz)",
        ),
    ]:
        fig, axs = plt.subplots(3, 1, figsize=(11.5, 8.0), sharex=True)
        fig.suptitle(title_str, fontsize=13, fontweight="bold")
        for ax_p, col in zip(axs, cols):
            ax_p.plot(t_rel, df[col], color="#b0b0b0", linewidth=0.75, alpha=0.75, label=f"Ham Sinyal ({col})")
            ax_p.plot(t_rel, ma_df[col], color="#1f77b4", linestyle="--", linewidth=1.35, label="Hareketli Ortalama (W=11, Merkezli)")
            ax_p.plot(t_rel, bw_df[col], color="#d62728", linestyle="-", linewidth=1.4, label="Butterworth AGF (fc=5 Hz, 4. Derece, Sıfır-Faz)")
            ax_p.set_ylabel(f"{col} [{unit}]", fontsize=10)
            ax_p.grid(True, linestyle=":", alpha=0.6)
            ax_p.legend(loc="upper right", fontsize=9)
        axs[-1].set_xlabel("Geçen Süre [s]", fontsize=10)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
        fig.savefig(out_dir / fname, dpi=DPI)
        plt.close(fig)


def generate_advanced_report_plots(df: pd.DataFrame, out_dir: Path) -> None:
    """9, 10, 11. Ara Rapor İçin Yeni İleri Seviye Mühendislik Grafikleri."""
    t = df["timestamp"].to_numpy(dtype=np.float64)
    t_rel = t - t[0]
    fs = 1.0 / float(np.median(np.diff(t)))

    raw_ax = df["ax"].to_numpy(dtype=np.float64)
    ma_ax = moving_average_filter(raw_ax, window_size=11, mode="centered")
    bw_ax = butterworth_lowpass_filter(raw_ax, cutoff_hz=5.0, sampling_rate_hz=fs, order=4, zero_phase=True)

    # 9. Frekans Spektrumu (Welch PSD) ve Filtre Genlik Tepkisi
    fig, (ax_psd, ax_resp) = plt.subplots(2, 1, figsize=(11.5, 7.8))
    fig.suptitle(
        "Frekans Alanı Analizi: Güç Spektral Yoğunluğu (PSD) ve Dijital Filtre Genlik Tepkisi",
        fontsize=13,
        fontweight="bold",
    )

    f_raw, psd_raw = welch(raw_ax, fs=fs, nperseg=512)
    f_ma, psd_ma = welch(ma_ax, fs=fs, nperseg=512)
    f_bw, psd_bw = welch(bw_ax, fs=fs, nperseg=512)

    ax_psd.semilogy(f_raw, psd_raw, color="#888888", alpha=0.8, linewidth=1.0, label="Ham İvmeölçer Sinyali (ax)")
    ax_psd.semilogy(f_ma, psd_ma, color="#1f77b4", linestyle="--", linewidth=1.4, label="Hareketli Ortalama (W=11) — Yan Lob Sızıntısı Mevcut")
    ax_psd.semilogy(f_bw, psd_bw, color="#d62728", linewidth=1.5, label="Butterworth AGF (fc=5 Hz, 4. Derece) — Maksimum Düz Geçiş Bandı")
    ax_psd.axvline(5.0, color="#2ca02c", linestyle=":", linewidth=1.3, label="Kesim Frekansı (fc = 5.0 Hz)")
    ax_psd.set_xlim(0, fs / 2.0)
    ax_psd.set_ylim(1e-8, 1e1)
    ax_psd.set_title("İvmeölçer X Ekseni (ax) Güç Spektral Yoğunluğu (Welch PSD)", fontsize=11)
    ax_psd.set_xlabel("Frekans [Hz]", fontsize=10)
    ax_psd.set_ylabel("PSD [(m/s²)² / Hz]", fontsize=10)
    ax_psd.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_psd.legend(loc="upper right", fontsize=9)

    # Teorik Filtre Genlik Tepkisi (dB)
    b_ma = np.ones(11) / 11.0
    w_ma, h_ma = freqz(b_ma, worN=2048, fs=fs)
    sos_bw = butter(4, 5.0, btype="lowpass", output="sos", fs=fs)
    w_bw, h_bw = sosfreqz(sos_bw, worN=2048, fs=fs)

    mag_ma_db = 20.0 * np.log10(np.maximum(np.abs(h_ma), 1e-6))
    mag_bw_db = 20.0 * np.log10(np.maximum(np.abs(h_bw), 1e-6))  # Tek yönlü sosfilt
    mag_bw_zp_db = 2.0 * mag_bw_db  # Sıfır-fazlı sosfiltfilt (efektif 8. derece)

    ax_resp.plot(w_ma, mag_ma_db, color="#1f77b4", linestyle="--", linewidth=1.4, label="Hareketli Ortalama (W=11, İlk Yan Lob ≈ -13.3 dB)")
    ax_resp.plot(w_bw, mag_bw_db, color="#ff7f0e", linestyle="-.", linewidth=1.4, label="Nedensel Butterworth (4. Derece sosfilt, -3 dB @ 5 Hz)")
    ax_resp.plot(w_bw, mag_bw_zp_db, color="#d62728", linewidth=1.5, label="Sıfır-Fazlı Butterworth (sosfiltfilt, Efektif 8. Derece, -6 dB @ 5 Hz)")
    ax_resp.axvline(5.0, color="#2ca02c", linestyle=":", linewidth=1.3, label="Kesim Frekansı fc = 5.0 Hz")
    ax_resp.axhline(-3.0, color="#555555", linestyle=":", linewidth=0.9)
    ax_resp.set_xlim(0, 50.0)
    ax_resp.set_ylim(-80, 5)
    ax_resp.set_title("Dijital Filtrelerin Teorik Genlik Tepkisi |H(f)| [dB] (0–50 Hz Yakınlaştırma)", fontsize=11)
    ax_resp.set_xlabel("Frekans [Hz]", fontsize=10)
    ax_resp.set_ylabel("Kazanç [dB]", fontsize=10)
    ax_resp.grid(True, linestyle=":", alpha=0.6)
    ax_resp.legend(loc="lower left", fontsize=8.8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_dir / "09_frekans_spektrumu_psd_tr.png", dpi=DPI)
    plt.close(fig)

    # 10. Nedensel (Causal) vs. Sıfır-Fazlı (Zero-Phase) Faz Gecikmesi Analizi
    ma_causal = moving_average_filter(raw_ax, window_size=21, mode="causal")
    ma_center = moving_average_filter(raw_ax, window_size=21, mode="centered")
    bw_causal = butterworth_lowpass_filter(raw_ax, cutoff_hz=3.5, sampling_rate_hz=fs, order=4, zero_phase=False)
    bw_zerophase = butterworth_lowpass_filter(raw_ax, cutoff_hz=3.5, sampling_rate_hz=fs, order=4, zero_phase=True)

    mask = (t_rel >= 1.5) & (t_rel <= 4.0)
    fig, (ax_p1, ax_p2) = plt.subplots(2, 1, figsize=(11.5, 7.5), sharex=True)
    fig.suptitle(
        "VIO Sistemlerinde Faz Gecikmesi (Group Delay) Problemi: Nedensel vs. Sıfır-Fazlı Filtreleme",
        fontsize=13,
        fontweight="bold",
    )

    ax_p1.plot(t_rel[mask], raw_ax[mask], color="#cccccc", linewidth=0.9, label="Ham İvmeölçer Sinyali (ax)")
    ax_p1.plot(t_rel[mask], ma_center[mask], color="#2ca02c", linewidth=1.6, label="Merkezli Hareketli Ortalama (W=21, Sıfır Faz Kayması — Çevrimdışı)")
    ax_p1.plot(
        t_rel[mask],
        ma_causal[mask],
        color="#1f77b4",
        linestyle="--",
        linewidth=1.6,
        label="Nedensel Hareketli Ortalama (W=21, Δτ = (W-1)/(2·fs) = 50 ms Gecikme)",
    )
    ax_p1.set_title("Hareketli Ortalama Filtresinde Grup Gecikmesi (W = 21 Örnek @ 200 Hz)", fontsize=11)
    ax_p1.set_ylabel("ax [m/s²]", fontsize=10)
    ax_p1.grid(True, linestyle=":", alpha=0.6)
    ax_p1.legend(loc="upper right", fontsize=9)

    ax_p2.plot(t_rel[mask], raw_ax[mask], color="#cccccc", linewidth=0.9, label="Ham İvmeölçer Sinyali (ax)")
    ax_p2.plot(t_rel[mask], bw_zerophase[mask], color="#d62728", linewidth=1.6, label="Sıfır-Fazlı Butterworth (sosfiltfilt, fc=3.5 Hz — 0 rad Faz Hatası)")
    ax_p2.plot(
        t_rel[mask],
        bw_causal[mask],
        color="#9467bd",
        linestyle="-.",
        linewidth=1.6,
        label="Nedensel Butterworth (sosfilt, fc=3.5 Hz — Doğrusal Olmayan Faz Gecikmesi)",
    )
    ax_p2.set_title("Butterworth Alçak Geçiren Filtrede Nedensel Faz Kayması (Kamera-IMU Zaman Senkronizasyonu Etkisi)", fontsize=11)
    ax_p2.set_xlabel("Geçen Süre [s] (1.5 s – 4.0 s Yakınlaştırılmış Pencere)", fontsize=10)
    ax_p2.set_ylabel("ax [m/s²]", fontsize=10)
    ax_p2.grid(True, linestyle=":", alpha=0.6)
    ax_p2.legend(loc="upper right", fontsize=9)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_dir / "10_faz_gecikmesi_analizi_tr.png", dpi=DPI)
    plt.close(fig)

    # 11. Gürültü Azaltma Performansı Karşılaştırma Grafiği
    ma_df = apply_moving_average_to_imu(df, window_size=11, mode="centered")
    bw_df = apply_butterworth_to_imu(df, cutoff_hz=5.0, sampling_rate_hz=fs, order=4, zero_phase=True)
    comp_ma = compare_raw_and_filtered(df, ma_df)
    comp_bw = compare_raw_and_filtered(df, bw_df)

    axes_names = list(comp_ma.index)
    x = np.arange(len(axes_names))
    width = 0.35

    fig, (ax_bar1, ax_bar2) = plt.subplots(1, 2, figsize=(12.5, 5.8))
    fig.suptitle(
        "Dijital Filtrelerin Eksen Bazlı Gürültü Bastırma ve Sinyal Koruma Performansı",
        fontsize=13,
        fontweight="bold",
    )

    rects1 = ax_bar1.bar(x - width / 2, comp_ma["hf_noise_reduction_pct"], width, label="Hareketli Ortalama (W=11)", color="#3498db", edgecolor="white")
    rects2 = ax_bar1.bar(x + width / 2, comp_bw["hf_noise_reduction_pct"], width, label="Butterworth AGF (fc=5 Hz)", color="#e74c3c", edgecolor="white")
    ax_bar1.set_title("Yüksek Frekanslı Gürültü Azaltma Oranı [%]", fontsize=11)
    ax_bar1.set_xticks(x)
    ax_bar1.set_xticklabels(axes_names, fontsize=10, fontweight="bold")
    ax_bar1.set_ylabel("Gürültü Azaltma [%]", fontsize=10)
    ax_bar1.set_ylim(0, 112)
    ax_bar1.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_bar1.legend(loc="lower right", fontsize=9)

    for rect in rects1:
        h = rect.get_height()
        ax_bar1.annotate(f"%{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    for rect in rects2:
        h = rect.get_height()
        ax_bar1.annotate(f"%{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    rects3 = ax_bar2.bar(x - width / 2, comp_ma["residual_rms"], width, label="Hareketli Ortalama (W=11)", color="#5dade2", edgecolor="white")
    rects4 = ax_bar2.bar(x + width / 2, comp_bw["residual_rms"], width, label="Butterworth AGF (fc=5 Hz)", color="#ec7063", edgecolor="white")
    ax_bar2.set_title("Bastırılan Gürültü Kalıntısı (Residual RMS)", fontsize=11)
    ax_bar2.set_xticks(x)
    ax_bar2.set_xticklabels(axes_names, fontsize=10, fontweight="bold")
    ax_bar2.set_ylabel("Kalıntı RMS (ax..az: m/s², gx..gz: rad/s)", fontsize=10)
    ax_bar2.set_ylim(0, max(comp_bw["residual_rms"]) * 1.22)
    ax_bar2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_bar2.legend(loc="upper right", fontsize=9)

    for rect in rects3:
        h = rect.get_height()
        ax_bar2.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    for rect in rects4:
        h = rect.get_height()
        ax_bar2.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "11_gurultu_azaltma_performans_tr.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_csv = Path("data/samples/synthetic_imu.csv")
    if not sample_csv.exists():
        save_synthetic_sample_files(Path("data/samples"))
    bundle = load_imu_csv(sample_csv, dataset_format="auto")
    df = bundle.df

    generate_architecture_diagram(OUTPUT_DIR)
    generate_eskf_msckf_diagram(OUTPUT_DIR)
    generate_turkish_standard_plots(df, OUTPUT_DIR)
    generate_advanced_report_plots(df, OUTPUT_DIR)
    print(f"Başarıyla üretilen görseller '{OUTPUT_DIR.resolve()}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
