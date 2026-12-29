"""Bilingual translations (Persian / English) and Dark/Light theme palettes for project-sound UI."""

from __future__ import annotations

from typing import Literal

Language = Literal["en", "fa"]
ThemeMode = Literal["dark", "light"]

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "Project Sound — 3-D Outdoor Acoustic Simulator",
        "app_title": "Project Sound — Outdoor Acoustic & Shadow Zone Simulator",
        "app_caption": (
            "3-D Pierce-RK4 Ray Tracing · Live 60-FPS 3-D Wavefronts · ISO 9613-1 Air Absorption · "
            "Weyl-Van der Pol Ground Effect · Hofmann (2005) & Gharbi (2026) · LHS Uncertainty"
        ),
        "toggle_lang_btn": "🌐 فارسی",
        "toggle_theme_to_light": "☀️ Light Mode",
        "toggle_theme_to_dark": "🌙 Dark Mode",
        "preset_calm": "Calm (No Wind)",
        "preset_standard": "Standard Wind (6 m/s)",
        "preset_turbine": "Elevated Source (75 m)",
        "preset_hofmann": "Hofmann Benchmark (2 m)",
        "preset_inversion": "Night Inversion (+0.04 K/m)",
        "atm_mode": "Atmosphere Model Mode",
        "harm_wind_class": "Harmonoise Wind Class",
        "harm_stab_class": "Harmonoise Stability Class",
        "wilson_regime": "Wilson (2015) ABL Regime",
        "wind_conv": "Wind Angle Convention",
        "temp_grad": "Temp Gradient dT/dz [K/m]",
        "ground_model": "Ground Impedance Model",
        "download_spec_csv": "Download Spectrum (CSV)",
        "download_lhs_csv": "Download LHS Samples (CSV)",
        "lhs_truncated_warn": (
            "Notice: {dropped} of {requested} extreme LHS realizations exceeded physical acoustic "
            "limits (supersonic wind) and were excluded; statistics reflect {valid} valid samples."
        ),
        "sim_error_prefix": "Simulation input error",
        "sec_source": "1. Sound Source (3-D Position)",
        "sec_wind": "2. Wind & Atmosphere",
        "sec_ground": "3. Ground & Shadow Model",
        "sec_probe": "4. Domain & Receiver Probe",
        "src_x": "Source x_s [m]",
        "src_y": "Source y_s [m]",
        "src_z": "Source Height z_s [m]",
        "src_lw": "Sound Power L_w / Band [dB]",
        "q_dir": "Directivity Factor Q",
        "wind_profile": "Wind Profile",
        "wind_speed": "Wind Speed at 10 m [m/s]",
        "wind_dir": "Wind Direction (blows toward) [deg]",
        "wind_dir_from": "Wind Direction (blows from, meteo) [deg]",
        "roughness": "Aerodynamic Roughness (z0)",
        "temp_profile": "Temperature Profile",
        "ground_temp": "Ground Temperature [°C]",
        "rel_hum": "Relative Humidity [%]",
        "include_ground": "Include Neutral Ground Effect (Weyl-Van der Pol)",
        "ground_preset": "Ground Impedance Preset",
        "shadow_model": "In-Shadow Attenuation Model",
        "max_range": "Max Range [m]",
        "max_height": "Plot Max Height [m]",
        "probe_x": "Probe x [m]",
        "probe_y": "Probe y [m]",
        "probe_z": "Probe Height z_r [m]",
        "kpi_status": "Probe Status",
        "status_shadow": "IN SHADOW",
        "status_lit": "LIT REGION",
        "kpi_range": "Horizontal Range",
        "kpi_boundary": "Shadow Boundary at Probe",
        "kpi_spl": "Overall Estimated SPL",
        "none_val": "None",
        "tab_3d": "3-D Live Wavefront & Shadow",
        "tab_2d": "2-D Vertical Section",
        "tab_top": "360° Top-Down Map",
        "tab_probe": "Probe & Frequency Spectrum",
        "tab_unc": "Sensitivity & Uncertainty (LHS)",
        "view_mode": "Vertical Section Plane",
        "view_wind_axis": "Wind Axis (Upwind vs. Downwind)",
        "view_probe_slice": "Exact Probe Azimuth Slice",
        "off_axis_info": (
            "Probe sits {cross:.1f} m off the wind axis (crosswind). "
            "The marker is projected onto the wind plane; switch to "
            "'Exact Probe Azimuth Slice' to view the true source-to-probe vertical plane."
        ),
        "az_res": "Azimuthal Resolution (slices)",
        "probe_sub": "Point Inspection at ({rx:.1f}, {ry:.1f}, {rz:.1f}) m",
        "col_freq": "Freq [Hz]",
        "col_free": "Free-Field [dB]",
        "col_air": "Air Absorption [dB]",
        "col_ground": "Ground Effect [dB]",
        "col_shadow": "Shadow Excess [dB]",
        "col_est": "Estimated SPL [dB]",
        "limiting_info": (
            "Limiting-ray geometry (Hofmann & Heutschi 2005): "
            "dR = {dr:.2f} m | dX = {dx:.2f} m | lR = {lr:.2f} m"
        ),
        "caustic_info": (
            "Elevated Source Upwind Caustic Check (Gharbi et al. 2026, z_r = 4 m): "
            "Caustic enhancement starts at {start:.0f} m upwind (width {width:.0f} m) "
            "before shadow onset at ~{onset:.0f} m."
        ),
        "unc_sub": "Meteorological Uncertainty & Sensitivity (Latin Hypercube Sampling)",
        "lhs_samples": "LHS Samples",
        "std_v": "Wind Speed σ [m/s]",
        "std_dir": "Wind Dir σ [deg]",
        "std_z0": "Roughness σ [%]",
        "std_t": "Temp σ [°C]",
        "run_lhs": "Run Uncertainty & Sensitivity Analysis",
        "lhs_spinner": "Running {n} LHS atmospheric realizations...",
        "lhs_hint": "Set uncertainty spreads above and click 'Run Uncertainty & Sensitivity Analysis'.",
        "kpi_sh_prob": "Shadow Probability",
        "kpi_spl_mean": "Mean SPL ± σ",
        "kpi_spl_p1090": "SPL P10 – P90 Range",
        "kpi_onset_p1090": "Shadow Onset P10–P90",
        "no_shadow": "No Shadow",
        "scroll_tip": "Tip: Scroll mouse wheel to zoom, drag to pan/orbit on charts, double-click to reset.",
        # Plot strings
        "plot_2d_title": "Upwind vs. Downwind Vertical Section (Wind → {az:.0f}°)",
        "plot_2d_xaxis": "Wind-Axis Distance [m] (− Upwind | + Downwind)",
        "plot_slice_title": "Exact Probe-Azimuth Vertical Slice ({az:.1f}°)",
        "plot_slice_xaxis": "Horizontal Range Along Probe Azimuth [m]",
        "plot_yaxis_height": "Height above ground [m]",
        "plot_rays_up": "Upwind rays",
        "plot_rays_down": "Downwind rays (ducting)",
        "plot_direct_rays": "Direct rays",
        "plot_shadow_zone": "Shadow Zone",
        "plot_shadow_border": "Shadow Onset Border",
        "plot_source": "Source (z={sz:.1f} m)",
        "plot_probe_shadow": "Probe (IN SHADOW)",
        "plot_probe_lit": "Probe (LIT)",
        "plot_downwind_lbl": "Downwind →",
        "plot_upwind_lbl": "← Upwind",
        "plot_prof_title": "Sound Speed c_eff(z)",
        "plot_prof_xaxis": "Speed [m/s]",
        "plot_c_ad": "c(z)",
        "plot_c_down": "Downwind",
        "plot_c_up": "Upwind",
        "plot_td_title": "360° Top-Down Shadow Map (Receiver z = {zr:.1f} m)",
        "plot_td_x": "x [m] (East)",
        "plot_td_y": "y [m] (North)",
        "plot_wind_arrow": "Wind {v10:.1f} m/s → {az:.0f}°",
        "plot_spec_title": "Frequency Spectrum Breakdown at Probe",
        "plot_spec_x": "Frequency [Hz]",
        "plot_spec_y": "Sound Pressure Level [dB]",
        "plot_unc_title": "Shadow Boundary Uncertainty (N={n} LHS, Az {az:.1f}°)",
        "plot_unc_y": "Shadow Boundary Height [m]",
        "plot_p90": "P90 Boundary",
        "plot_p1090": "P10–P90 Band",
        "plot_p50": "Median (P50)",
        "plot_sens_title": "SPL Sensitivity (Spearman Correlation)",
        "plot_sens_x": "Spearman Correlation [−1 to +1]",
        "plot_off_axis_tag": "off-axis {cross:.0f} m",
        "plot_hover_wind_axes": "Along-wind: {along:.1f} m | Crosswind: {cross:+.1f} m",
        "plot_probe_prob": "Probe ({pct:.0f}%)",
        "plot_td_hover": "Azimuth: %{customdata[0]:.1f}°<br>Shadow onset: %{customdata[1]:.1f} m<extra></extra>",
        "plot_wind_arrow_fallback": "Wind → {az:.0f}°",
        "lhs_onset_cond_note": "Note: Shadow onset P10–P90 is conditional on the {k} of {n} realizations that formed a shadow at receiver height.",
    },
    "fa": {
        "page_title": "شبیه‌ساز سه‌بعدی انتشار صوت — Project Sound",
        "app_title": "شبیه‌ساز سه‌بعدی انتشار صوت در فضای باز و ناحیه سایه صوتی",
        "app_caption": (
            "ردیابی پرتوی سه‌بعدی Pierce-RK4 · شبیه‌ساز زنده ۶۰ فریم موج سه‌بعدی · جذب جوی ISO 9613-1 · "
            "اثر زمین Weyl-Van der Pol · مدل‌های Hofmann (2005) و Gharbi (2026) · عدم قطعیت LHS"
        ),
        "toggle_lang_btn": "🌐 English",
        "toggle_theme_to_light": "☀️ حالت روشن",
        "toggle_theme_to_dark": "🌙 حالت تاریک",
        "preset_calm": "آرام (بدون باد)",
        "preset_standard": "باد استاندارد (۶ m/s)",
        "preset_turbine": "منبع مرتفع (۷۵ m)",
        "preset_hofmann": "آزمون هافمن (۲ m)",
        "preset_inversion": "وارونگی شبانه (+0.04 K/m)",
        "atm_mode": "حالت مدل اتمسفر",
        "harm_wind_class": "کلاس باد Harmonoise",
        "harm_stab_class": "کلاس پایداری Harmonoise",
        "wilson_regime": "رژیم لایه مرزی Wilson (2015)",
        "wind_conv": "قرارداد زاویه باد",
        "temp_grad": "گرادیان دما dT/dz [K/m]",
        "ground_model": "مدل امپدانس زمین",
        "download_spec_csv": "دانلود جدول طیف (CSV)",
        "download_lhs_csv": "دانلود نتایج عدم قطعیت (CSV)",
        "lhs_truncated_warn": (
            "توجه: {dropped} نمونه از {requested} نمونهٔ حدی LHS به دلیل عبور از حد فیزیکی "
            "(سرعت باد فراصوت) حذف شدند؛ آمار بر پایهٔ {valid} نمونهٔ معتبر محاسبه شده است."
        ),
        "sim_error_prefix": "خطای ورودی فیزیکی شبیه‌سازی",
        "sec_source": "۱. مشخصات و مکان منبع صوت (۳بعدی)",
        "sec_wind": "۲. باد و لایه‌بندی جو",
        "sec_ground": "۳. اثر زمین و مدل سایه",
        "sec_probe": "۴. دامنه و نقطه گیرنده (Probe)",
        "src_x": "مختصات x منبع [متر]",
        "src_y": "مختصات y منبع [متر]",
        "src_z": "ارتفاع منبع z_s [متر]",
        "src_lw": "تراز توان هر باند L_w [dB]",
        "q_dir": "ضریب جهت‌داری Q",
        "wind_profile": "نوع پروفیل باد",
        "wind_speed": "سرعت باد در ارتفاع ۱۰ متر [m/s]",
        "wind_dir": "جهت وزش باد (به سمت) [درجه]",
        "wind_dir_from": "جهت وزش باد (از سمت / هواشناسی) [درجه]",
        "roughness": "زبری آیرودینامیکی سطح (z0)",
        "temp_profile": "پروفیل دما",
        "ground_temp": "دمای سطح زمین [°C]",
        "rel_hum": "رطوبت نسبی [%]",
        "include_ground": "لحاظ اثر زمین خنثی (Weyl-Van der Pol)",
        "ground_preset": "نوع امپدانس سطح زمین",
        "shadow_model": "مدل افت صدا داخل ناحیه سایه",
        "max_range": "حداکثر برد افقی [متر]",
        "max_height": "حداکثر ارتفاع نمایش [متر]",
        "probe_x": "مختصات x گیرنده [متر]",
        "probe_y": "مختصات y گیرنده [متر]",
        "probe_z": "ارتفاع گیرنده z_r [متر]",
        "kpi_status": "وضعیت گیرنده",
        "status_shadow": "داخل سایه",
        "status_lit": "ناحیه روشن",
        "kpi_range": "فاصله افقی تا منبع",
        "kpi_boundary": "ارتفاع مرز سایه در محل گیرنده",
        "kpi_spl": "تراز کل برآوردی (SPL)",
        "none_val": "ندارد",
        "tab_3d": "نمای زنده سه‌بعدی (موج + باد + سایه)",
        "tab_2d": "مقطع عمودی (2D)",
        "tab_top": "نقشه دید از بالا (۳۶۰ درجه)",
        "tab_probe": "بررسی نقطه‌ای و طیف فرکانسی",
        "tab_unc": "حساسیت و عدم قطعیت (LHS)",
        "view_mode": "صفحه برش عمودی",
        "view_wind_axis": "راستای محور باد (خلاف / موافق باد)",
        "view_probe_slice": "برش دقیق در زاویه خود گیرنده",
        "off_axis_info": (
            "گیرنده به اندازه {cross:.1f} متر خارج از محور باد (باد جانبی) قرار دارد. "
            "نشانگر روی نمودار زیر تصویر آن روی محور باد است؛ برای دیدن برش دقیق منبع تا گیرنده، "
            "گزینه «برش دقیق در زاویه خود گیرنده» را انتخاب کنید."
        ),
        "az_res": "تعداد برش‌های زاویه‌ای (دقت نقشه ۳۶۰ درجه)",
        "probe_sub": "گزارش دقیق گیرنده در مختصات ({rx:.1f}, {ry:.1f}, {rz:.1f}) متر",
        "col_freq": "فرکانس [Hz]",
        "col_free": "میدان آزاد [dB]",
        "col_air": "جذب هوا [dB]",
        "col_ground": "اثر زمین [dB]",
        "col_shadow": "افت سایه [dB]",
        "col_est": "تراز نهایی [dB]",
        "limiting_info": (
            "پارامترهای پرتو حدی (Hofmann & Heutschi 2005): "
            "dR = {dr:.2f} m | dX = {dx:.2f} m | lR = {lr:.2f} m"
        ),
        "caustic_info": (
            "هشدار ناحیه کانونی خلاف باد برای منبع مرتفع (Gharbi 2026، ارتفاع ۴ متر): "
            "افزایش موضعی تراز از فاصله {start:.0f} متری خلاف باد (با پهنای {width:.0f} متر) "
            "پیش از شروع سایه در حدود {onset:.0f} متری رخ می‌دهد."
        ),
        "unc_sub": "تحلیل عدم قطعیت هواشناسی و حساسیت پارامترها (Latin Hypercube Sampling)",
        "lhs_samples": "تعداد نمونه‌های LHS",
        "std_v": "انحراف معیار سرعت باد [m/s]",
        "std_dir": "انحراف معیار جهت باد [درجه]",
        "std_z0": "انحراف معیار زبری [%]",
        "std_t": "انحراف معیار دما [°C]",
        "run_lhs": "اجرای تحلیل حساسیت و عدم قطعیت",
        "lhs_spinner": "در حال اجرای {n} شبیه‌سازی تصادفی LHS...",
        "lhs_hint": "مقادیر عدم قطعیت بالا را تنظیم کرده و دکمه «اجرای تحلیل حساسیت و عدم قطعیت» را بزنید.",
        "kpi_sh_prob": "احتمال قرارگیری در سایه",
        "kpi_spl_mean": "میانگین تراز ± انحراف معیار",
        "kpi_spl_p1090": "بازه اطمینان P10 تا P90 تراز",
        "kpi_onset_p1090": "بازه شروع سایه (P10 تا P90)",
        "no_shadow": "بدون سایه",
        "scroll_tip": "راهنما: با چرخ موس روی نمودارها زوم کنید، با کشیدن بچرخانید/جابه‌جا شوید و با دوبار کلیک نما را ریست کنید.",
        # Plot strings
        "plot_2d_title": "مقطع عمودی خلاف باد و موافق باد (باد → {az:.0f}°)",
        "plot_2d_xaxis": "فاصله در محور باد [m] (− خلاف | + موافق)",
        "plot_slice_title": "برش عمودی دقیق در زاویه گیرنده ({az:.1f}°)",
        "plot_slice_xaxis": "فاصله افقی در راستای گیرنده [متر]",
        "plot_yaxis_height": "ارتفاع از سطح زمین [متر]",
        "plot_rays_up": "پرتوهای خلاف باد",
        "plot_rays_down": "پرتوهای موافق باد (موج‌بر)",
        "plot_direct_rays": "پرتوهای مستقیم",
        "plot_shadow_zone": "ناحیه سایه صوتی",
        "plot_shadow_border": "مرز شروع سایه",
        "plot_source": "منبع (z={sz:.1f} m)",
        "plot_probe_shadow": "گیرنده (داخل سایه)",
        "plot_probe_lit": "گیرنده (ناحیه روشن)",
        "plot_downwind_lbl": "موافق باد →",
        "plot_upwind_lbl": "← خلاف باد",
        "plot_prof_title": "پروفیل c_eff(z)",
        "plot_prof_xaxis": "سرعت [m/s]",
        "plot_c_ad": "c(z)",
        "plot_c_down": "موافق باد",
        "plot_c_up": "خلاف باد",
        "plot_td_title": "نقشه ۳۶۰ درجه ناحیه سایه از بالا (ارتفاع گیرنده z = {zr:.1f} m)",
        "plot_td_x": "x [متر] (شرق)",
        "plot_td_y": "y [متر] (شمال)",
        "plot_wind_arrow": "باد {v10:.1f} m/s → {az:.0f}°",
        "plot_spec_title": "تفکیک طیف فرکانسی در محل گیرنده",
        "plot_spec_x": "فرکانس [Hz]",
        "plot_spec_y": "تراز فشار صوتی [dB]",
        "plot_unc_title": "باند عدم قطعیت مرز سایه (N={n} نمونه، زاویه {az:.1f}°)",
        "plot_unc_y": "ارتفاع مرز سایه [متر]",
        "plot_p90": "مرز P90",
        "plot_p1090": "باند P10–P90",
        "plot_p50": "مرز میانه (P50)",
        "plot_sens_title": "حساسیت تراز صدا (همبستگی اسپیرمن)",
        "plot_sens_x": "همبستگی اسپیرمن [−۱ تا +۱]",
        "plot_off_axis_tag": "خارج محور {cross:.0f} m",
        "plot_hover_wind_axes": "در راستای باد: {along:.1f} m | باد جانبی: {cross:+.1f} m",
        "plot_probe_prob": "گیرنده ({pct:.0f}%)",
        "plot_td_hover": "زاویه سمت: %{customdata[0]:.1f}°<br>شروع سایه: %{customdata[1]:.1f} m<extra></extra>",
        "plot_wind_arrow_fallback": "باد → {az:.0f}°",
        "lhs_onset_cond_note": "توجه: بازهٔ شروع سایه (P10–P90) شرطی بر {k} نمونه از {n} نمونه است که در ارتفاع گیرنده سایه تشکیل داده‌اند.",
    },
}

OPTION_LABELS: dict[str, dict[str, dict[str, str]]] = {
    "atm_mode": {
        "en": {
            "custom": "Custom Wind & Temp Profiles",
            "harmonoise": "Harmonoise Classes (Defrance 2007)",
            "wilson": "Wilson ABL Regimes (2015)",
        },
        "fa": {
            "custom": "پروفیل دستی باد و دما",
            "harmonoise": "کلاس‌های Harmonoise (Defrance 2007)",
            "wilson": "رژیم‌های لایه مرزی Wilson (2015)",
        },
    },
    "wilson_regime": {
        "en": {
            "high_wind_neutral": "High Wind — Neutral",
            "low_wind_clear_day": "Low Wind — Clear Day (Unstable)",
            "low_wind_cloudy": "Low Wind — Cloudy (Neutral)",
            "low_wind_clear_night": "Low Wind — Clear Night (Inversion)",
        },
        "fa": {
            "high_wind_neutral": "باد شدید — خنثی",
            "low_wind_clear_day": "باد کم — روز آفتابی (ناپایدار)",
            "low_wind_cloudy": "باد کم — ابری (خنثی)",
            "low_wind_clear_night": "باد کم — شب صاف (وارونگی دما)",
        },
    },
    "wind_conv": {
        "en": {
            "to": "Blows Toward (Math: 0°→+X)",
            "from_meteo": "Blows From (Meteo: 270°→+X)",
        },
        "fa": {
            "to": "جهت وزش به سمت (ریاضی: 0°=+X)",
            "from_meteo": "جهت وزش از سمت (هواشناسی: 270°=غرب→+X)",
        },
    },
    "ground_model": {
        "en": {
            "miki": "Miki (1990) — Passive Outdoor Soil",
            "delany_bazley": "Delany & Bazley (1970)",
        },
        "fa": {
            "miki": "مدل Miki (1990) — خاک فضای باز",
            "delany_bazley": "مدل Delany & Bazley (1970)",
        },
    },
    "wind_profile": {
        "en": {
            "log_continuous": "Logarithmic Continuous (Realistic)",
            "linear": "Linear Wind Shear",
            "log_clamped": "Logarithmic Clamped (ART)",
            "constant": "Constant with Height",
            "zero": "Calm (Zero Wind)",
        },
        "fa": {
            "log_continuous": "لگاریتمی پیوسته (طبیعی)",
            "linear": "شیب خطی (آزمایشگاهی)",
            "log_clamped": "لگاریتمی قفل‌شده (ART)",
            "constant": "باد ثابت با ارتفاع",
            "zero": "آرام (بدون باد)",
        },
    },
    "roughness": {
        "en": {
            "still_water": "Still Water (0.0002 m)",
            "airfield_asphalt": "Airfield / Asphalt (0.01 m)",
            "short_grass": "Short Grass (0.02 m)",
            "grassland": "Grassland (0.10 m)",
            "crops_farmland": "Crops / Farmland (0.20 m)",
            "suburban_village": "Suburban / Village (0.50 m)",
            "urban_city": "Urban / City (1.20 m)",
        },
        "fa": {
            "still_water": "آب آرام (0.0002 m)",
            "airfield_asphalt": "آسفالت و باند (0.01 m)",
            "short_grass": "چمن کوتاه (0.02 m)",
            "grassland": "دشت و چمنزار (0.10 m)",
            "crops_farmland": "کشتزار و مزرعه (0.20 m)",
            "suburban_village": "حومه و روستا (0.50 m)",
            "urban_city": "شهری و ساختمان‌ها (1.20 m)",
        },
    },
    "temp_profile": {
        "en": {
            "constant": "Isothermal (Constant)",
            "linear": "Linear Temperature Gradient",
            "isa": "Standard Atmosphere (ISA)",
        },
        "fa": {
            "constant": "هم‌دما (ثابت)",
            "linear": "گرادیان خطی دما",
            "isa": "اتمسفر استاندارد (ISA)",
        },
    },
    "ground_preset": {
        "en": {
            "fresh_snow": "Fresh Snow (10 kPa·s/m²)",
            "forest_floor": "Forest Floor (50 kPa·s/m²)",
            "grassland": "Grassland (200 kPa·s/m²)",
            "soft_field_hofmann": "Soft Field — Hofmann Ref (300 kPa·s/m²)",
            "compacted_soil": "Compacted Soil (1500 kPa·s/m²)",
            "asphalt_concrete": "Asphalt / Concrete (20000 kPa·s/m²)",
        },
        "fa": {
            "fresh_snow": "برف تازه (10 kPa·s/m²)",
            "forest_floor": "کف جنگل (50 kPa·s/m²)",
            "grassland": "چمنزار (200 kPa·s/m²)",
            "soft_field_hofmann": "زمین نرم مرجع هافمن (300 kPa·s/m²)",
            "compacted_soil": "خاک کوبیده (1500 kPa·s/m²)",
            "asphalt_concrete": "آسفالت و بتن سخت (20000 kPa·s/m²)",
        },
    },
    "shadow_model": {
        "en": {
            "hofmann_2005": "Hofmann & Heutschi (2005) Spectral",
            "harmonoise_cap": "Harmonoise Turbulence Cap (15 dB)",
            "geometric": "Geometric Only (0 dB Excess)",
        },
        "fa": {
            "hofmann_2005": "مدل طیفی Hofmann & Heutschi (2005)",
            "harmonoise_cap": "سقف تلاطم Harmonoise (15 dB)",
            "geometric": "فقط هندسی (بدون افت تلاطمی)",
        },
    },
}

SENSITIVITY_KEY_FA: dict[str, str] = {
    "Wind Speed": "سرعت باد",
    "Wind Direction": "جهت باد",
    "Surface Roughness (z0)": "زبری سطح (z0)",
    "Ground Temperature": "دمای زمین",
}


def tr(lang: Language, key: str, **kwargs: object) -> str:
    """Translate a UI key into the requested language and format placeholders."""
    table = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    text = table.get(key, TRANSLATIONS["en"].get(key, key))
    return text.format(**kwargs) if kwargs else text


def tr_option(lang: Language, group: str, code: str) -> str:
    """Translate a selectbox internal key into a localized display label."""
    return OPTION_LABELS.get(group, {}).get(lang, {}).get(code, code)


def localize_warning(msg: str, lang: Language) -> str:
    """Translate known backend PhysicsValidityWarning messages for Persian UI."""
    if lang != "fa":
        return msg
    if "Hofmann & Heutschi (2005) D_met,f was calibrated over neutral soft field ground" in msg:
        return (
            "هشدار اعتبار هافمن (2005): ضرایب D_met,f روی زمین نرم مرجع (300 kPa·s/m²) کالیبره شده‌اند؛ "
            "تغییر نوع زمین یا خاموش‌کردن اثر زمین می‌تواند دقت افت سایه را تغییر دهد."
        )
    if "Hofmann & Heutschi (2005) validity notice:" in msg:
        parts: list[str] = []
        if "200 m FDTD fit range" in msg:
            parts.append("فاصلهٔ افقی dX از محدودهٔ ۲۰۰ متری برازش FDTD هافمن فراتر رفته است")
        if "calibrated envelope" in msg:
            parts.append("نسبت dR/lR از بازهٔ کالیبره‌شده (~0.08) بیشتر است")
        if "Table I range [50, 2000] Hz" in msg:
            parts.append("فرکانس‌های خارج از بازهٔ [50, 2000] Hz جدول I روی کران‌ها محدود شده‌اند")
        return "هشدار اعتبار هافمن (2005): " + ("؛ ".join(parts) if parts else msg)
    if "zero-wind clamped layer" in msg:
        return (
            "هشدار فیزیکی: ارتفاع منبع کمتر یا مساوی طول زبری z0 در پروفیل log_clamped است "
            "(لایهٔ مصنوعی بدون باد). برای دقت نزدیک زمین از پروفیل «لگاریتمی پیوسته» استفاده کنید."
        )
    if "Harmonoise daytime loglin linearization valid" in msg:
        return "هشدار اعتبار MOST: ارتفاع ارزیابی از سقف خطی‌سازی روزانه Harmonoise (0.5|L|) فراتر رفته و ترم خطی مهار شده است."
    if "MOST similarity theory loses validity under strong nocturnal inversions" in msg:
        return "تذکر فیزیکی: در وارونگی شدید شبانه نظریهٔ تشابه MOST تقریب لایهٔ سطحی معتدل است (Wilson et al. 2015)."
    if "ISO 9613-1 Clause 7.1" in msg:
        return "هشدار استاندارد ISO 9613-1: شرایط دما/رطوبت/فرکانس خارج از بازهٔ دقت ±10% استاندارد است."
    if "Eq. (13) regression yielded non-negative" in msg:
        return (
            "هشدار اعتبار Gharbi (2026): در این ترکیب حدی (باد شدید/زبری بالا/منبع نسبتاً پایین)، "
            "رگرسیون معادلهٔ ۱۳ از محدودهٔ برازش خلاف باد خارج شده و برآورد کانونی معتبر نیست."
        )
    if "outside validity range" in msg or "carries elevated uncertainty in Eq." in msg:
        g_parts: list[str] = []
        if "v10=" in msg and "outside validity range" in msg:
            g_parts.append("سرعت باد در ارتفاع ۱۰ متر خارج از بازهٔ معتبر [1, 20] m/s است")
        if "z0=" in msg and "outside validity range" in msg:
            g_parts.append("طول زبری سطح z0 خارج از بازهٔ معتبر [0.01, 1.2] m است")
        if "z_src=" in msg and "outside validity range" in msg:
            g_parts.append("ارتفاع منبع خارج از بازهٔ معتبر [25, 700] m است")
        if "z_src < 100 m carries elevated uncertainty" in msg:
            g_parts.append("برای ارتفاع منبع کمتر از ۱۰۰ متر عدم قطعیت معادلهٔ ۱۳ بیشتر است")
        if "v10 > 14 m/s with z0 > 0.8 m" in msg:
            g_parts.append("در ترکیب باد بالای 14 m/s و زبری بالای 0.8 m عدم قطعیت معادلهٔ ۱۴ بیشتر است")
        return "هشدار اعتبار Gharbi (2026): " + (
            "؛ ".join(g_parts) if g_parts else "پارامترهای ورودی در حاشیه یا خارج از دامنهٔ اعتبار رگرسیون هستند."
        )
    return msg


def get_theme_palette(theme: ThemeMode) -> dict[str, str]:
    """Return consistent Plotly + CSS color tokens for Dark or Light mode."""
    if theme == "dark":
        return {
            "plotly_template": "plotly_dark",
            "paper_bg": "#0b1120",
            "plot_bg": "#0f172a",
            "card_bg": "#152036",
            "sidebar_bg": "#0a101d",
            "border": "#243452",
            "text": "#f1f5f9",
            "muted": "#94a3b8",
            "grid": "rgba(148, 163, 184, 0.16)",
            "zero_line": "rgba(226, 232, 240, 0.35)",
            "ray_up": "rgba(251, 146, 60, 0.62)",
            "ray_down": "rgba(56, 189, 248, 0.60)",
            "shadow_line": "#f87171",
            "shadow_fill": "rgba(248, 113, 113, 0.24)",
            "source_color": "#fbbf24",
            "lit_color": "#34d399",
            "accent_blue": "#38bdf8",
            "annot_bg": "rgba(15, 23, 42, 0.90)",
            "off_axis_bg": "rgba(120, 53, 15, 0.88)",
            "off_axis_text": "#fde68a",
            "ground_line": "#64748b",
        }
    return {
        "plotly_template": "plotly_white",
        "paper_bg": "#f8fafc",
        "plot_bg": "#ffffff",
        "card_bg": "#ffffff",
        "sidebar_bg": "#f1f5f9",
        "border": "#cbd5e1",
        "text": "#0f172a",
        "muted": "#475569",
        "grid": "rgba(15, 23, 42, 0.09)",
        "zero_line": "rgba(15, 23, 42, 0.30)",
        "ray_up": "rgba(234, 88, 12, 0.52)",
        "ray_down": "rgba(2, 132, 199, 0.55)",
        "shadow_line": "#dc2626",
        "shadow_fill": "rgba(220, 38, 38, 0.18)",
        "source_color": "#f59e0b",
        "lit_color": "#16a34a",
        "accent_blue": "#0284c7",
        "annot_bg": "rgba(255, 255, 255, 0.92)",
        "off_axis_bg": "rgba(255, 251, 235, 0.95)",
        "off_axis_text": "#b45309",
        "ground_line": "#475569",
    }