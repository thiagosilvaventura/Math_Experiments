# -*- coding: utf-8 -*-
"""
===============================================================================
 LABORATÓRIO DE QUEDA EM BURACOS NEGROS  ·  Dark Neon Edition
===============================================================================
 Streamlit + Plotly.   Execute com:   streamlit run queda_kerr_lab.py

 O que o app simula
 ------------------
 * Buraco negro de Kerr (rotação a* = J/M²): horizonte externo r+, horizonte
   interno r-, ergosfera e singularidade em ANEL (raio a·r_g).
 * N corpos (até 16) com massa, temperatura e entropia próprias, editáveis
   numa tabela. Cada corpo cai numa geodésica equatorial de Kerr (L = 0).
 * Duas perspectivas:
     - Observador externo  -> tempo coordenado t (corpos congelam e avermelham)
     - Corpo em queda      -> tempo próprio τ  (cruza o horizonte, atinge o anel)
 * Termodinâmica: entropia de Bekenstein-Hawking, temperatura de Hawking,
   1ª lei, 2ª lei generalizada (GSL) e checagem do limite de entropia.
 * Interface em Português, English e Español.

 Unidades
 --------
 Comprimentos em r_g = GM/c²  (do buraco negro inicial), tempos em t_g = GM/c³.
 O buraco negro é definido por massa, temperatura de Hawking OU entropia
 (para um dado spin as três grandezas se determinam mutuamente).

 Organização do arquivo
 ----------------------
  0. Configuração e constantes        5. Presets de corpos
  1. Tradução (pt / en / es)          6. Construção da cena (amostragem)
  2. Estilo CSS                       7. Figuras (animação + análise)
  3. Utilidades                       8. Interface (sidebar, abas)
  4. Física: BH, geodésicas, entropia
===============================================================================
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 0. CONFIGURAÇÃO DA PÁGINA E CONSTANTES FÍSICAS (SI)
# ==============================================================================
st.set_page_config(
    page_title="Kerr Fall · Dark Neon Lab",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

G = 6.67430e-11            # constante gravitacional [m³ kg⁻¹ s⁻²]
C = 299_792_458.0          # velocidade da luz [m/s]
HBAR = 1.054571817e-34     # constante de Planck reduzida [J s]
KB = 1.380649e-23          # constante de Boltzmann [J/K]
MSUN = 1.98847e30          # massa solar [kg]
LP2 = HBAR * G / C**3      # comprimento de Planck ao quadrado [m²]
YEAR = 3.15576e7           # ano em segundos
G_EARTH = 9.80665          # aceleração da gravidade na Terra [m/s²]

MAX_BODIES = 16
LANGS = {"🇧🇷 Português": 0, "🇺🇸 English": 1, "🇪🇸 Español": 2}

# Paleta neon (um tom por corpo) e escala de cores da temperatura
PALETTE = [
    "#00f3ff", "#ff007f", "#7a00ff", "#00ff9d", "#ffea00", "#ff7a00",
    "#4d9bff", "#ff4df0", "#b6ff00", "#ff5555", "#00c8ff", "#c77dff",
    "#39ff14", "#ff9ecd", "#ffd166", "#06d6a0",
]
NEON_SCALE = [
    [0.00, "#1a0033"], [0.18, "#5a00c8"], [0.36, "#ff007f"],
    [0.55, "#ff8a00"], [0.75, "#ffe600"], [1.00, "#00f3ff"],
]

# ==============================================================================
# 1. TRADUÇÕES  (índice 0 = pt, 1 = en, 2 = es)
# ==============================================================================
T = {
    # ---- cabeçalho -----------------------------------------------------------
    "title": ("Laboratório de Queda em Buracos Negros", "Black-Hole Infall Lab", "Laboratorio de Caída en Agujeros Negros"),
    "subtitle": (
        "Geodésicas de Kerr, redshift, entropia de Bekenstein–Hawking e N corpos",
        "Kerr geodesics, redshift, Bekenstein–Hawking entropy and N bodies",
        "Geodésicas de Kerr, corrimiento al rojo, entropía de Bekenstein–Hawking y N cuerpos",
    ),
    # ---- barra lateral: buraco negro ----------------------------------------
    "sb_bh": ("🕳️ Buraco negro", "🕳️ Black hole", "🕳️ Agujero negro"),
    "define_by": ("Definir o buraco negro por", "Define the black hole by", "Definir el agujero negro por"),
    "mode_mass": ("Massa", "Mass", "Masa"),
    "mode_temp": ("Temperatura de Hawking", "Hawking temperature", "Temperatura de Hawking"),
    "mode_entropy": ("Entropia", "Entropy", "Entropía"),
    "val_mass": ("Massa M (M☉)", "Mass M (M☉)", "Masa M (M☉)"),
    "val_temp": ("Temperatura T_H (K)", "Temperature T_H (K)", "Temperatura T_H (K)"),
    "val_entropy": ("Entropia S_BH (em k_B)", "Entropy S_BH (in k_B)", "Entropía S_BH (en k_B)"),
    "val_help": (
        "Digite o valor; notação científica é aceita (ex.: 1e-7).",
        "Type the value; scientific notation is accepted (e.g. 1e-7).",
        "Escriba el valor; se acepta notación científica (p. ej. 1e-7).",
    ),
    "bad_number": (
        "Número inválido. Usando o valor padrão.",
        "Invalid number. Using the default value.",
        "Número inválido. Se usa el valor por defecto.",
    ),
    "spin": ("Spin a* = J/M²", "Spin a* = J/M²", "Spin a* = J/M²"),
    "spin_help": (
        "0 = Schwarzschild. Perto de 1 = Kerr extremo. A singularidade vira um anel de raio a·r_g.",
        "0 = Schwarzschild. Near 1 = extremal Kerr. The singularity becomes a ring of radius a·r_g.",
        "0 = Schwarzschild. Cerca de 1 = Kerr extremo. La singularidad se vuelve un anillo de radio a·r_g.",
    ),
    # ---- barra lateral: simulação --------------------------------------------
    "sb_sim": ("⏱️ Tempo e animação", "⏱️ Time and animation", "⏱️ Tiempo y animación"),
    "dur_auto": ("Duração automática", "Automatic duration", "Duración automática"),
    "dur_unit": ("Unidade de tempo", "Time unit", "Unidad de tiempo"),
    "dur_value": ("Duração da simulação", "Simulation duration", "Duración de la simulación"),
    "unit_tg": ("t_g = GM/c³", "t_g = GM/c³", "t_g = GM/c³"),
    "unit_ms": ("milissegundos", "milliseconds", "milisegundos"),
    "unit_s": ("segundos", "seconds", "segundos"),
    "frames": ("Quadros da animação", "Animation frames", "Cuadros de la animación"),
    "speed": ("Duração de cada quadro (ms)", "Frame duration (ms)", "Duración de cada cuadro (ms)"),
    "trail": ("Comprimento do rastro (quadros)", "Trail length (frames)", "Longitud de la estela (cuadros)"),
    "sb_visual": ("🎨 Visual", "🎨 Visuals", "🎨 Visual"),
    "backreact": ("Reação do buraco negro (acreção)", "Black-hole backreaction (accretion)", "Reacción del agujero negro (acreción)"),
    "backreact_help": (
        "Ao cruzar o horizonte, cada corpo soma m·E à massa e o spin cai (J se conserva). Só vale na visão do corpo em queda: o observador externo nunca vê o cruzamento.",
        "When crossing the horizon each body adds m·E to the mass and the spin drops (J is conserved). Only applies to the infalling view: the distant observer never sees the crossing.",
        "Al cruzar el horizonte cada cuerpo suma m·E a la masa y el spin baja (J se conserva). Solo vale en la vista del cuerpo en caída: el observador lejano nunca ve el cruce.",
    ),
    "show_ergo": ("Mostrar ergosfera e horizonte interno", "Show ergosphere and inner horizon", "Mostrar ergosfera y horizonte interno"),
    "show_stars": ("Campo de estrelas", "Star field", "Campo de estrellas"),
    "show_labels": ("Nomes dos corpos", "Body names", "Nombres de los cuerpos"),
    "show_glow": ("Halo proporcional à entropia", "Entropy-sized halo", "Halo proporcional a la entropía"),
    # ---- visão / status ------------------------------------------------------
    "view": ("Perspectiva", "Perspective", "Perspectiva"),
    "view_ext": ("Observador externo (t)", "Distant observer (t)", "Observador lejano (t)"),
    "view_fall": ("Corpo em queda (τ)", "Infalling body (τ)", "Cuerpo en caída (τ)"),
    "status_ext": (
        "**Observador externo (tempo coordenado $t$).** Os corpos desaceleram, sofrem *redshift* e congelam perto do horizonte ($r \\to r_+$). Em Kerr eles também são arrastados e passam a girar com a velocidade angular do horizonte $\\Omega_H$.",
        "**Distant observer (coordinate time $t$).** Bodies slow down, redshift and freeze near the horizon ($r \\to r_+$). In Kerr they are also dragged along and end up co-rotating at the horizon angular velocity $\\Omega_H$.",
        "**Observador lejano (tiempo coordenado $t$).** Los cuerpos se frenan, se enrojecen y se congelan cerca del horizonte ($r \\to r_+$). En Kerr además son arrastrados y terminan girando con la velocidad angular del horizonte $\\Omega_H$.",
    ),
    "status_fall": (
        "**Corpo em queda livre (tempo próprio $\\tau$).** Nada de especial acontece ao cruzar o horizonte. Em Kerr a queda termina no anel de singularidade, em tempo próprio finito.",
        "**Free-falling body (proper time $\\tau$).** Nothing special happens at the horizon crossing. In Kerr the fall ends at the ring singularity, in finite proper time.",
        "**Cuerpo en caída libre (tiempo propio $\\tau$).** No pasa nada especial al cruzar el horizonte. En Kerr la caída termina en el anillo de singularidad, en tiempo propio finito.",
    ),
    # ---- métricas ------------------------------------------------------------
    "m_mass": ("Massa", "Mass", "Masa"),
    "m_rplus": ("Horizonte r₊", "Horizon r₊", "Horizonte r₊"),
    "m_ergo": ("Ergosfera (equador)", "Ergosphere (equator)", "Ergosfera (ecuador)"),
    "m_spin": ("Spin a*", "Spin a*", "Spin a*"),
    "m_T": ("Temperatura de Hawking", "Hawking temperature", "Temperatura de Hawking"),
    "m_S": ("Entropia S_BH", "Entropy S_BH", "Entropía S_BH"),
    "m_omega": ("Ω do horizonte", "Horizon Ω", "Ω del horizonte"),
    "m_tidal": ("Maré em r₊ (g por metro)", "Tide at r₊ (g per metre)", "Marea en r₊ (g por metro)"),
    "help_rg": ("r_g = GM/c² = {rg} km. t_g = GM/c³ = {tg}.", "r_g = GM/c² = {rg} km. t_g = GM/c³ = {tg}.", "r_g = GM/c² = {rg} km. t_g = GM/c³ = {tg}."),
    # ---- abas ----------------------------------------------------------------
    "tab_sim": ("🎞️ Simulação", "🎞️ Simulation", "🎞️ Simulación"),
    "tab_an": ("📊 Análise", "📊 Analysis", "📊 Análisis"),
    "tab_phys": ("🧮 Física", "🧮 Physics", "🧮 Física"),
    # ---- corpos / presets ----------------------------------------------------
    "bodies": ("🧪 Corpos em queda", "🧪 Infalling bodies", "🧪 Cuerpos en caída"),
    "preset": ("Cenário pronto", "Scenario preset", "Escenario predefinido"),
    "p_mixed": ("Mistura (estrela, gás, buraco negro…)", "Mixed (star, gas, black hole…)", "Mezcla (estrella, gas, agujero negro…)"),
    "p_cone": ("Cone (versão original)", "Cone (original version)", "Cono (versión original)"),
    "p_ring": ("Anel de corpos iguais", "Ring of equal bodies", "Anillo de cuerpos iguales"),
    "p_spiral": ("Espiral", "Spiral", "Espiral"),
    "p_heavy": ("Um corpo pesado + leves", "One heavy body + light ones", "Un cuerpo pesado + ligeros"),
    "p_random": ("Aleatório", "Random", "Aleatorio"),
    "n_bodies": ("Nº de corpos", "No. of bodies", "N.º de cuerpos"),
    "spread": ("Abertura do cone (°)", "Cone opening (°)", "Apertura del cono (°)"),
    "seed": ("Semente", "Seed", "Semilla"),
    "apply": ("✨ Gerar cenário", "✨ Generate scenario", "✨ Generar escenario"),
    "edit_table": (
        "Editar a tabela de corpos (clique nas células; use + para adicionar linhas)",
        "Edit the bodies table (click cells; use + to add rows)",
        "Editar la tabla de cuerpos (clic en las celdas; use + para añadir filas)",
    ),
    "table_hint": (
        "Massa em M☉ · r₀ em r_g (raio de Boyer–Lindquist) · T e S em escala log₁₀. Exemplos: Sol ≈ log T 3,76 e log S 58; buraco negro de 1 M☉ ≈ log S 77.",
        "Mass in M☉ · r₀ in r_g (Boyer–Lindquist radius) · T and S on a log₁₀ scale. Examples: Sun ≈ log T 3.76 and log S 58; a 1 M☉ black hole ≈ log S 77.",
        "Masa en M☉ · r₀ en r_g (radio de Boyer–Lindquist) · T y S en escala log₁₀. Ejemplos: Sol ≈ log T 3,76 y log S 58; un agujero negro de 1 M☉ ≈ log S 77.",
    ),
    "col_name": ("Nome", "Name", "Nombre"),
    "col_r0": ("r₀ (r_g)", "r₀ (r_g)", "r₀ (r_g)"),
    "col_phi": ("Ângulo (°)", "Angle (°)", "Ángulo (°)"),
    "col_mass": ("Massa (M☉)", "Mass (M☉)", "Masa (M☉)"),
    "col_logT": ("log₁₀ T (K)", "log₁₀ T (K)", "log₁₀ T (K)"),
    "col_logS": ("log₁₀ S (k_B)", "log₁₀ S (k_B)", "log₁₀ S (k_B)"),
    "warn_max": ("Mostrando só os primeiros {n} corpos.", "Showing only the first {n} bodies.", "Mostrando solo los primeros {n} cuerpos."),
    "warn_clip": (
        "Alguns corpos começavam dentro do horizonte. Eles foram movidos para r₀ = {r:.2f} r_g.",
        "Some bodies started inside the horizon. They were moved to r₀ = {r:.2f} r_g.",
        "Algunos cuerpos empezaban dentro del horizonte. Se movieron a r₀ = {r:.2f} r_g.",
    ),
    "warn_empty": ("Adicione pelo menos um corpo à tabela.", "Add at least one body to the table.", "Añada al menos un cuerpo a la tabla."),
    # ---- figura --------------------------------------------------------------
    "lg_ergo": ("Ergosfera", "Ergosphere", "Ergosfera"),
    "lg_horizon": ("Horizonte de eventos r₊", "Event horizon r₊", "Horizonte de sucesos r₊"),
    "lg_inner": ("Horizonte interno r₋", "Inner horizon r₋", "Horizonte interno r₋"),
    "lg_ring": ("Singularidade em anel", "Ring singularity", "Singularidad en anillo"),
    "lg_sing": ("Singularidade (ponto)", "Singularity (point)", "Singularidad (punto)"),
    "lg_bodies": ("Corpos", "Bodies", "Cuerpos"),
    "cbar_ext": ("log₁₀ T observada (K)", "log₁₀ observed T (K)", "log₁₀ T observada (K)"),
    "cbar_fall": ("log₁₀ T do corpo (K)", "log₁₀ body T (K)", "log₁₀ T del cuerpo (K)"),
    "play": ("▶ Iniciar", "▶ Play", "▶ Iniciar"),
    "pause": ("⏸ Pausar", "⏸ Pause", "⏸ Pausar"),
    "reset": ("⏮ Início", "⏮ Start", "⏮ Inicio"),
    "hud_absorbed": ("absorvidos", "absorbed", "absorbidos"),
    "hud_frozen": ("congelados (g<5%)", "frozen (g<5%)", "congelados (g<5%)"),
    "hover_T": ("T", "T", "T"),
    "marker_help": (
        "Cor = temperatura. Tamanho = massa. Halo = entropia. Rastro = trajetória. ◆ dentro do horizonte, ✕ na singularidade.",
        "Colour = temperature. Size = mass. Halo = entropy. Trail = trajectory. ◆ inside the horizon, ✕ at the singularity.",
        "Color = temperatura. Tamaño = masa. Halo = entropía. Estela = trayectoria. ◆ dentro del horizonte, ✕ en la singularidad.",
    ),
    "eq_expander": ("📐 Equações desta perspectiva", "📐 Equations for this perspective", "📐 Ecuaciones de esta perspectiva"),
    # ---- análise -------------------------------------------------------------
    "ch_radial": ("Raio de Boyer–Lindquist de cada corpo", "Boyer–Lindquist radius of each body", "Radio de Boyer–Lindquist de cada cuerpo"),
    "ch_tobs": ("Temperatura observada T·g", "Observed temperature T·g", "Temperatura observada T·g"),
    "ch_tidal": ("Maré (aceleração diferencial por metro)", "Tidal stretching (differential acceleration per metre)", "Marea (aceleración diferencial por metro)"),
    "ch_swarm": ("Tamanho do enxame", "Swarm size", "Tamaño del enjambre"),
    "ch_entropy": ("Contabilidade de entropia (2ª lei generalizada)", "Entropy ledger (generalised second law)", "Contabilidad de entropía (segunda ley generalizada)"),
    "ax_r": ("r (r_g)", "r (r_g)", "r (r_g)"),
    "ax_T": ("T observada (K)", "Observed T (K)", "T observada (K)"),
    "ax_tidal": ("g por metro", "g per metre", "g por metro"),
    "ax_sep": ("distância (r_g)", "distance (r_g)", "distancia (r_g)"),
    "ax_dS": ("ΔS (k_B)", "ΔS (k_B)", "ΔS (k_B)"),
    "ax_tau": ("τ (t_g)", "τ (t_g)", "τ (t_g)"),
    "sep_mean": ("Distância média entre pares", "Mean pairwise distance", "Distancia media entre pares"),
    "rho_mean": ("Raio médio ρ", "Mean radius ρ", "Radio medio ρ"),
    "dS_bh": ("ΔS do buraco negro", "ΔS of the black hole", "ΔS del agujero negro"),
    "dS_out": ("Entropia que sai do exterior", "Entropy leaving the exterior", "Entropía que sale del exterior"),
    "dS_tot": ("ΔS total (deve ser ≥ 0)", "Total ΔS (must be ≥ 0)", "ΔS total (debe ser ≥ 0)"),
    "res_title": ("Resultados por corpo", "Per-body results", "Resultados por cuerpo"),
    "tb_name": ("Corpo", "Body", "Cuerpo"),
    "tb_E": ("E (energia/massa)", "E (energy/mass)", "E (energía/masa)"),
    "tb_tauh": ("τ até r₊ (t_g)", "τ to r₊ (t_g)", "τ hasta r₊ (t_g)"),
    "tb_taus": ("τ até o anel (t_g)", "τ to the ring (t_g)", "τ hasta el anillo (t_g)"),
    "tb_tfroz": ("t visto congelado (t_g)", "t seen frozen (t_g)", "t visto congelado (t_g)"),
    "tb_dM": ("ΔM = m·E (M☉)", "ΔM = m·E (M☉)", "ΔM = m·E (M☉)"),
    "tb_Sb": ("S do corpo (k_B)", "Body S (k_B)", "S del cuerpo (k_B)"),
    "tb_dSbh": ("ΔS_BH (k_B)", "ΔS_BH (k_B)", "ΔS_BH (k_B)"),
    "tb_gsl": ("2ª lei generalizada", "Generalised 2nd law", "2.ª ley generalizada"),
    "tb_bound": ("Limite de entropia", "Entropy bound", "Límite de entropía"),
    "ok": ("✅ ok", "✅ ok", "✅ ok"),
    "viol": ("❌ violada", "❌ violated", "❌ violada"),
    "bound_ok": ("✅ ok", "✅ ok", "✅ ok"),
    "bound_bad": ("⚠️ S > S de um BN de mesma massa", "⚠️ S > S of a same-mass BH", "⚠️ S > S de un AN de igual masa"),
    "final_state": ("Estado final do buraco negro (após absorver tudo)", "Final black-hole state (after absorbing everything)", "Estado final del agujero negro (tras absorberlo todo)"),
    "fs_mass": ("Massa final", "Final mass", "Masa final"),
    "fs_spin": ("Spin final a*", "Final spin a*", "Spin final a*"),
    "fs_T": ("T_H final", "Final T_H", "T_H final"),
    "fs_S": ("S_BH final", "Final S_BH", "S_BH final"),
    # ---- física --------------------------------------------------------------
    "ph_kerr": ("Geometria de Kerr", "Kerr geometry", "Geometría de Kerr"),
    "ph_kerr_txt": (
        "Em coordenadas de Boyer–Lindquist (G = c = 1, M = 1) o horizonte externo, o interno e a ergosfera equatorial ficam em $r_\\pm$ e $r=2M$. No plano equatorial desenhamos $\\rho=\\sqrt{r^2+a^2}$, então a singularidade ($r=0$) aparece como um anel de raio $a$.",
        "In Boyer–Lindquist coordinates (G = c = 1, M = 1) the outer horizon, inner horizon and equatorial ergosphere sit at $r_\\pm$ and $r=2M$. In the equatorial plane we draw $\\rho=\\sqrt{r^2+a^2}$, so the singularity ($r=0$) shows up as a ring of radius $a$.",
        "En coordenadas de Boyer–Lindquist (G = c = 1, M = 1) el horizonte externo, el interno y la ergosfera ecuatorial están en $r_\\pm$ y $r=2M$. En el plano ecuatorial dibujamos $\\rho=\\sqrt{r^2+a^2}$, así que la singularidad ($r=0$) aparece como un anillo de radio $a$.",
    ),
    "ph_geo": ("Geodésicas (queda a partir do repouso, L = 0)", "Geodesics (drop from rest, L = 0)", "Geodésicas (caída desde el reposo, L = 0)"),
    "ph_geo_txt": (
        "A energia $E$ é fixada pela condição de repouso em $r_0$. O arrasto de referenciais $\\Omega(r)$ faz até um corpo sem momento angular girar. Para o observador externo usamos $\\phi$ de Boyer–Lindquist; para o corpo em queda usamos coordenadas de Kerr entrantes, regulares no horizonte.",
        "The energy $E$ is fixed by the rest condition at $r_0$. Frame dragging $\\Omega(r)$ makes even a zero-angular-momentum body rotate. The distant observer uses Boyer–Lindquist $\\phi$; the infalling body uses ingoing Kerr coordinates, regular at the horizon.",
        "La energía $E$ queda fijada por la condición de reposo en $r_0$. El arrastre de sistemas de referencia $\\Omega(r)$ hace girar incluso a un cuerpo sin momento angular. El observador lejano usa $\\phi$ de Boyer–Lindquist; el cuerpo en caída usa coordenadas de Kerr entrantes, regulares en el horizonte.",
    ),
    "ph_red": ("Redshift e temperatura observada", "Redshift and observed temperature", "Corrimiento al rojo y temperatura observada"),
    "ph_red_txt": (
        "Usamos $g=d\\tau/dt$ como fator de redshift (ignora desvio de luz e ângulo de visada). A temperatura vista de longe é $T_{obs}=g\\,T$ e o brilho cai junto.",
        "We use $g=d\\tau/dt$ as the redshift factor (ignores light bending and viewing angle). The temperature seen from far away is $T_{obs}=g\\,T$ and the brightness fades with it.",
        "Usamos $g=d\\tau/dt$ como factor de corrimiento al rojo (ignora la curvatura de la luz y el ángulo de visión). La temperatura vista desde lejos es $T_{obs}=g\\,T$ y el brillo cae con ella.",
    ),
    "ph_thermo": ("Termodinâmica do buraco negro", "Black-hole thermodynamics", "Termodinámica del agujero negro"),
    "ph_thermo_txt": (
        "Com $J$ constante, a primeira lei dá $dS = dM c^2/T_H$. Um corpo de massa $m$ largado de $r_0$ soma $\\Delta M = mE$. A segunda lei generalizada exige $\\Delta S_{BH} - S_{corpo} \\ge 0$. Se a entropia digitada passar da de um buraco negro com a mesma massa, o corpo viola o limite de Bekenstein e a tabela avisa.",
        "With constant $J$, the first law gives $dS = dM c^2/T_H$. A body of mass $m$ dropped from $r_0$ adds $\\Delta M = mE$. The generalised second law requires $\\Delta S_{BH} - S_{body} \\ge 0$. If the typed entropy exceeds that of a black hole of the same mass, the body breaks the Bekenstein bound and the table warns you.",
        "Con $J$ constante, la primera ley da $dS = dM c^2/T_H$. Un cuerpo de masa $m$ soltado desde $r_0$ suma $\\Delta M = mE$. La segunda ley generalizada exige $\\Delta S_{BH} - S_{cuerpo} \\ge 0$. Si la entropía escrita supera la de un agujero negro de igual masa, el cuerpo viola el límite de Bekenstein y la tabla avisa.",
    ),
    "ph_approx": ("Aproximações do modelo", "Model approximations", "Aproximaciones del modelo"),
    "ph_approx_txt": (
        "- Os corpos são partículas de teste no plano equatorial, largadas do repouso, sem momento angular e sem interagir entre si.\n"
        "- A reação do buraco negro (opcional) soma $mE$ à massa no instante em que o corpo cruza $r_+$, conserva $J$ e não recalcula as geodésicas dos outros corpos.\n"
        "- Temperatura e entropia dos corpos são rótulos digitados: não evoluem. Só a temperatura observada sofre redshift.\n"
        "- A região entre $r_-$ e o anel é a solução clássica ideal de Kerr. Efeitos quânticos e instabilidades do horizonte interno não são modelados.",
        "- Bodies are test particles in the equatorial plane, dropped from rest, with no angular momentum and no mutual interaction.\n"
        "- The optional backreaction adds $mE$ to the mass the moment a body crosses $r_+$, conserves $J$ and does not recompute the other bodies' geodesics.\n"
        "- Body temperature and entropy are typed labels: they do not evolve. Only the observed temperature is redshifted.\n"
        "- The region between $r_-$ and the ring is the ideal classical Kerr solution. Quantum effects and inner-horizon instabilities are not modelled.",
        "- Los cuerpos son partículas de prueba en el plano ecuatorial, soltadas desde el reposo, sin momento angular y sin interactuar entre sí.\n"
        "- La reacción opcional suma $mE$ a la masa en el instante en que el cuerpo cruza $r_+$, conserva $J$ y no recalcula las geodésicas de los otros cuerpos.\n"
        "- La temperatura y la entropía de los cuerpos son etiquetas escritas: no evolucionan. Solo la temperatura observada sufre corrimiento al rojo.\n"
        "- La región entre $r_-$ y el anillo es la solución clásica ideal de Kerr. No se modelan efectos cuánticos ni inestabilidades del horizonte interno.",
    ),
    "ph_evap": ("Tempo de evaporação (Schwarzschild)", "Evaporation time (Schwarzschild)", "Tiempo de evaporación (Schwarzschild)"),
}


def tr(key: str, **kw) -> str:
    """Devolve o texto traduzido para o idioma escolhido (variável global LANG)."""
    text = T[key][LANG]
    return text.format(**kw) if kw else text


# ==============================================================================
# 2. ESTILO CSS (DARK NEON)
# ==============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Inter:wght@400;500;600&display=swap');
html, body, .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp {
    background:
        radial-gradient(1100px 650px at 12% -8%, rgba(122,0,255,0.22) 0%, transparent 60%),
        radial-gradient(900px 600px at 98% 6%, rgba(0,243,255,0.12) 0%, transparent 55%),
        #050510;
    color: #e0f7fa;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b0b26 0%, #07071a 100%);
    border-right: 1px solid rgba(0,243,255,0.25);
}
.hero {
    padding: 1.1rem 1.5rem; margin-bottom: 0.9rem; border-radius: 16px;
    border: 1px solid rgba(0,243,255,0.35);
    background: linear-gradient(135deg, rgba(122,0,255,0.20), rgba(0,243,255,0.07));
    box-shadow: 0 0 32px rgba(122,0,255,0.25), inset 0 0 30px rgba(0,243,255,0.05);
}
.hero h1 {
    font-family: 'Orbitron', sans-serif; font-weight: 700; margin: 0; font-size: 1.9rem;
    letter-spacing: 0.02em; color: #00f3ff; text-shadow: 0 0 14px rgba(0,243,255,0.55);
}
.hero p { margin: 0.35rem 0 0 0; color: #9fe9ff; opacity: 0.85; font-size: 0.95rem; }
h2, h3 { font-family: 'Orbitron', sans-serif; color: #00f3ff !important; text-shadow: 0 0 10px rgba(0,243,255,0.4); }
[data-testid="stMetric"] {
    background: rgba(12,12,40,0.65); border: 1px solid rgba(0,243,255,0.25);
    border-radius: 12px; padding: 0.7rem 0.9rem;
    box-shadow: 0 0 14px rgba(122,0,255,0.15);
}
[data-testid="stMetricLabel"] { color: #8fd8e8; }
[data-testid="stMetricValue"] { font-family: 'Orbitron', sans-serif; font-size: 1.25rem; color: #ffffff; }
.stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
.stTabs [data-baseweb="tab"] {
    background: rgba(12,12,40,0.6); border: 1px solid rgba(0,243,255,0.2);
    border-radius: 10px 10px 0 0; padding: 0.5rem 1.1rem;
}
.stTabs [aria-selected="true"] { border-color: #ff007f; box-shadow: 0 0 14px rgba(255,0,127,0.4); }
.stButton > button {
    background: linear-gradient(90deg, #ff007f, #7a00ff); color: #fff; font-weight: 700;
    border: 1px solid #00f3ff; border-radius: 8px; padding: 0.55rem 1.1rem;
    box-shadow: 0 0 15px rgba(255,0,127,0.45); transition: all 0.2s ease-in-out;
}
.stButton > button:hover { box-shadow: 0 0 25px rgba(0,243,255,0.8); transform: scale(1.02); color: #fff; }
.caption-neon { color: #8fd8e8; font-size: 0.85rem; opacity: 0.9; }
</style>
"""


# ==============================================================================
# 3. UTILIDADES
# ==============================================================================
def call_stretch(fn, *args, **kwargs):
    """Chama um widget com largura total, compatível com versões novas e antigas."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def parse_float(text: str):
    """Converte texto (aceita vírgula decimal e notação científica). None se inválido."""
    try:
        v = float(str(text).strip().replace(",", "."))
    except ValueError:
        return None
    return v if (math.isfinite(v) and v > 0) else None


def sci(x: float, digits: int = 3) -> str:
    """Notação científica curta."""
    return f"{x:.{digits}e}"


def fmt_seconds(s: float) -> str:
    """Formata segundos na unidade mais legível."""
    if s <= 0:
        return "0 s"
    for unit, factor in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)):
        if s >= factor:
            return f"{s / factor:.3g} {unit}"
    return f"{s:.2e} s"


def hex_rgba(h: str, a: float) -> str:
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a:.2f})"


def nice_step(span: float) -> float:
    """Passo 'redondo' (1, 2, 5 × 10^k) para o grid polar."""
    raw = span / 6.0
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def circle_xy(radius: float, n: int = 181):
    ang = np.linspace(0, 2 * np.pi, n)
    return radius * np.cos(ang), radius * np.sin(ang)


def to_tg(value: float, unit: str, tg_seconds: float) -> float:
    """Converte a duração digitada (t_g, ms ou s) para unidades de t_g."""
    if unit == "tg":
        return value
    return value * (1e-3 if unit == "ms" else 1.0) / tg_seconds


# ==============================================================================
# 4. FÍSICA
# ==============================================================================
def bh_props(m_sun: float, a: float) -> dict:
    """
    Propriedades de um buraco negro de Kerr com massa m_sun (M☉) e spin a* = a.
      r_g   = GM/c²                         (unidade de comprimento)
      r±    = 1 ± √(1-a²)   em unidades de r_g
      S     = A/(4 l_p²),   A = 4π (r+² + a²) r_g² = 8π r+ r_g²
      T_H   = ħc √(1-a²) / (4π k_B r_g r+)
      Ω_H   = a c / (2 r_g r+)
    """
    m_kg = m_sun * MSUN
    r_g = G * m_kg / C**2
    s = math.sqrt(max(0.0, 1.0 - a * a))
    rp, rm = 1.0 + s, 1.0 - s
    return dict(
        m_kg=m_kg, r_g=r_g, rp=rp, rm=rm,
        S=8.0 * math.pi * rp * r_g**2 / (4.0 * LP2),
        T=HBAR * C * s / (4.0 * math.pi * KB * r_g * rp),
        omega=a * C / (2.0 * r_g * rp),
        tg=r_g / C,
        tidal_g=2.0 * C**2 / (rp**3 * r_g**2) / G_EARTH,
        t_evap_yr=5120.0 * math.pi * G**2 * m_kg**3 / (HBAR * C**4) / YEAR,
    )


def mass_from_mode(mode: str, value: float, a: float) -> float:
    """
    Para spin fixo:  T_H ∝ 1/M  e  S ∝ M².  Invertemos a partir de M = 1 M☉.
    """
    ref = bh_props(1.0, a)
    if mode == "mass":
        return value
    if mode == "temp":
        return ref["T"] / value
    return math.sqrt(value / ref["S"])


@st.cache_data(show_spinner=False)
def integrate_geodesic(r0: float, a: float) -> dict:
    """
    Geodésica equatorial de Kerr com L = 0, largada do repouso em r0 (M = 1).

    Equações (ponto = d/dτ):
        (r² ṙ)² = R(r) = E²(r²+a²)² − Δ (r² + a²E²),    Δ = r² − 2r + a²
        r̈ = ½ dV/dr  com V = R / r⁴       (forma de 2ª ordem, evita o ponto de retorno)
        ṫ  = E A / (r² Δ)                 (A = (r²+a²)² − a²Δ)   [Boyer–Lindquist]
        φ̇  = 2 a E / (r Δ)                                        [Boyer–Lindquist]
        φ̃̇ = φ̇ + a ṙ / Δ  (regular no horizonte, coordenada de Kerr entrante)

    Retorna arrays em função do tempo próprio τ e o índice até onde t e φ
    (Boyer–Lindquist) são válidos: depois de r < r+ (1+10⁻³) eles divergem.
    """
    a2 = a * a
    rp = 1.0 + math.sqrt(max(0.0, 1.0 - a2))
    d0 = r0 * r0 - 2.0 * r0 + a2
    a0_ = (r0 * r0 + a2) ** 2 - a2 * d0
    e2 = d0 * r0 * r0 / a0_          # E² da condição ṙ(r0) = 0
    e = math.sqrt(e2)
    r_ext = rp * (1.0 + 1e-3)        # limite onde consideramos o corpo "congelado"
    r_stop = 0.03                    # parada perto da singularidade

    def rad_R(r):
        d = r * r - 2.0 * r + a2
        return e2 * (r * r + a2) ** 2 - d * (r * r + a2 * e2)

    def acc(r):
        rr = r * r
        d = rr - 2.0 * r + a2
        big_r = e2 * (rr + a2) ** 2 - d * (rr + a2 * e2)
        dr = 4.0 * e2 * r * (rr + a2) - (2.0 * r - 2.0) * (rr + a2 * e2) - 2.0 * r * d
        return 0.5 * (dr / rr**2 - 4.0 * big_r / (rr**2 * r))

    def deriv(r, rd, bl):
        rr = r * r
        d = rr - 2.0 * r + a2
        sq = math.sqrt(max(rad_R(r), 0.0))
        if bl:
            a_big = (rr + a2) ** 2 - a2 * d
            tdot = e * a_big / (rr * d)
            phdot = 2.0 * a * e / (r * d)
        else:
            tdot = phdot = 0.0
        if a > 0.0:
            ptdot = a * (rr + a2 * e2 - e2 * (d + 4.0 * r)) / (rr * (2.0 * e * r + sq))
        else:
            ptdot = 0.0
        return rd, acc(r), tdot, phdot, ptdot

    r, rd, tt, ph, pt, tau = r0, 0.0, 0.0, 0.0, 0.0, 0.0
    taus, rs, tts, phs, pts = [0.0], [r], [0.0], [0.0], [0.0]
    bl, ext_idx, tau_h = True, None, None

    for _ in range(60000):
        speed = abs(rd) + 1e-9
        h = min(0.02, 0.02 * r / speed)                 # passo adaptativo
        if bl:
            h = min(h, max(0.05 * (r - rp) / speed, 1e-7))
        h = max(h, 1e-9)
        k1 = deriv(r, rd, bl)
        k2 = deriv(r + 0.5 * h * k1[0], rd + 0.5 * h * k1[1], bl)
        k3 = deriv(r + 0.5 * h * k2[0], rd + 0.5 * h * k2[1], bl)
        k4 = deriv(r + h * k3[0], rd + h * k3[1], bl)
        step = [(k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) * h / 6.0 for i in range(5)]
        r_new, rd, tt, ph, pt = r + step[0], rd + step[1], tt + step[2], ph + step[3], pt + step[4]
        if tau_h is None and r_new <= rp:               # cruzamento do horizonte
            tau_h = tau + h * (r - rp) / max(r - r_new, 1e-30)
        tau += h
        r = r_new
        taus.append(tau); rs.append(r); tts.append(tt); phs.append(ph); pts.append(pt)
        if bl and r <= r_ext:
            bl, ext_idx = False, len(taus) - 1          # desliga t e φ de Boyer–Lindquist
        if r <= r_stop:
            break

    if ext_idx is None:
        ext_idx = len(taus) - 1
    if tau_h is None:
        tau_h = taus[-1]
    return dict(
        tau=np.array(taus), r=np.array(rs), tt=np.array(tts), ph=np.array(phs),
        pt=np.array(pts), ext_idx=ext_idx, tau_h=tau_h, tau_end=taus[-1], E=e, rp=rp,
    )


def redshift_g(r: np.ndarray, e: float, a: float) -> np.ndarray:
    """g = dτ/dt = r² Δ / (E A) ao longo da geodésica (→ 0 no horizonte)."""
    d = r**2 - 2.0 * r + a * a
    a_big = (r**2 + a * a) ** 2 - a * a * d
    return np.clip(d * r**2 / (e * a_big), 0.0, None)


def entropy_ledger(m_bh: float, a0: float, tau_h, d_mass, s_body):
    """
    Absorção sequencial (na ordem de τ_h). J = a*·M² é conservado, então
    a* cai quando M cresce. Para cada evento calcula ΔS_BH = S_novo − S_antigo.
    """
    order = np.argsort(tau_h)
    mass, j = m_bh, a0 * m_bh**2
    s_prev = bh_props(mass, a0)["S"]
    per, events = {}, []
    a_cur = a0
    for i in order:
        mass += d_mass[i]
        a_cur = min(j / mass**2, 0.999999)
        s_new = bh_props(mass, a_cur)["S"]
        per[int(i)] = dict(dS=s_new - s_prev)
        events.append((float(tau_h[i]), s_new - s_prev, float(s_body[i])))
        s_prev = s_new
    final = dict(M=mass, a=a_cur, S=s_prev, T=bh_props(mass, a_cur)["T"])
    return per, events, final


def geometry(meff: float, a0: float):
    """
    Curvas do buraco negro no plano equatorial para massa efetiva meff (em M₀)
    e J constante (a_len = a0/meff). Coordenada de desenho ρ = √(r²+a²).
    """
    a_len = a0 / meff
    disc = math.sqrt(max(meff**2 - a_len**2, 0.0))
    rp, rm = meff + disc, meff - disc
    rho_h = math.sqrt(2.0 * meff * rp)            # pois r²+a² = 2Mr nos horizontes
    rho_i = math.sqrt(2.0 * meff * rm)
    rho_e = math.sqrt(4.0 * meff**2 + a_len**2)   # ergosfera equatorial r = 2M
    empty = ([None], [None])
    rotating = a0 > 1e-3
    return dict(
        horizon=circle_xy(rho_h),
        ergo=circle_xy(rho_e) if rotating else empty,
        inner=circle_xy(rho_i) if rotating else empty,
        ring=circle_xy(a_len) if rotating else empty,
        rho_e=rho_e,
    )


# ==============================================================================
# 5. PRESETS DE CORPOS
# ==============================================================================
# símbolo, log10 S por M☉ (expoente base), log10 T típico
BODY_TYPES = {
    "star": dict(sym="★", logS=58.0, logT=3.76),
    "ns": dict(sym="✸", logS=57.0, logT=6.0),
    "gas": dict(sym="☁", logS=60.0, logT=7.5),
    "dust": dict(sym="✦", logS=55.0, logT=2.5),
    "bh": dict(sym="⬤", logS=77.02, logT=-7.21),   # buraco negro pequeno: S ∝ m²
}
BODY_COLUMNS = ["name", "r0", "phi", "mass", "logT", "logS"]


def body_row(kind: str, idx: int, mass: float, r0: float, phi: float) -> dict:
    spec = BODY_TYPES[kind]
    if kind == "bh":
        log_s = spec["logS"] + 2.0 * math.log10(mass)
        log_t = spec["logT"] - math.log10(mass)
    else:
        log_s = spec["logS"] + math.log10(mass)
        log_t = spec["logT"]
    return dict(
        name=f"{spec['sym']}{idx + 1}", r0=round(r0, 2), phi=round(phi % 360.0, 1),
        mass=float(f"{mass:.4g}"), logT=round(log_t, 2), logS=round(log_s, 2),
    )


def make_preset(kind: str, n: int, spread: float, seed: int, m_bh: float) -> pd.DataFrame:
    """Gera a tabela inicial de corpos. As massas são frações da massa do buraco negro."""
    rng = np.random.default_rng(int(seed))
    cycle = ["star", "gas", "ns", "bh", "dust"]
    rows = []
    if kind == "cone":                                  # versão original: corpos num cone
        angles = np.linspace(90 - spread / 2, 90 + spread / 2, n) if n > 1 else [90.0]
        rows = [body_row("star", k, 0.05 * m_bh, 8.0, a) for k, a in enumerate(angles)]
    elif kind == "ring":
        rows = [body_row("star", k, 0.03 * m_bh, 9.0, 90 + 360.0 * k / n) for k in range(n)]
    elif kind == "spiral":
        r_list = np.linspace(6.0, 16.0, n) if n > 1 else [8.0]
        rows = [
            body_row(cycle[k % 5], k, 0.02 * m_bh * (1 + k % 3), r_list[k], 137.5 * k)
            for k in range(n)
        ]
    elif kind == "heavy":
        rows.append(body_row("star", 0, 0.40 * m_bh, 10.0, 90.0))
        for k in range(1, n):
            rows.append(body_row(
                cycle[k % 5], k, rng.uniform(0.005, 0.03) * m_bh,
                rng.uniform(7.0, 13.0), 90 + rng.uniform(-40, 40)))
    else:                                               # "mixed" e "random"
        for k in range(n):
            kk = cycle[k % 5] if kind == "mixed" else cycle[int(rng.integers(0, 5))]
            m = 10 ** rng.uniform(math.log10(0.005), math.log10(0.15)) * m_bh
            rows.append(body_row(kk, k, m, rng.uniform(5.0, 14.0), rng.uniform(0, 360)))
    return pd.DataFrame(rows, columns=BODY_COLUMNS)


def clean_bodies(df_raw: pd.DataFrame, rp0: float):
    """Valida a tabela digitada. Retorna (df limpo, avisos)."""
    df = df_raw.copy()
    for c in BODY_COLUMNS[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=BODY_COLUMNS[1:]).reset_index(drop=True)
    warns = []
    if len(df) > MAX_BODIES:
        df = df.head(MAX_BODIES)
        warns.append(tr("warn_max", n=MAX_BODIES))
    r_min = rp0 * 1.05
    if (df["r0"] < r_min).any():
        df.loc[df["r0"] < r_min, "r0"] = r_min
        warns.append(tr("warn_clip", r=r_min))
    df["mass"] = df["mass"].clip(lower=1e-9)
    df["logS"] = df["logS"].clip(0, 100)
    df["logT"] = df["logT"].clip(-10, 13)
    df["phi"] = df["phi"] % 360.0
    df["name"] = [
        n if isinstance(n, str) and n.strip() else f"B{i + 1}"
        for i, n in enumerate(df["name"].tolist() if len(df) else [])
    ]
    return df, warns


# ==============================================================================
# 6. CENA: AMOSTRAGEM DAS TRAJETÓRIAS NO TEMPO DA ANIMAÇÃO
# ==============================================================================
def build_scene(view, df, sims, a0, m_bh, props, n_frames, duration_tg, backreaction):
    """
    Converte as geodésicas em arrays (N corpos × F quadros).
      view = "ext"  -> grade uniforme em t (Boyer–Lindquist), corpos congelam
      view = "fall" -> grade uniforme em τ (Kerr entrante), corpos cruzam r+
    """
    n = len(df)
    phi0 = np.deg2rad(df["phi"].to_numpy())
    mass = df["mass"].to_numpy()
    e_arr = np.array([s["E"] for s in sims])
    tau_h = np.array([s["tau_h"] for s in sims])
    tau_end = np.array([s["tau_end"] for s in sims])
    d_mass_frac = mass * e_arr / m_bh                    # ΔM/M₀ quando absorvido
    rp0 = 1.0 + math.sqrt(max(0.0, 1.0 - a0 * a0))

    if view == "ext":
        t_auto = 1.15 * max(s["tt"][s["ext_idx"]] for s in sims)
        grid = np.linspace(0.0, duration_tg or t_auto, n_frames)
        r_mat = np.vstack([np.interp(grid, s["tt"][:s["ext_idx"] + 1], s["r"][:s["ext_idx"] + 1]) for s in sims])
        ph_mat = np.vstack([np.interp(grid, s["tt"][:s["ext_idx"] + 1], s["ph"][:s["ext_idx"] + 1]) for s in sims])
        g = np.vstack([redshift_g(r_mat[i], e_arr[i], a0) for i in range(n)])
        meff = np.ones(n_frames)
        n_abs = np.zeros(n_frames, dtype=int)
        inside = np.zeros_like(r_mat, dtype=bool)
        sing = np.zeros_like(r_mat, dtype=bool)
        sym_t = "t"
    else:
        t_auto = 1.03 * tau_end.max()
        grid = np.linspace(0.0, duration_tg or t_auto, n_frames)
        r_mat = np.vstack([np.interp(grid, s["tau"], s["r"]) for s in sims])
        ph_mat = np.vstack([np.interp(grid, s["tau"], s["pt"]) for s in sims])
        g = np.ones_like(r_mat)
        absorbed = grid[None, :] >= tau_h[:, None]
        meff = 1.0 + (d_mass_frac[:, None] * absorbed).sum(axis=0) if backreaction else np.ones(n_frames)
        n_abs = absorbed.sum(axis=0)
        inside = r_mat <= rp0
        sing = grid[None, :] >= tau_end[:, None] - 1e-9
        sym_t = "τ"

    rho = np.sqrt(r_mat**2 + a0**2)
    ang = phi0[:, None] + ph_mat
    log_t = df["logT"].to_numpy()[:, None] + (np.log10(np.maximum(g, 1e-6)) if view == "ext" else np.zeros_like(r_mat))
    opacity = (0.25 + 0.75 * np.sqrt(np.clip(g, 0, 1))) if view == "ext" else np.where(sing, 0.85, 1.0)
    symbols = np.full(r_mat.shape, "circle", dtype=object)
    symbols[inside] = "diamond"
    symbols[sing] = "x"
    tidal = 2.0 * C**2 / (np.maximum(r_mat, 0.03) ** 3 * props["r_g"] ** 2) / G_EARTH

    return dict(
        view=view, grid=grid, X=rho * np.cos(ang), Y=rho * np.sin(ang), R=r_mat, RHO=rho,
        g=g, logT=log_t, opacity=opacity, symbols=symbols, tidal=tidal,
        meff=meff, n_abs=n_abs, sym_t=sym_t, rp0=rp0,
        tau_h=tau_h, tau_end=tau_end, e=e_arr, d_mass=mass * e_arr, d_mass_frac=d_mass_frac,
    )


# ==============================================================================
# 7. FIGURAS
# ==============================================================================
def build_animation_figure(sc, df, a0, tg_s, opts):
    """Cena animada: estrelas, grid, horizontes, anel, rastros, halos e corpos."""
    n, f = sc["X"].shape
    view, grid, meff = sc["view"], sc["grid"], sc["meff"]
    names = df["name"].tolist()
    colors = [PALETTE[i % len(PALETTE)] for i in range(n)]
    geo0 = geometry(1.0, a0)
    lim = float(max(sc["RHO"].max(), geo0["rho_e"], 3.0) * 1.15)
    lim_x = lim * 1.7                                     # preenche a largura da página

    # --- tamanhos (massa) e halos (entropia) ---------------------------------
    mass = df["mass"].to_numpy()
    sizes = 9 + 17 * (mass / mass.max()) ** 0.4
    log_s = df["logS"].to_numpy()
    s_norm = (log_s - log_s.min()) / (log_s.max() - log_s.min()) if log_s.max() > log_s.min() else np.full(n, 0.5)
    glow_sizes = sizes + 16 + 40 * s_norm
    log_t_all = df["logT"].to_numpy()
    cmax = float(log_t_all.max() + 0.5)
    cmin = float(log_t_all.min() - (3.0 if view == "ext" else 0.5))

    fig = go.Figure()
    idx = {}

    # 0) campo de estrelas (estático) --------------------------------------------
    rng = np.random.default_rng(11)
    ns = 260 if opts["stars"] else 0
    fig.add_trace(go.Scatter(
        x=rng.uniform(-lim_x, lim_x, ns), y=rng.uniform(-lim, lim, ns), mode="markers",
        marker=dict(size=rng.uniform(1, 3.5, ns), color="#cfe9ff", opacity=rng.uniform(0.15, 0.8, ns)),
        hoverinfo="skip", showlegend=False))
    # 1) grid polar ----------------------------------------------------------------
    step = nice_step(2 * lim)
    gx, gy = [], []
    for rad in np.arange(step, lim * 1.8, step):
        cx, cy = circle_xy(rad, 121)
        gx += list(cx) + [None]; gy += list(cy) + [None]
    for k in range(8):
        a_ = k * math.pi / 4
        gx += [0, lim_x * 1.2 * math.cos(a_), None]; gy += [0, lim_x * 1.2 * math.sin(a_), None]
    fig.add_trace(go.Scatter(x=gx, y=gy, mode="lines", line=dict(color="rgba(70,90,170,0.22)", width=1),
                             hoverinfo="skip", showlegend=False))
    # 2) caminhos completos fantasmas (estático) -----------------------------------
    px, py = [], []
    for i in range(n):
        px += list(sc["X"][i]) + [None]; py += list(sc["Y"][i]) + [None]
    fig.add_trace(go.Scatter(x=px, y=py, mode="lines", line=dict(color="rgba(255,255,255,0.10)", width=1, dash="dot"),
                             hoverinfo="skip", showlegend=False))

    # geometria dinâmica (muda quando o buraco negro ganha massa) --------------
    geos = [geometry(m, a0) for m in meff]
    rotating = a0 > 1e-3
    show_ergo = opts["ergo"] and rotating
    fig.add_trace(go.Scatter(  # ergosfera
        x=geos[0]["ergo"][0] if show_ergo else [None], y=geos[0]["ergo"][1] if show_ergo else [None],
        mode="lines", fill="toself", fillcolor="rgba(122,0,255,0.12)",
        line=dict(color="rgba(160,80,255,0.9)", width=2, dash="dash"),
        name=tr("lg_ergo"), hoverinfo="name", showlegend=show_ergo))
    fig.add_trace(go.Scatter(  # horizonte externo
        x=geos[0]["horizon"][0], y=geos[0]["horizon"][1], mode="lines", fill="toself",
        fillcolor="rgba(0,0,0,0.92)", line=dict(color="#ff007f", width=3),
        name=tr("lg_horizon"), hoverinfo="name"))
    fig.add_trace(go.Scatter(  # horizonte interno
        x=geos[0]["inner"][0] if show_ergo else [None], y=geos[0]["inner"][1] if show_ergo else [None],
        mode="lines", line=dict(color="rgba(0,243,255,0.8)", width=2, dash="dash"),
        name=tr("lg_inner"), hoverinfo="name", showlegend=show_ergo))
    fig.add_trace(go.Scatter(  # anel de singularidade
        x=geos[0]["ring"][0], y=geos[0]["ring"][1], mode="lines",
        line=dict(color="#ff2a2a", width=4), name=tr("lg_ring"), hoverinfo="name", showlegend=rotating))
    fig.add_trace(go.Scatter(  # singularidade pontual (só sem rotação)
        x=[0] if not rotating else [None], y=[0] if not rotating else [None], mode="markers",
        marker=dict(size=11, color="#050510", line=dict(color="#ff2a2a", width=3)),
        name=tr("lg_sing"), hoverinfo="name", showlegend=not rotating))
    dyn_geo_idx = [3, 4, 5, 6]                              # ergo, horizonte, interno, anel

    # rastros (um por corpo) -----------------------------------------------------
    trail_start = len(fig.data)
    for i in range(n):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                                 line=dict(color=hex_rgba(colors[i], 0.6), width=2),
                                 hoverinfo="skip", showlegend=False))
    # halos de entropia e corpos -----------------------------------------------
    glow_idx = len(fig.data)

    def glow_colors(k):
        base = 0.10 + 0.22 * s_norm
        return [hex_rgba(colors[i], float(base[i] * sc["opacity"][i, k])) for i in range(n)]

    fig.add_trace(go.Scatter(
        x=sc["X"][:, 0], y=sc["Y"][:, 0], mode="markers", hoverinfo="skip", showlegend=False,
        marker=dict(size=glow_sizes if opts["glow"] else sizes * 0, color=glow_colors(0), line=dict(width=0))))
    body_idx = len(fig.data)

    def hover(k):
        return [
            f"<b>{names[i]}</b><br>r = {sc['R'][i, k]:.2f} r_g"
            f"<br>{tr('hover_T')} = {10 ** sc['logT'][i, k]:.3g} K"
            f"<br>S = 10^{log_s[i]:.1f} k_B · m = {mass[i]:.3g} M☉"
            for i in range(n)
        ]

    labels = names if opts["labels"] else [""] * n
    fig.add_trace(go.Scatter(
        x=sc["X"][:, 0], y=sc["Y"][:, 0], mode="markers+text" if opts["labels"] else "markers",
        text=labels, textposition="top center", textfont=dict(size=11, color="#e0f7fa"),
        hovertext=hover(0), hoverinfo="text", name=tr("lg_bodies"),
        marker=dict(
            size=sizes, color=sc["logT"][:, 0], colorscale=NEON_SCALE, cmin=cmin, cmax=cmax,
            symbol=list(sc["symbols"][:, 0]), opacity=list(sc["opacity"][:, 0]),
            line=dict(width=1.5, color="#ffffff"),
            colorbar=dict(title=dict(text=tr("cbar_ext" if view == "ext" else "cbar_fall"), side="right"),
                          thickness=12, len=0.55, x=1.01, outlinewidth=0, tickfont=dict(color="#9fe9ff")))))

    # --- quadros -----------------------------------------------------------------
    sym_t = sc["sym_t"]

    def hud(k):
        txt = f"{sym_t} = {grid[k]:.2f} t_g ({fmt_seconds(grid[k] * tg_s)})"
        if view == "fall":
            txt += f"   ·   M_eff = {meff[k]:.3f} M₀   ·   {tr('hud_absorbed')}: {sc['n_abs'][k]}/{n}"
        else:
            txt += f"   ·   {tr('hud_frozen')}: {int((sc['g'][:, k] < 0.05).sum())}/{n}"
        return txt

    frames, trail = [], opts["trail"]
    traces_idx = dyn_geo_idx + list(range(trail_start, trail_start + n)) + [glow_idx, body_idx]
    for k in range(f):
        g_k = geos[k]
        data = [
            go.Scatter(x=g_k["ergo"][0] if show_ergo else [None], y=g_k["ergo"][1] if show_ergo else [None]),
            go.Scatter(x=g_k["horizon"][0], y=g_k["horizon"][1]),
            go.Scatter(x=g_k["inner"][0] if show_ergo else [None], y=g_k["inner"][1] if show_ergo else [None]),
            go.Scatter(x=g_k["ring"][0], y=g_k["ring"][1]),
        ]
        lo = max(0, k - trail)
        for i in range(n):
            if trail > 0:
                data.append(go.Scatter(x=sc["X"][i, lo:k + 1], y=sc["Y"][i, lo:k + 1]))
            else:
                data.append(go.Scatter(x=[None], y=[None]))
        data.append(go.Scatter(x=sc["X"][:, k], y=sc["Y"][:, k], marker=dict(color=glow_colors(k))))
        data.append(go.Scatter(
            x=sc["X"][:, k], y=sc["Y"][:, k], hovertext=hover(k),
            marker=dict(color=sc["logT"][:, k], symbol=list(sc["symbols"][:, k]),
                        opacity=list(sc["opacity"][:, k]))))
        frames.append(go.Frame(data=data, traces=traces_idx, name=f"f{k}", layout=go.Layout(title_text=hud(k))))
    fig.frames = frames

    # --- controles: play/pause/reset + slider de tempo ----------------------------
    anim = dict(mode="immediate", transition=dict(duration=0))
    tick_every = max(1, f // 8)
    steps = [
        dict(method="animate", label=f"{grid[k]:.1f}" if k % tick_every == 0 else "",
             args=[[f"f{k}"], dict(**anim, frame=dict(duration=0, redraw=True))])
        for k in range(f)
    ]
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#050510", plot_bgcolor="#07071a", height=760,
        margin=dict(l=10, r=10, t=60, b=120),
        xaxis=dict(range=[-lim_x, lim_x], scaleanchor="y", scaleratio=1, showgrid=False, zeroline=False,
                   title="x (r_g)", color="#6a7aa8"),
        yaxis=dict(range=[-lim, lim], showgrid=False, zeroline=False, title="y (r_g)", color="#6a7aa8"),
        title=dict(text=hud(0), x=0.5, font=dict(color="#00f3ff", size=16)),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(10,10,30,0.65)", bordercolor="rgba(0,243,255,0.4)", borderwidth=1),
        updatemenus=[dict(
            type="buttons", direction="left", showactive=False, x=0.0, y=0, xanchor="left", yanchor="top",
            pad=dict(t=55, r=6), bgcolor="rgba(20,10,50,0.9)", bordercolor="#00f3ff",
            buttons=[
                dict(label=tr("play"), method="animate",
                     args=[None, dict(frame=dict(duration=opts["frame_ms"], redraw=True), fromcurrent=True,
                                      transition=dict(duration=0))]),
                dict(label=tr("pause"), method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                        transition=dict(duration=0))]),
                dict(label=tr("reset"), method="animate",
                     args=[["f0"], dict(**anim, frame=dict(duration=0, redraw=True))]),
            ])],
        sliders=[dict(active=0, x=0.30, len=0.70, y=0, yanchor="top", pad=dict(t=45, b=0),
                      currentvalue=dict(prefix=f"{sym_t} [t_g] = ", font=dict(color="#9fe9ff", size=13)),
                      bgcolor="#14143a", bordercolor="#00f3ff", activebgcolor="#ff007f",
                      font=dict(color="#6a7aa8", size=10), steps=steps)],
    )
    # halo difuso ao redor do horizonte (estético, estático) -----------------------
    rho_h0 = float(geo0["horizon"][0][0]) if geo0["horizon"][0][0] is not None else 2.0
    for k in range(1, 6):
        rr = rho_h0 * (1 + 0.18 * k)
        fig.add_shape(type="circle", x0=-rr, x1=rr, y0=-rr, y1=rr, line_width=0,
                      fillcolor=f"rgba(255,0,127,{0.05 - 0.008 * k:.3f})", layer="below")
    return fig


def dark_fig(title, xt, yt, h=380, ylog=False):
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,8,26,0.6)", height=h,
        title=dict(text=title, font=dict(color="#00f3ff", size=15)),
        xaxis=dict(title=xt, gridcolor="#141432"),
        yaxis=dict(title=yt, gridcolor="#141432", type="log" if ylog else "linear"),
        legend=dict(bgcolor="rgba(10,10,30,0.5)"), margin=dict(l=10, r=10, t=50, b=10))
    return fig


def build_analysis_figures(sc, df, a0, events, props):
    """Gráficos da aba Análise."""
    n = len(df)
    names = df["name"].tolist()
    colors = [PALETTE[i % len(PALETTE)] for i in range(n)]
    grid = sc["grid"]
    xt = f"{sc['sym_t']} (t_g)"
    figs = {}

    # 1) raio de cada corpo ------------------------------------------------------
    f1 = dark_fig(tr("ch_radial"), xt, tr("ax_r"))
    for i in range(n):
        f1.add_trace(go.Scatter(x=grid, y=sc["R"][i], name=names[i], line=dict(color=colors[i], width=2)))
    f1.add_hline(y=sc["rp0"], line=dict(color="#ff007f", dash="dash"), annotation_text="r₊")
    if a0 > 1e-3:
        f1.add_hline(y=2 - sc["rp0"], line=dict(color="#00f3ff", dash="dot"), annotation_text="r₋")
    figs["radial"] = f1

    # 2) T observada (visão externa) ou maré (visão em queda) ---------------------
    if sc["view"] == "ext":
        f2 = dark_fig(tr("ch_tobs"), xt, tr("ax_T"), ylog=True)
        for i in range(n):
            f2.add_trace(go.Scatter(x=grid, y=10 ** sc["logT"][i], name=names[i], line=dict(color=colors[i], width=2)))
    else:
        f2 = dark_fig(tr("ch_tidal"), xt, tr("ax_tidal"), ylog=True)
        for i in range(n):
            f2.add_trace(go.Scatter(x=grid, y=sc["tidal"][i], name=names[i], line=dict(color=colors[i], width=2)))
    figs["second"] = f2

    # 3) tamanho do enxame ------------------------------------------------------------
    f3 = dark_fig(tr("ch_swarm"), xt, tr("ax_sep"))
    if n >= 2:
        dx = sc["X"][:, None, :] - sc["X"][None, :, :]
        dy = sc["Y"][:, None, :] - sc["Y"][None, :, :]
        mean_sep = np.sqrt(dx**2 + dy**2).sum(axis=(0, 1)) / (n * (n - 1))
        f3.add_trace(go.Scatter(x=grid, y=mean_sep, name=tr("sep_mean"), line=dict(color="#ffea00", width=2.5)))
    f3.add_trace(go.Scatter(x=grid, y=sc["RHO"].mean(axis=0), name=tr("rho_mean"), line=dict(color="#00ff9d", width=2.5)))
    figs["swarm"] = f3

    # 4) contabilidade de entropia (sempre em τ) -----------------------------------------
    f4 = dark_fig(tr("ch_entropy"), tr("ax_tau"), tr("ax_dS"))
    taus = [0.0] + [e[0] for e in sorted(events)]
    cum_bh = np.concatenate([[0.0], np.cumsum([e[1] for e in sorted(events)])])
    cum_out = -np.concatenate([[0.0], np.cumsum([e[2] for e in sorted(events)])])
    for y, name, col in ((cum_bh, tr("dS_bh"), "#ff007f"), (cum_out, tr("dS_out"), "#00f3ff"),
                         (cum_bh + cum_out, tr("dS_tot"), "#ffea00")):
        f4.add_trace(go.Scatter(x=taus, y=y, name=name, line=dict(color=col, width=2.5, shape="hv")))
    figs["entropy"] = f4
    return figs


# ==============================================================================
# 8. INTERFACE
# ==============================================================================
# ---- 8.1 idioma ------------------------------------------------------------
lang_name = st.sidebar.selectbox("🌐 Language / Idioma", list(LANGS), key="lang_sel")
LANG = LANGS[lang_name]
st.markdown(CSS, unsafe_allow_html=True)

# ---- 8.2 barra lateral: buraco negro ---------------------------------------
st.sidebar.header(tr("sb_bh"))
spin = st.sidebar.slider(tr("spin"), 0.0, 0.998, 0.60, 0.01, format="%.3f", help=tr("spin_help"))
bh_mode = st.sidebar.radio(tr("define_by"), ["mass", "temp", "entropy"],
                           format_func=lambda k: tr("mode_" + k), key="bh_mode")
_ref10 = bh_props(10.0, 0.6)
_defaults = {"mass": "10", "temp": sci(_ref10["T"], 3), "entropy": sci(_ref10["S"], 3)}
bh_text = st.sidebar.text_input(tr("val_" + bh_mode), _defaults[bh_mode], key=f"bh_val_{bh_mode}",
                                help=tr("val_help"))
bh_value = parse_float(bh_text)
if bh_value is None:
    st.sidebar.warning(tr("bad_number"))
    bh_value = parse_float(_defaults[bh_mode])
M_BH = mass_from_mode(bh_mode, bh_value, spin)
props = bh_props(M_BH, spin)

# ---- 8.3 barra lateral: tempo e animação -------------------------------------
st.sidebar.header(tr("sb_sim"))
auto_dur = st.sidebar.toggle(tr("dur_auto"), True)
duration_tg = None
if not auto_dur:
    unit = st.sidebar.selectbox(tr("dur_unit"), ["tg", "ms", "s"], format_func=lambda k: tr("unit_" + k))
    dur_defaults = {"tg": "150", "ms": "1", "s": "0.01"}
    dur_text = st.sidebar.text_input(tr("dur_value"), dur_defaults[unit], key=f"dur_{unit}", help=tr("val_help"))
    dur_val = parse_float(dur_text)
    if dur_val is None:
        st.sidebar.warning(tr("bad_number"))
    else:
        duration_tg = to_tg(dur_val, unit, props["tg"])
n_frames = st.sidebar.slider(tr("frames"), 40, 200, 90, 5)
frame_ms = st.sidebar.slider(tr("speed"), 15, 150, 50, 5)
trail_len = st.sidebar.slider(tr("trail"), 0, 120, 35, 5)

st.sidebar.header(tr("sb_visual"))
opts = dict(
    ergo=st.sidebar.toggle(tr("show_ergo"), True),
    stars=st.sidebar.toggle(tr("show_stars"), True),
    labels=st.sidebar.toggle(tr("show_labels"), True),
    glow=st.sidebar.toggle(tr("show_glow"), True),
    trail=trail_len, frame_ms=frame_ms,
)
backreaction = st.sidebar.toggle(tr("backreact"), True, help=tr("backreact_help"))

# ---- 8.4 cabeçalho, perspectiva e métricas ------------------------------------
st.markdown(f'<div class="hero"><h1>🌌 {tr("title")}</h1><p>{tr("subtitle")}</p></div>', unsafe_allow_html=True)

view = st.radio(tr("view"), ["ext", "fall"], format_func=lambda k: tr("view_" + k), horizontal=True, key="view")
(st.info if view == "ext" else st.warning)(tr("status_ext" if view == "ext" else "status_fall"))

rg_km = props["r_g"] / 1e3
help_txt = tr("help_rg", rg=f"{rg_km:.4g}", tg=fmt_seconds(props["tg"]))
m1 = st.columns(4)
m1[0].metric(tr("m_mass"), f"{M_BH:.4g} M☉", help=help_txt)
m1[1].metric(tr("m_rplus"), f"{props['rp'] * rg_km:.4g} km", f"{props['rp']:.3f} r_g", delta_color="off")
m1[2].metric(tr("m_ergo"), f"{2 * rg_km:.4g} km", "2.000 r_g", delta_color="off")
m1[3].metric(tr("m_spin"), f"{spin:.3f}")
m2 = st.columns(4)
m2[0].metric(tr("m_T"), f"{sci(props['T'], 3)} K")
m2[1].metric(tr("m_S"), f"{sci(props['S'], 3)} k_B")
m2[2].metric(tr("m_omega"), f"{sci(props['omega'], 3)} rad/s")
m2[3].metric(tr("m_tidal"), f"{sci(props['tidal_g'], 2)}")

tab_sim, tab_an, tab_phys = st.tabs([tr("tab_sim"), tr("tab_an"), tr("tab_phys")])

# ---- 8.5 aba Simulação: corpos + figura ---------------------------------------
with tab_sim:
    st.subheader(tr("bodies"))
    if "bodies_df" not in st.session_state:
        st.session_state.bodies_df = make_preset("mixed", 6, 45.0, 7, M_BH)
        st.session_state.editor_ver = 0

    pc = st.columns([2.2, 1, 1, 1, 1.2])
    preset = pc[0].selectbox(tr("preset"), ["mixed", "cone", "ring", "spiral", "heavy", "random"],
                             format_func=lambda k: tr("p_" + k), key="preset_sel")
    n_bodies = pc[1].slider(tr("n_bodies"), 1, MAX_BODIES, 6, key="n_bodies")
    spread = pc[2].slider(tr("spread"), 10, 180, 45, 5, key="spread", disabled=(preset != "cone"))
    seed = pc[3].number_input(tr("seed"), 0, 9999, 7, key="seed")
    pc[4].markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
    if pc[4].button(tr("apply"), key="apply_preset"):
        st.session_state.bodies_df = make_preset(preset, n_bodies, float(spread), int(seed), M_BH)
        st.session_state.editor_ver += 1

    with st.expander(tr("edit_table"), expanded=False):
        st.markdown(f"<span class='caption-neon'>{tr('table_hint')}</span>", unsafe_allow_html=True)
        col_cfg = {
            "name": st.column_config.TextColumn(tr("col_name")),
            "r0": st.column_config.NumberColumn(tr("col_r0"), min_value=1.05, max_value=200.0, step=0.5, format="%.2f"),
            "phi": st.column_config.NumberColumn(tr("col_phi"), min_value=0.0, max_value=360.0, step=5.0, format="%.1f"),
            "mass": st.column_config.NumberColumn(tr("col_mass"), min_value=1e-9, max_value=1e9, step=0.01, format="%.4g"),
            "logT": st.column_config.NumberColumn(tr("col_logT"), min_value=-10.0, max_value=13.0, step=0.1, format="%.2f"),
            "logS": st.column_config.NumberColumn(tr("col_logS"), min_value=0.0, max_value=100.0, step=0.5, format="%.2f"),
        }
        edited = call_stretch(
            st.data_editor, st.session_state.bodies_df, key=f"editor_{st.session_state.editor_ver}",
            num_rows="dynamic", column_config=col_cfg, hide_index=True)

    df, warns = clean_bodies(edited, props["rp"])
    for w in warns:
        st.warning(w)
    if df.empty:
        st.warning(tr("warn_empty"))
        st.stop()

    sims = [integrate_geodesic(float(round(r, 4)), float(round(spin, 4))) for r in df["r0"]]
    scene = build_scene(view, df, sims, spin, M_BH, props, n_frames, duration_tg, backreaction)
    fig_main = build_animation_figure(scene, df, spin, props["tg"], opts)
    call_stretch(st.plotly_chart, fig_main, config={"displaylogo": False})
    st.markdown(f"<span class='caption-neon'>{tr('marker_help')}</span>", unsafe_allow_html=True)

    with st.expander(tr("eq_expander")):
        if view == "ext":
            st.latex(r"\dot t=\frac{E\,A}{r^{2}\Delta},\quad \frac{d\phi}{dt}=\Omega(r)=\frac{2ar}{A}"
                     r"\;\xrightarrow{\,r\to r_+\,}\;\Omega_H=\frac{a}{2r_+}")
            st.latex(r"g=\frac{d\tau}{dt}=\frac{r^{2}\Delta}{E\,A}\;\xrightarrow{\,r\to r_+\,}\;0"
                     r"\qquad T_{\rm obs}=g\,T")
        else:
            st.latex(r"\ddot r=\tfrac12\frac{d}{dr}\!\left(\frac{R}{r^{4}}\right),\qquad "
                     r"\tau_{\rm anel}<\infty")
            st.latex(r"\dot{\tilde\phi}=\dot\phi+\frac{a\,\dot r}{\Delta}\quad\text{(regular em }r_+)")

# ---- 8.6 aba Análise ------------------------------------------------------------
with tab_an:
    s_body = 10.0 ** df["logS"].to_numpy()
    per, events, final = entropy_ledger(M_BH, spin, scene["tau_h"], scene["d_mass"], s_body)
    figs = build_analysis_figures(scene, df, spin, events, props)

    c1, c2 = st.columns(2)
    with c1:
        call_stretch(st.plotly_chart, figs["radial"], key="fig_radial")
    with c2:
        call_stretch(st.plotly_chart, figs["second"], key="fig_second")
    c3, c4 = st.columns(2)
    with c3:
        call_stretch(st.plotly_chart, figs["swarm"], key="fig_swarm")
    with c4:
        call_stretch(st.plotly_chart, figs["entropy"], key="fig_entropy")

    st.subheader(tr("res_title"))
    rows = []
    for i in range(len(df)):
        s_max = bh_props(float(df["mass"].iloc[i]), 0.0)["S"]           # limite: BN de mesma massa
        d_s = per[i]["dS"]
        rows.append({
            tr("tb_name"): df["name"].iloc[i],
            tr("tb_E"): f"{sims[i]['E']:.4f}",
            tr("tb_tauh"): f"{sims[i]['tau_h']:.2f}",
            tr("tb_taus"): f"{sims[i]['tau_end']:.2f}",
            tr("tb_tfroz"): f"{sims[i]['tt'][sims[i]['ext_idx']]:.1f}",
            tr("tb_dM"): sci(scene["d_mass"][i], 3),
            tr("tb_Sb"): sci(s_body[i], 2),
            tr("tb_dSbh"): sci(d_s, 2),
            tr("tb_gsl"): tr("ok") if d_s - s_body[i] >= 0 else tr("viol"),
            tr("tb_bound"): tr("bound_ok") if s_body[i] <= s_max else tr("bound_bad"),
        })
    call_stretch(st.dataframe, pd.DataFrame(rows), hide_index=True)

    st.subheader(tr("final_state"))
    fc = st.columns(4)
    fc[0].metric(tr("fs_mass"), f"{final['M']:.5g} M☉", f"{final['M'] - M_BH:+.3g}", delta_color="off")
    fc[1].metric(tr("fs_spin"), f"{final['a']:.4f}", f"{final['a'] - spin:+.4f}", delta_color="off")
    fc[2].metric(tr("fs_T"), f"{sci(final['T'], 3)} K")
    fc[3].metric(tr("fs_S"), f"{sci(final['S'], 3)} k_B")

# ---- 8.7 aba Física ----------------------------------------------------------------
with tab_phys:
    st.subheader(tr("ph_kerr"))
    st.markdown(tr("ph_kerr_txt"))
    st.latex(r"\Delta=r^{2}-2Mr+a^{2},\qquad r_\pm=M\pm\sqrt{M^{2}-a^{2}},\qquad "
             r"\rho_{\rm anel}=a")
    st.subheader(tr("ph_geo"))
    st.markdown(tr("ph_geo_txt"))
    st.latex(r"\left(r^{2}\dot r\right)^{2}=R(r)=E^{2}(r^{2}+a^{2})^{2}-\Delta\,(r^{2}+a^{2}E^{2}),"
             r"\qquad E^{2}=\frac{\Delta_0\,r_0^{2}}{A_0}")
    st.latex(r"\dot t=\frac{E\,A}{r^{2}\Delta},\quad \dot\phi=\frac{2aE}{r\Delta},\quad "
             r"A=(r^{2}+a^{2})^{2}-a^{2}\Delta")
    st.subheader(tr("ph_red"))
    st.markdown(tr("ph_red_txt"))
    st.subheader(tr("ph_thermo"))
    st.latex(r"S_{BH}=\frac{k_B c^{3}\mathcal A}{4G\hbar},\quad \mathcal A=4\pi\,(r_+^{2}+a^{2})\,r_g^{2}")
    st.latex(r"T_H=\frac{\hbar c}{4\pi k_B r_g}\,\frac{\sqrt{1-a_*^{2}}}{1+\sqrt{1-a_*^{2}}},\qquad "
             r"\Omega_H=\frac{a_*\,c}{2r_g\left(1+\sqrt{1-a_*^{2}}\right)}")
    st.latex(r"dM\,c^{2}=T_H\,dS+\Omega_H\,dJ,\qquad \Delta S_{BH}-S_{\rm corpo}\;\ge\;0")
    st.markdown(tr("ph_thermo_txt"))
    st.caption(f"{tr('ph_evap')}: ≈ {sci(props['t_evap_yr'], 2)} yr")
    st.subheader(tr("ph_approx"))
    st.markdown(tr("ph_approx_txt"))
