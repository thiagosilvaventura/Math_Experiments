import numpy as np
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# 1. CONFIGURAÇÃO DA PÁGINA E ESTILO DARK NEON
# ==========================================
st.set_page_config(
    page_title="Queda Relativística — Dark Neon",
    page_icon="🌌",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #050510;
        color: #e0f7fa;
    }
    h1, h2, h3 {
        color: #00f3ff !important;
        text-shadow: 0 0 10px rgba(0, 243, 255, 0.5);
    }
    .stButton > button {
        background: linear-gradient(90deg, #ff007f, #7a00ff);
        color: white;
        border: 1px solid #00f3ff;
        border-radius: 8px;
        font-weight: bold;
        padding: 0.6rem 1.2rem;
        box-shadow: 0 0 15px rgba(255, 0, 127, 0.5);
        transition: all 0.2s ease-in-out;
    }
    .stButton > button:hover {
        box-shadow: 0 0 25px rgba(0, 243, 255, 0.8);
        transform: scale(1.02);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. ESTADO DO BOTÃO DE ALTERNÂNCIA DE VISÃO
# ==========================================
if "visao" not in st.session_state:
    st.session_state.visao = "externo"


def alternar_visao():
    st.session_state.visao = (
        "queda" if st.session_state.visao == "externo" else "externo"
    )


# ==========================================
# 3. CONTROLES NA BARRA LATERAL
# ==========================================
st.sidebar.header("⚙️ Parâmetros do Espaço-Tempo")
r_s = st.sidebar.slider("Raio do Horizonte de Eventos (r_s)", 1.0, 3.0, 2.0, 0.2)
r_0 = st.sidebar.slider("Distância Inicial (r_0)", 5.0, 12.0, 8.0, 0.5)
delta_theta_deg = st.sidebar.slider("Ângulo do Cone (Δθ em graus)", 15, 90, 45, 5)
n_frames = st.sidebar.slider("Quadros da Animação", 40, 120, 75, 5)

delta_theta = np.deg2rad(delta_theta_deg)
theta_1 = np.pi / 2 + delta_theta / 2
theta_2 = np.pi / 2 - delta_theta / 2


# ==========================================
# 4. FÍSICA: INTEGRAÇÃO DAS TRAJETÓRIAS (c = G = 1)
# ==========================================
def simular_observador_externo(r0, rs, frames):
    """
    Integra dr/dt = -(1 - rs/r) * sqrt(rs/r) usando RK4.
    O corpo se aproxima assintoticamente de r_s sem nunca cruzá-lo.
    """
    t_max = 35.0 * (rs / 2.0)
    dt = t_max / (frames * 10)
    r = r0
    t = 0.0
    r_hist, t_hist = [], []

    def dr_dt(r_val):
        if r_val <= rs + 1e-6:
            return 0.0
        return -(1.0 - rs / r_val) * np.sqrt(rs / r_val)

    for step in range(frames * 10):
        if step % 10 == 0:
            r_hist.append(r)
            t_hist.append(t)
        k1 = dr_dt(r)
        k2 = dr_dt(r + 0.5 * dt * k1)
        k3 = dr_dt(r + 0.5 * dt * k2)
        k4 = dr_dt(r + dt * k3)
        r = max(rs + 1e-4, r + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4))
        t += dt

    return np.array(t_hist), np.array(r_hist)


def simular_corpo_em_queda(r0, rs, frames):
    """
    Solução analítica exata em tempo próprio:
    r(tau) = (r0^(3/2) - (3/2) * sqrt(rs) * tau)^(2/3)
    """
    tau_max = (2.0 / (3.0 * np.sqrt(rs))) * (r0 ** 1.5)
    taus = np.linspace(0, tau_max * 0.999, frames)
    r_vals = np.maximum(0.0, (r0 ** 1.5 - 1.5 * np.sqrt(rs) * taus)) ** (2.0 / 3.0)
    return taus, r_vals, tau_max


# ==========================================
# 5. CABEÇALHO E BOTÃO DE ALTERNÂNCIA
# ==========================================
st.title("🌌 Percepção Relativística da Queda em um Buraco Negro")

col_btn, col_status = st.columns([1, 2])
with col_btn:
    label_btn = (
        "🔄 Alternar para: Visão do Corpo em Queda (τ)"
        if st.session_state.visao == "externo"
        else "🔄 Alternar para: Visão do Observador Externo (t)"
    )
    st.button(label_btn, on_click=alternar_visao)

with col_status:
    if st.session_state.visao == "externo":
        st.info(
            r"**Modo Atual: Observador Externo (tempo coordenado $t$)** — "
            r"Os corpos desaceleram, sofrem *redshift* e congelam no horizonte de eventos ($r \to r_s$)."
        )
    else:
        st.warning(
            r"**Modo Atual: Corpo em Queda Livre (tempo próprio $\tau$)** — "
            r"Os corpos cruzam o horizonte sem barreira e atingem a singularidade ($r = 0$) em tempo finito."
        )

# ==========================================
# 6. EQUAÇÕES DINÂMICAS POR PERSPECTIVA
# ==========================================
with st.container(border=True):
    if st.session_state.visao == "externo":
        st.subheader("📐 Equações — Visão do Observador Externo")
        st.latex(
            r"\frac{dr}{dt} = -\left(1 - \frac{r_s}{r}\right)\sqrt{\frac{r_s}{r}}"
            r"\qquad \Longrightarrow \qquad \lim_{r \to r_s^+} \frac{dr}{dt} = 0"
        )
        st.latex(
            r"L(r) = r\,\Delta\theta \qquad \Longrightarrow \qquad "
            r"\frac{dL}{dt} = \Delta\theta\,\frac{dr}{dt} \xrightarrow{r \to r_s^+} 0"
        )
        st.caption(
            "Conforme r se aproxima de r_s, o fator (1 - r_s/r) anula tanto a velocidade radial "
            "quanto a taxa de aproximação lateral entre os dois corpos."
        )
    else:
        st.subheader("📐 Equações — Visão do Corpo em Queda (Tempo Próprio)")
        st.latex(
            r"\frac{dr}{d\tau} = -\sqrt{\frac{r_s}{r}}"
            r"\qquad \Longrightarrow \qquad "
            r"r(\tau) = \left(r_0^{3/2} - \frac{3}{2}\sqrt{r_s}\,\tau\right)^{2/3}"
        )
        st.latex(
            r"\tau_{\text{fim}} = \frac{2}{3\sqrt{r_s}}\,r_0^{3/2} < \infty"
            r"\qquad \text{e} \qquad "
            r"L(\tau) = r(\tau)\,\Delta\theta \xrightarrow{\tau \to \tau_{\text{fim}}} 0"
        )
        st.caption(
            "O horizonte r_s não produz obstáculo local: o tempo próprio até a singularidade "
            "é finito e os dois corpos convergem totalmente até o fim da geodésica."
        )

# ==========================================
# 7. CONSTRUÇÃO DA ANIMAÇÃO DARK NEON (PLOTLY)
# ==========================================
if st.session_state.visao == "externo":
    tempos, raios = simular_observador_externo(r_0, r_s, n_frames)
    simbolo_t = "t"
else:
    tempos, raios, tau_max = simular_corpo_em_queda(r_0, r_s, n_frames)
    simbolo_t = "τ"

phi = np.linspace(0, 2 * np.pi, 200)
hx, hy = r_s * np.cos(phi), r_s * np.sin(phi)

cone_r = np.linspace(0, r_0 * 1.05, 50)
c1_x, c1_y = cone_r * np.cos(theta_1), cone_r * np.sin(theta_1)
c2_x, c2_y = cone_r * np.cos(theta_2), cone_r * np.sin(theta_2)


def cor_redshift(r_val, rs):
    """Muda a cor de ciano neon para vermelho escuro conforme r -> rs."""
    fator = np.clip((r_val - rs) / (r_0 - rs), 0.0, 1.0)
    r_c = int(255 * (1 - fator) + 0 * fator)
    g_c = int(30 * (1 - fator) + 243 * fator)
    b_c = int(40 * (1 - fator) + 255 * fator)
    alpha = 0.25 + 0.75 * np.sqrt(fator)
    return f"rgba({r_c}, {g_c}, {b_c}, {alpha:.2f})"


frames_plot = []
for i in range(len(raios)):
    r_atual = raios[i]
    t_atual = tempos[i]
    x1, y1 = r_atual * np.cos(theta_1), r_atual * np.sin(theta_1)
    x2, y2 = r_atual * np.cos(theta_2), r_atual * np.sin(theta_2)
    L_atual = r_atual * delta_theta

    cor_corpo = (
        cor_redshift(r_atual, r_s)
        if st.session_state.visao == "externo"
        else "#00ff9d"
    )

    frames_plot.append(
        go.Frame(
            data=[
                go.Scatter(
                    x=[x1, x2],
                    y=[y1, y2],
                    mode="markers",
                    marker=dict(
                        size=15,
                        color=cor_corpo,
                        line=dict(width=2, color="#ffffff"),
                    ),
                    name="Corpos em Queda",
                ),
                go.Scatter(
                    x=[x1, x2],
                    y=[y1, y2],
                    mode="lines",
                    line=dict(color="#ffea00", width=2, dash="dot"),
                    name="Distância Lateral L(r)",
                ),
            ],
            traces=[3, 4],
            layout=go.Layout(
                title_text=(
                    f"{simbolo_t} = {t_atual:.2f}  |  "
                    f"r = {r_atual:.2f}  |  "
                    f"Separação L = {L_atual:.2f}"
                )
            ),
            name=f"frame_{i}",
        )
    )

r_ini = raios[0]
x1_0, y1_0 = r_ini * np.cos(theta_1), r_ini * np.sin(theta_1)
x2_0, y2_0 = r_ini * np.cos(theta_2), r_ini * np.sin(theta_2)

fig = go.Figure(
    data=[
        # 0: Horizonte de Eventos
        go.Scatter(
            x=hx,
            y=hy,
            mode="lines",
            fill="toself",
            fillcolor="rgba(255, 0, 127, 0.12)",
            line=dict(color="#ff007f", width=3),
            name="Horizonte de Eventos (r_s)",
        ),
        # 1: Singularidade (ponto excluído)
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers",
            marker=dict(size=12, color="#050510", line=dict(color="#ff2a2a", width=3)),
            name="Singularidade (ponto excluído)",
        ),
        # 2: Cone de queda
        go.Scatter(
            x=np.concatenate([c1_x, [None], c2_x]),
            y=np.concatenate([c1_y, [None], c2_y]),
            mode="lines",
            line=dict(color="rgba(0, 243, 255, 0.35)", width=1.5, dash="dash"),
            name="Cone de Trajetórias",
        ),
        # 3: Corpos em queda (animado)
        go.Scatter(
            x=[x1_0, x2_0],
            y=[y1_0, y2_0],
            mode="markers",
            marker=dict(size=15, color="#00f3ff", line=dict(width=2, color="#ffffff")),
            name="Corpos em Queda",
        ),
        # 4: Linha de separação lateral (animado)
        go.Scatter(
            x=[x1_0, x2_0],
            y=[y1_0, y2_0],
            mode="lines",
            line=dict(color="#ffea00", width=2, dash="dot"),
            name="Distância Lateral L(r)",
        ),
    ],
    frames=frames_plot,
)

lim = r_0 * 1.15
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#050510",
    plot_bgcolor="#08081a",
    height=620,
    xaxis=dict(range=[-lim, lim], scaleanchor="y", showgrid=True, gridcolor="#141432"),
    yaxis=dict(range=[-lim * 0.4, lim], showgrid=True, gridcolor="#141432"),
    title=dict(
        text=f"{simbolo_t} = 0.00  |  r = {r_0:.2f}  |  Separação L = {r_0 * delta_theta:.2f}",
        font=dict(color="#00f3ff", size=18),
    ),
    legend=dict(bgcolor="rgba(10, 10, 30, 0.7)", bordercolor="#00f3ff", borderwidth=1),
    updatemenus=[
        dict(
            type="buttons",
            showactive=False,
            y=-0.12,
            x=0.5,
            xanchor="center",
            buttons=[
                dict(
                    label="▶ Iniciar Animação",
                    method="animate",
                    args=[
                        None,
                        dict(
                            frame=dict(duration=45, redraw=True),
                            fromcurrent=True,
                            transition=dict(duration=0),
                        ),
                    ],
                ),
                dict(
                    label="⏸ Pausar",
                    method="animate",
                    args=[
                        [None],
                        dict(
                            frame=dict(duration=0, redraw=False),
                            mode="immediate",
                            transition=dict(duration=0),
                        ),
                    ],
                ),
            ],
        )
    ],
)

st.plotly_chart(fig, width="stretch")
