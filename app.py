
import math
import itertools
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.linear_model import LinearRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go

st.set_page_config(page_title="RGB HSV Gray + Linear + PLS", layout="wide")
st.title("App RGB/HSV/Gray: Regressão Linear e PLS")
st.caption("Use imagens já recortadas da ROI. O x pode ser número de gotas, concentração ou estágio.")

def rgb_to_hsv_array(rgb):
    arr = rgb.astype(float) / 255.0
    r, g, b = arr[...,0], arr[...,1], arr[...,2]
    maxc = np.max(arr, axis=-1)
    minc = np.min(arr, axis=-1)
    delta = maxc - minc
    h = np.zeros_like(maxc)
    mask = delta != 0
    rmax = (maxc == r) & mask
    gmax = (maxc == g) & mask
    bmax = (maxc == b) & mask
    h[rmax] = (60*((g[rmax]-b[rmax])/delta[rmax]) + 360) % 360
    h[gmax] = 60*((b[gmax]-r[gmax])/delta[gmax]) + 120
    h[bmax] = 60*((r[bmax]-g[bmax])/delta[bmax]) + 240
    s = np.zeros_like(maxc)
    nz = maxc != 0
    s[nz] = delta[nz] / maxc[nz]
    return h, s*100, maxc*100

def extract_features(file):
    img = Image.open(file).convert("RGB")
    arr = np.array(img).astype(float)
    R = arr[...,0].mean()
    G = arr[...,1].mean()
    B = arr[...,2].mean()
    H_arr, S_arr, V_arr = rgb_to_hsv_array(arr)
    Gray_arr = 0.299*arr[...,0] + 0.587*arr[...,1] + 0.114*arr[...,2]
    return {
        "R": R, "G": G, "B": B,
        "H": np.nanmean(H_arr),
        "S": np.nanmean(S_arr),
        "V": np.nanmean(V_arr),
        "Gray": Gray_arr.mean(),
        "Pixels": arr.shape[0]*arr.shape[1]
    }

def lin_fit(x, y):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    lr = LinearRegression().fit(x.reshape(-1,1), y)
    yp = lr.predict(x.reshape(-1,1))
    r2 = r2_score(y, yp)
    r = np.corrcoef(x, y)[0,1] if np.std(x) > 0 and np.std(y) > 0 else np.nan
    return lr.coef_[0], lr.intercept_, r, r2, yp

def rmse(y, yp):
    return math.sqrt(mean_squared_error(y, yp))

def train_pls_metrics(X, y, ncomp):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pls = PLSRegression(n_components=ncomp)
    pls.fit(Xs, y)
    ycal = pls.predict(Xs).ravel()
    ycv = cross_val_predict(pls, Xs, y, cv=LeaveOneOut()).ravel()
    return {
        "model": pls,
        "scaler": scaler,
        "ycal": ycal,
        "ycv": ycv,
        "r2cal": r2_score(y, ycal),
        "rmsec": rmse(y, ycal),
        "r2cv": r2_score(y, ycv),
        "rmsecv": rmse(y, ycv)
    }

def combo_name(canais):
    return "+".join(canais)

def generate_pls_combos():
    basic = ["R","G","B","H","S","V","Gray"]
    combos = []
    for ch in basic:
        combos.append([ch])
    combos += [
        ["R","G","B"],
        ["H","S","V"],
        ["R","G","B","Gray"],
        ["H","S","V","Gray"],
        ["R","G","B","H","S","V"],
        ["R","G","B","H","S","V","Gray"]
    ]
    for pair in itertools.combinations(basic, 2):
        combos.append(list(pair))
    seen = set()
    unique = []
    for c in combos:
        key = tuple(c)
        if key not in seen:
            unique.append(c)
            seen.add(key)
    return unique

if "cal" not in st.session_state:
    st.session_state.cal = None
if "reg" not in st.session_state:
    st.session_state.reg = None
if "best" not in st.session_state:
    st.session_state.best = None
if "test" not in st.session_state:
    st.session_state.test = None
if "pls_manual" not in st.session_state:
    st.session_state.pls_manual = None
if "pls_auto" not in st.session_state:
    st.session_state.pls_auto = None
if "pls_auto_model" not in st.session_state:
    st.session_state.pls_auto_model = None
if "pred_manual" not in st.session_state:
    st.session_state.pred_manual = None
if "pred_auto" not in st.session_state:
    st.session_state.pred_auto = None

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Calibração", "2. Regressão linear", "3. Novas amostras", "4. PLS", "5. Exportação"
])

with tab1:
    st.header("1. Calibração: imagens cortadas + x")
    c1, c2, c3 = st.columns(3)
    nome = c1.text_input("Nome")
    sala = c2.text_input("Sala")
    turno = c3.selectbox("Turno", ["", "Matutino", "Vespertino", "Noturno"])
    files = st.file_uploader("Imagens de calibração em ordem", type=["png","jpg","jpeg"], accept_multiple_files=True)
    if files:
        x_default = ",".join(str(i) for i in range(len(files)))
        x_text = st.text_input("Valores de x na mesma ordem", x_default)
        if st.button("Executar etapa 1: extrair canais"):
            xs = [float(v.strip().replace(",", ".")) for v in x_text.replace(";", ",").split(",") if v.strip()]
            if len(xs) != len(files):
                st.error("A quantidade de valores x deve ser igual à quantidade de imagens.")
            else:
                rows = []
                for i, f in enumerate(files):
                    row = {"Nome": nome, "Sala": sala, "Turno": turno, "Amostra": f.name, "x": xs[i]}
                    row.update(extract_features(f))
                    rows.append(row)
                st.session_state.cal = pd.DataFrame(rows)
                st.success("Canais extraídos.")
    if st.session_state.cal is not None:
        st.dataframe(st.session_state.cal, use_container_width=True)

with tab2:
    st.header("2. Regressão linear por canal")
    if st.session_state.cal is None:
        st.warning("Execute a etapa 1 primeiro.")
    else:
        if st.button("Executar etapa 2: calcular r e R²"):
            df = st.session_state.cal
            rows = []
            for ch in ["R","G","B","H","S","V","Gray"]:
                a,b,r,r2,yp = lin_fit(df["x"], df[ch])
                rows.append({"Canal": ch, "Equação": f"{ch} = {a:.4f}x + {b:.4f}", "a": a, "b": b, "r": r, "R2": r2})
            reg = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
            st.session_state.reg = reg
            st.session_state.best = reg.loc[0, "Canal"]
            st.success(f"Melhor canal: {st.session_state.best}")
        if st.session_state.reg is not None:
            st.dataframe(st.session_state.reg, use_container_width=True)
            best_row = st.session_state.reg.iloc[0]
            best = best_row["Canal"]
            st.write(f"**Melhor canal:** {best}")
            st.write(f"**Equação:** {best_row['Equação']}")
            st.write(f"**r = {best_row['r']:.4f} | R² = {best_row['R2']:.4f}**")
            df = st.session_state.cal
            xline = np.linspace(df["x"].min(), df["x"].max(), 100)
            yline = best_row["a"]*xline + best_row["b"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["x"], y=df[best], mode="markers+text", text=df["Amostra"], textposition="top center", name="Dados"))
            fig.add_trace(go.Scatter(x=xline, y=yline, mode="lines", name="Reta"))
            fig.update_layout(template="plotly_white", title=f"Canal {best}", xaxis_title="x", yaxis_title=best)
            st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.header("3. Testar novas amostras no melhor canal")
    if st.session_state.reg is None:
        st.warning("Execute a regressão linear primeiro.")
    else:
        files2 = st.file_uploader("Imagens novas cortadas", type=["png","jpg","jpeg"], accept_multiple_files=True, key="new")
        x_real_text = st.text_input("Opcional: x real das novas amostras", "")
        if files2 and st.button("Executar etapa 3: prever x pelo melhor canal"):
            best_row = st.session_state.reg.iloc[0]
            best = best_row["Canal"]
            a, b = best_row["a"], best_row["b"]
            xreais = None
            if x_real_text.strip():
                xreais = [float(v.strip().replace(",", ".")) for v in x_real_text.replace(";", ",").split(",") if v.strip()]
                if len(xreais) != len(files2):
                    st.error("Quantidade de x real diferente da quantidade de imagens.")
                    xreais = None
            rows = []
            for i, f in enumerate(files2):
                feat = extract_features(f)
                x_pred = (feat[best] - b)/a if a != 0 else np.nan
                row = {"Amostra": f.name, "Melhor_canal": best, "Valor_canal": feat[best], "x_previsto_linear": x_pred}
                if xreais is not None:
                    row["x_real"] = xreais[i]
                    row["erro_abs"] = abs(xreais[i] - x_pred)
                    row["erro_rel_%"] = abs(xreais[i] - x_pred)/abs(xreais[i])*100 if xreais[i] != 0 else np.nan
                row.update(feat)
                rows.append(row)
            st.session_state.test = pd.DataFrame(rows)
        if st.session_state.test is not None:
            st.dataframe(st.session_state.test, use_container_width=True)

with tab4:
    st.header("4. PLS com RGB/HSV/Gray")
    if st.session_state.cal is None:
        st.warning("Execute a etapa 1 primeiro.")
    else:
        st.subheader("4A. PLS manual")
        canais = st.multiselect("Canais do PLS manual", ["R","G","B","H","S","V","Gray"], default=["R","G","B","H","S","V","Gray"])
        maxcomp = max(1, min(len(canais), len(st.session_state.cal)-1))
        ncomp = st.slider("Componentes latentes do PLS manual", 1, maxcomp, min(2, maxcomp))

        if st.button("Treinar PLS manual"):
            df = st.session_state.cal
            X = df[canais].values
            y = df["x"].values.astype(float)
            p = train_pls_metrics(X, y, ncomp)
            st.session_state.pls_manual = {"canais": canais, "ncomp": ncomp, **p}
            st.success("PLS manual treinado.")

        if st.session_state.pls_manual is not None:
            p = st.session_state.pls_manual
            st.info(f"Modelo manual ativo: canais = {', '.join(p['canais'])}; LV = {p['ncomp']}")
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("R² calibração manual", f"{p['r2cal']:.4f}")
            c2.metric("RMSEC manual", f"{p['rmsec']:.4f}")
            c3.metric("R² CV manual", f"{p['r2cv']:.4f}")
            c4.metric("RMSECV manual", f"{p['rmsecv']:.4f}")

            df = st.session_state.cal
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["x"], y=p["ycal"], mode="markers+text", text=df["Amostra"], name="Calibração manual"))
            mn, mx = df["x"].min(), df["x"].max()
            fig.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], mode="lines", name="Ideal"))
            fig.update_layout(template="plotly_white", title="PLS manual: x real vs x previsto", xaxis_title="x real", yaxis_title="x previsto")
            st.plotly_chart(fig, use_container_width=True)

            if st.session_state.test is not None and st.button("Testar novas amostras no PLS MANUAL"):
                newdf = st.session_state.test
                Xnew = newdf[p["canais"]].values
                pred = p["model"].predict(p["scaler"].transform(Xnew)).ravel()
                out = pd.DataFrame({"Amostra": newdf["Amostra"], "x_previsto_PLS_manual": pred})
                if "x_real" in newdf.columns:
                    out["x_real"] = newdf["x_real"]
                    out["erro_abs_manual"] = abs(out["x_real"] - out["x_previsto_PLS_manual"])
                    out["erro_rel_manual_%"] = np.where(out["x_real"] != 0, out["erro_abs_manual"]/abs(out["x_real"])*100, np.nan)
                    if len(out) >= 2:
                        st.metric("R² teste externo manual", f"{r2_score(out['x_real'], out['x_previsto_PLS_manual']):.4f}")
                    st.metric("RMSEP manual", f"{rmse(out['x_real'], out['x_previsto_PLS_manual']):.4f}")
                st.session_state.pred_manual = out
                st.subheader("Previsão com PLS manual")
                st.dataframe(out, use_container_width=True)

        st.divider()
        st.subheader("4B. Teste automático de PLS")
        st.caption("O app testa canais individuais, pares de canais, RGB, HSV, RGB+HSV, RGB+HSV+Gray e escolhe o melhor por R²CV ou RMSECV.")

        max_lv_auto = st.slider(
            "Máximo de componentes latentes para o teste automático",
            1,
            max(1, min(7, len(st.session_state.cal)-1)),
            min(3, max(1, min(7, len(st.session_state.cal)-1)))
        )
        criterio = st.selectbox("Critério de escolha automática", ["Maior R²CV", "Menor RMSECV"])

        if st.button("Testar todos os modelos PLS automaticamente"):
            df = st.session_state.cal
            y = df["x"].values.astype(float)
            rows = []
            for canais_combo in generate_pls_combos():
                if len(canais_combo) > len(df) - 1:
                    continue
                X = df[canais_combo].values
                lv_max = min(max_lv_auto, len(canais_combo), len(df)-1)
                for lv in range(1, lv_max + 1):
                    try:
                        p = train_pls_metrics(X, y, lv)
                        rows.append({
                            "Modelo": combo_name(canais_combo),
                            "Canais": ", ".join(canais_combo),
                            "N_canais": len(canais_combo),
                            "LV": lv,
                            "R2_cal": p["r2cal"],
                            "RMSEC": p["rmsec"],
                            "R2_CV": p["r2cv"],
                            "RMSECV": p["rmsecv"]
                        })
                    except Exception:
                        pass
            auto_df = pd.DataFrame(rows)
            if auto_df.empty:
                st.error("Nenhum modelo PLS foi calculado.")
            else:
                if criterio == "Maior R²CV":
                    auto_df = auto_df.sort_values(["R2_CV", "RMSECV"], ascending=[False, True]).reset_index(drop=True)
                else:
                    auto_df = auto_df.sort_values(["RMSECV", "R2_CV"], ascending=[True, False]).reset_index(drop=True)
                st.session_state.pls_auto = {"tabela": auto_df}

                best_auto = auto_df.iloc[0]
                canais_best = [c.strip() for c in best_auto["Canais"].split(",")]
                Xbest = df[canais_best].values
                pbest = train_pls_metrics(Xbest, y, int(best_auto["LV"]))
                st.session_state.pls_auto_model = {
                    "canais": canais_best,
                    "ncomp": int(best_auto["LV"]),
                    "modelo_nome": best_auto["Modelo"],
                    **pbest
                }
                st.success("Teste automático concluído. O melhor modelo automático foi carregado para previsão.")

        if st.session_state.pls_auto is not None:
            auto_df = st.session_state.pls_auto["tabela"]
            st.subheader("Ranking automático de modelos PLS")
            st.dataframe(auto_df, use_container_width=True)

        if st.session_state.pls_auto_model is not None:
            pauto = st.session_state.pls_auto_model
            st.info(f"Melhor modelo automático ativo: {pauto['modelo_nome']}; canais = {', '.join(pauto['canais'])}; LV = {pauto['ncomp']}")
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("R² calibração automático", f"{pauto['r2cal']:.4f}")
            c2.metric("RMSEC automático", f"{pauto['rmsec']:.4f}")
            c3.metric("R² CV automático", f"{pauto['r2cv']:.4f}")
            c4.metric("RMSECV automático", f"{pauto['rmsecv']:.4f}")

            if st.session_state.test is not None and st.button("Testar novas amostras no MELHOR PLS AUTOMÁTICO"):
                newdf = st.session_state.test
                Xnew = newdf[pauto["canais"]].values
                pred = pauto["model"].predict(pauto["scaler"].transform(Xnew)).ravel()
                out = pd.DataFrame({"Amostra": newdf["Amostra"], "x_previsto_PLS_automatico": pred})
                if "x_real" in newdf.columns:
                    out["x_real"] = newdf["x_real"]
                    out["erro_abs_automatico"] = abs(out["x_real"] - out["x_previsto_PLS_automatico"])
                    out["erro_rel_automatico_%"] = np.where(out["x_real"] != 0, out["erro_abs_automatico"]/abs(out["x_real"])*100, np.nan)
                    if len(out) >= 2:
                        st.metric("R² teste externo automático", f"{r2_score(out['x_real'], out['x_previsto_PLS_automatico']):.4f}")
                    st.metric("RMSEP automático", f"{rmse(out['x_real'], out['x_previsto_PLS_automatico']):.4f}")
                st.session_state.pred_auto = out
                st.subheader("Previsão com melhor PLS automático")
                st.dataframe(out, use_container_width=True)

with tab5:
    st.header("5. Exportar")
    if st.session_state.cal is not None:
        st.download_button("Baixar calibração CSV", st.session_state.cal.to_csv(index=False).encode("utf-8"), "calibracao.csv", "text/csv")
    if st.session_state.reg is not None:
        st.download_button("Baixar regressões CSV", st.session_state.reg.to_csv(index=False).encode("utf-8"), "regressoes.csv", "text/csv")
    if st.session_state.test is not None:
        st.download_button("Baixar novas amostras CSV", st.session_state.test.to_csv(index=False).encode("utf-8"), "novas_amostras.csv", "text/csv")
    if st.session_state.pls_auto is not None:
        st.download_button("Baixar ranking PLS automático CSV", st.session_state.pls_auto["tabela"].to_csv(index=False).encode("utf-8"), "ranking_pls_automatico.csv", "text/csv")
    if st.session_state.pred_manual is not None:
        st.download_button("Baixar previsão PLS manual CSV", st.session_state.pred_manual.to_csv(index=False).encode("utf-8"), "previsao_pls_manual.csv", "text/csv")
    if st.session_state.pred_auto is not None:
        st.download_button("Baixar previsão PLS automático CSV", st.session_state.pred_auto.to_csv(index=False).encode("utf-8"), "previsao_pls_automatico.csv", "text/csv")
