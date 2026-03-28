"""
EDA — AI & Data Science Job Market Dataset (2020–2026)
Autor: Huri Emmanuel Ordaz Carmona
"""

import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

# ── Configuración visual ──────────────────────────────────────────────────────
PALETTE  = "muted"
C1, C2, C3, C4, C5 = "#6A9FB5", "#E07070", "#8DBB8D", "#C9A090", "#B8A0C8"
BG       = "#F8F8F8"
OUTPUT   = os.path.join(os.path.dirname(__file__), "graficas")
os.makedirs(OUTPUT, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor":   BG,
    "axes.facecolor":     BG,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.titlesize":     14,
    "axes.titleweight":   "bold",
    "font.family":        "sans-serif",
})

SEP = "=" * 60


# ── 1. Carga de datos ─────────────────────────────────────────────────────────
print(f"\n{SEP}\n[1] Descargando dataset...\n{SEP}")
path = kagglehub.dataset_download(
    "shree0910/ai-and-data-science-job-market-dataset-20202026"
)
csv_path = os.path.join(path, "AI Job Market Dataset.csv")
df = pd.read_csv(csv_path)
print(f"  Filas    : {df.shape[0]:,}")
print(f"  Columnas : {df.shape[1]}")
print(f"  Columnas : {list(df.columns)}")


# ── 2. Inspección general ─────────────────────────────────────────────────────
print(f"\n{SEP}\n[2] Inspección general\n{SEP}")
print(f"\nTipos:\n{df.dtypes}")
print(f"\nNulos:\n{df.isnull().sum()}")
print(f"\nDuplicados: {df.duplicated().sum()}")
print(f"\nEstadísticas:\n{df.describe().round(2).T}")

# Valores únicos por columnas categóricas
cats = ["job_title","company_size","company_industry","country",
        "remote_type","experience_level","education_level","hiring_urgency"]
print("\nValores únicos por columna categórica:")
for c in cats:
    vals = df[c].unique()
    print(f"  {c:22} ({len(vals):3d} únicos): {list(vals)[:8]}")


# ── 3. Salarios — análisis profundo ──────────────────────────────────────────
print(f"\n{SEP}\n[3] Análisis de salarios\n{SEP}")

sal = df["salary"]
print(f"  Media    : ${sal.mean():,.0f}")
print(f"  Mediana  : ${sal.median():,.0f}")
print(f"  Mínimo   : ${sal.min():,.0f}")
print(f"  Máximo   : ${sal.max():,.0f}")
print(f"  Std      : ${sal.std():,.0f}")
print(f"\nPercentiles:")
for p in [10, 25, 50, 75, 90, 95, 99]:
    print(f"  P{p:3d}: ${sal.quantile(p/100):,.0f}")

# Salario por experiencia
print("\nSalario medio por experiencia:")
print(df.groupby("experience_level")["salary"].mean().sort_values(ascending=False).apply(lambda x: f"${x:,.0f}"))

# Salario por industria
print("\nTop 10 industrias mejor pagadas:")
print(df.groupby("company_industry")["salary"].mean()
      .sort_values(ascending=False).head(10).apply(lambda x: f"${x:,.0f}"))

# Salario por tamaño empresa
print("\nSalario medio por tamaño de empresa:")
print(df.groupby("company_size")["salary"].mean().sort_values(ascending=False).apply(lambda x: f"${x:,.0f}"))

# Figura salarios
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Análisis Profundo de Salarios", fontsize=16, fontweight="bold")

# Histograma con KDE
axes[0,0].hist(sal, bins=45, color=C1, edgecolor="white", alpha=0.85, density=True)
sal.plot.kde(ax=axes[0,0], color=C2, linewidth=2)
axes[0,0].set_title("Distribución de Salarios (con KDE)")
axes[0,0].set_xlabel("Salario (USD)")
axes[0,0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}k"))

# Boxplot por experiencia
order_exp = [e for e in ["Entry","Mid","Senior","Executive"] if e in df["experience_level"].unique()]
sns.boxplot(data=df[df["experience_level"].isin(order_exp)],
            x="experience_level", y="salary", order=order_exp,
            palette=[C1,C2,C3,C4], ax=axes[0,1])
axes[0,1].set_title("Salario por Nivel de Experiencia")
axes[0,1].set_xlabel("Nivel")
axes[0,1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}k"))

# Salario por tamaño empresa
sz_order = df.groupby("company_size")["salary"].median().sort_values(ascending=False).index
sns.boxplot(data=df, x="company_size", y="salary", order=sz_order,
            palette=PALETTE, ax=axes[1,0])
axes[1,0].set_title("Salario por Tamaño de Empresa")
axes[1,0].set_xlabel("Tamaño")
axes[1,0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}k"))

# Top 10 industrias
top_ind = df.groupby("company_industry")["salary"].mean().sort_values(ascending=False).head(10)
bars = axes[1,1].barh(top_ind.index[::-1], top_ind.values[::-1], color=C1, edgecolor="white")
axes[1,1].bar_label(bars, fmt=lambda x: f"${x/1000:.0f}k", padding=3, fontsize=9)
axes[1,1].set_title("Top 10 Industrias por Salario Medio")
axes[1,1].set_xlabel("Salario medio (USD)")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "01_salarios.png"), dpi=150)
plt.close()
print("\n  Guardada: 01_salarios.png")


# ── 4. Roles — análisis profundo ──────────────────────────────────────────────
print(f"\n{SEP}\n[4] Roles más demandados\n{SEP}")

top_roles = df["job_title"].value_counts().head(12)
print(f"\nTop 12 roles:\n{top_roles.to_string()}")

# Salario medio por rol (top 12)
sal_rol = (df[df["job_title"].isin(top_roles.index)]
           .groupby("job_title")["salary"].mean()
           .sort_values(ascending=False))
print(f"\nSalario medio por rol:\n{sal_rol.apply(lambda x: f'${x:,.0f}').to_string()}")

# Distribución de experiencia dentro de top roles
print("\nDistribución de experiencia en top 5 roles:")
top5 = top_roles.head(5).index
print(df[df["job_title"].isin(top5)]
      .groupby(["job_title","experience_level"])
      .size().unstack(fill_value=0))

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Análisis de Roles", fontsize=16, fontweight="bold")

# Demanda
bars = axes[0].barh(top_roles.index[::-1], top_roles.values[::-1], color=C1, edgecolor="white")
axes[0].bar_label(bars, padding=3, fontsize=9)
axes[0].set_title("Top 12 Roles por Número de Ofertas")
axes[0].set_xlabel("Número de ofertas")

# Salario por rol
sal_plot = sal_rol.head(12).sort_values()
colors_r = [C2 if v == sal_plot.max() else C1 for v in sal_plot.values]
bars2 = axes[1].barh(sal_plot.index, sal_plot.values, color=colors_r, edgecolor="white")
axes[1].bar_label(bars2, fmt=lambda x: f"${x/1000:.0f}k", padding=3, fontsize=9)
axes[1].set_title("Salario Medio por Rol (Top 12)")
axes[1].set_xlabel("Salario medio (USD)")
axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}k"))

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "02_roles.png"), dpi=150)
plt.close()
print("  Guardada: 02_roles.png")


# ── 5. Skills — análisis profundo ────────────────────────────────────────────
print(f"\n{SEP}\n[5] Demanda de habilidades\n{SEP}")

skills_map = {
    "skills_python": "Python",
    "skills_sql": "SQL",
    "skills_ml": "ML",
    "skills_deep_learning": "Deep Learning",
    "skills_cloud": "Cloud"
}
skills_cols = list(skills_map.keys())
skills_labels = list(skills_map.values())

skills_pct = {v: df[k].mean()*100 for k,v in skills_map.items()}
print("Porcentaje de ofertas que requieren cada skill:")
for s, p in sorted(skills_pct.items(), key=lambda x: -x[1]):
    print(f"  {s:15}: {p:.1f}%")

# Combinaciones de skills
print("\nCombinaciones de skills más comunes:")
df["skill_combo"] = df[skills_cols].astype(str).agg("-".join, axis=1)
print(df["skill_combo"].value_counts().head(10).to_string())

# Salario por skill
print("\nSalario medio según poseer cada skill:")
for col, label in skills_map.items():
    m_yes = df[df[col]==1]["salary"].mean()
    m_no  = df[df[col]==0]["salary"].mean()
    print(f"  {label:15}: con skill ${m_yes:,.0f} | sin skill ${m_no:,.0f} | dif ${m_yes-m_no:+,.0f}")

# Tendencia de skills por año
print("\nDemanda de skills por año:")
skill_year = df.groupby("job_posting_year")[skills_cols].mean().mul(100).round(1)
print(skill_year.rename(columns=skills_map).to_string())

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Análisis Profundo de Habilidades Técnicas", fontsize=16, fontweight="bold")

# Barras % demanda
colors_s = [C1, C2, C3, C4, C5]
bars = axes[0].bar(skills_labels, list(skills_pct.values()), color=colors_s, edgecolor="white", width=0.55)
axes[0].bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10)
axes[0].set_title("% de Ofertas por Skill")
axes[0].set_ylabel("% de ofertas")
axes[0].set_ylim(0, max(skills_pct.values()) * 1.2)

# Salario con/sin skill
sal_diff = {}
for col, label in skills_map.items():
    sal_diff[label] = {
        "Con skill":  df[df[col]==1]["salary"].mean(),
        "Sin skill":  df[df[col]==0]["salary"].mean()
    }
sal_df = pd.DataFrame(sal_diff).T
x = np.arange(len(sal_df))
w = 0.35
axes[1].bar(x - w/2, sal_df["Con skill"]/1000, w, label="Con skill", color=C1, edgecolor="white")
axes[1].bar(x + w/2, sal_df["Sin skill"]/1000,  w, label="Sin skill",  color=C2, edgecolor="white", alpha=0.7)
axes[1].set_xticks(x)
axes[1].set_xticklabels(sal_df.index, rotation=20, ha="right")
axes[1].set_title("Salario: con vs sin cada Skill")
axes[1].set_ylabel("Salario medio (USD miles)")
axes[1].legend()

# Tendencia de skills por año
for i, (col, label) in enumerate(skills_map.items()):
    axes[2].plot(skill_year.index, skill_year[col],
                 marker="o", color=colors_s[i], label=label, linewidth=2)
axes[2].set_title("Tendencia de Skills por Año")
axes[2].set_xlabel("Año")
axes[2].set_ylabel("% de ofertas que la requieren")
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "03_habilidades.png"), dpi=150)
plt.close()
print("\n  Guardada: 03_habilidades.png")


# ── 6. Tendencia anual — profundo ─────────────────────────────────────────────
print(f"\n{SEP}\n[6] Tendencias anuales\n{SEP}")

anual = df.groupby("job_posting_year").agg(
    ofertas=("job_id","count"),
    salario_medio=("salary","mean"),
    salario_mediana=("salary","median"),
    anos_exp_medio=("years_experience","mean"),
    job_openings_total=("job_openings","sum")
).reset_index()
print(anual.round(2).to_string(index=False))

# Crecimiento anual
anual["crec_ofertas"] = anual["ofertas"].pct_change() * 100
anual["crec_salario"] = anual["salario_medio"].pct_change() * 100
print("\nCrecimiento anual (%):")
print(anual[["job_posting_year","crec_ofertas","crec_salario"]].dropna().round(2).to_string(index=False))

# Roles por año
print("\nTop rol por año:")
for yr in sorted(df["job_posting_year"].unique()):
    top = df[df["job_posting_year"]==yr]["job_title"].value_counts().idxmax()
    cnt = df[df["job_posting_year"]==yr]["job_title"].value_counts().max()
    print(f"  {yr}: {top} ({cnt})")

fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle("Evolución Anual del Mercado (2020–2026)", fontsize=16, fontweight="bold")

# Ofertas por año
axes[0,0].plot(anual["job_posting_year"], anual["ofertas"], color=C1, marker="o", linewidth=2.5)
axes[0,0].fill_between(anual["job_posting_year"], anual["ofertas"], alpha=0.15, color=C1)
axes[0,0].bar_label(axes[0,0].bar(anual["job_posting_year"], anual["ofertas"],
                                   color="none", edgecolor="none"),
                    labels=anual["ofertas"].astype(int), padding=2, fontsize=8)
axes[0,0].set_title("Número de Ofertas por Año")
axes[0,0].set_xlabel("Año")
axes[0,0].set_ylabel("Ofertas")

# Salario medio + mediana
axes[0,1].plot(anual["job_posting_year"], anual["salario_medio"]/1000,
               color=C2, marker="s", linewidth=2.5, label="Media")
axes[0,1].plot(anual["job_posting_year"], anual["salario_mediana"]/1000,
               color=C3, marker="^", linewidth=2.5, linestyle="--", label="Mediana")
axes[0,1].set_title("Salario Medio y Mediano por Año")
axes[0,1].set_xlabel("Año")
axes[0,1].set_ylabel("Salario (USD miles)")
axes[0,1].legend()

# Crecimiento %
crec = anual.dropna()
colors_crec = [C3 if v >= 0 else C2 for v in crec["crec_ofertas"]]
axes[1,0].bar(crec["job_posting_year"], crec["crec_ofertas"], color=colors_crec, edgecolor="white")
axes[1,0].axhline(0, color="#888", linewidth=0.8, linestyle="--")
axes[1,0].set_title("Crecimiento Anual de Ofertas (%)")
axes[1,0].set_xlabel("Año")
axes[1,0].set_ylabel("% crecimiento")

# Años de experiencia requeridos
axes[1,1].plot(anual["job_posting_year"], anual["anos_exp_medio"],
               color=C4, marker="D", linewidth=2.5)
axes[1,1].set_title("Años de Experiencia Requeridos (Promedio)")
axes[1,1].set_xlabel("Año")
axes[1,1].set_ylabel("Años de experiencia")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "04_tendencia_anual.png"), dpi=150)
plt.close()
print("\n  Guardada: 04_tendencia_anual.png")


# ── 7. Países y modalidad remota — profundo ───────────────────────────────────
print(f"\n{SEP}\n[7] Países y modalidad de trabajo\n{SEP}")

print("Top 15 países por número de ofertas:")
print(df["country"].value_counts().head(15).to_string())

print("\nSalario medio por país (top 10):")
print(df.groupby("country")["salary"].mean()
      .sort_values(ascending=False).head(10)
      .apply(lambda x: f"${x:,.0f}").to_string())

print("\nDistribución de modalidad remota:")
print(df["remote_type"].value_counts().to_string())
print("\nSalario por modalidad:")
print(df.groupby("remote_type")["salary"].mean()
      .sort_values(ascending=False).apply(lambda x: f"${x:,.0f}").to_string())

print("\nModalidad remota por año:")
print(df.groupby(["job_posting_year","remote_type"]).size()
      .unstack(fill_value=0).to_string())

fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle("Geografía y Modalidad de Trabajo", fontsize=16, fontweight="bold")

# Top 15 países
top_paises = df["country"].value_counts().head(15).sort_values()
axes[0,0].barh(top_paises.index, top_paises.values, color=C1, edgecolor="white")
axes[0,0].bar_label(axes[0,0].containers[0], padding=3, fontsize=8)
axes[0,0].set_title("Top 15 Países con más Ofertas")
axes[0,0].set_xlabel("Número de ofertas")

# Salario por país (top 10)
sal_pais = df.groupby("country")["salary"].mean().sort_values(ascending=False).head(10)
colors_p = [C2 if i == 0 else C1 for i in range(len(sal_pais))]
bars = axes[0,1].barh(sal_pais.index[::-1], sal_pais.values[::-1], color=colors_p[::-1], edgecolor="white")
axes[0,1].bar_label(bars, fmt=lambda x: f"${x/1000:.0f}k", padding=3, fontsize=9)
axes[0,1].set_title("Top 10 Países por Salario Medio")
axes[0,1].set_xlabel("Salario medio (USD)")

# Pastel modalidad
remote_c = df["remote_type"].value_counts()
wedges, texts, autotexts = axes[1,0].pie(
    remote_c.values, labels=remote_c.index,
    autopct="%1.1f%%", colors=[C1,C2,C3,C4][:len(remote_c)],
    startangle=90, pctdistance=0.82
)
[t.set_fontsize(10) for t in autotexts]
axes[1,0].set_title("Distribución de Modalidad de Trabajo")

# Evolución de modalidad remota por año
remote_yr = df.groupby(["job_posting_year","remote_type"]).size().unstack(fill_value=0)
colors_remote = [C1, C2, C3, C4, C5]
for i, col in enumerate(remote_yr.columns):
    axes[1,1].plot(remote_yr.index, remote_yr[col],
                   marker="o", label=col, color=colors_remote[i], linewidth=2)
axes[1,1].set_title("Evolución de Modalidad Remota por Año")
axes[1,1].set_xlabel("Año")
axes[1,1].set_ylabel("Número de ofertas")
axes[1,1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "05_paises_remote.png"), dpi=150)
plt.close()
print("\n  Guardada: 05_paises_remote.png")


# ── 8. Educación y urgencia de contratación ───────────────────────────────────
print(f"\n{SEP}\n[8] Educación y urgencia de contratación\n{SEP}")

print("Distribución de nivel educativo:")
print(df["education_level"].value_counts().to_string())
print("\nSalario medio por educación:")
print(df.groupby("education_level")["salary"].mean()
      .sort_values(ascending=False).apply(lambda x: f"${x:,.0f}").to_string())

print("\nDistribución de urgencia de contratación:")
print(df["hiring_urgency"].value_counts().to_string())
print("\nSalario por urgencia:")
print(df.groupby("hiring_urgency")["salary"].mean()
      .sort_values(ascending=False).apply(lambda x: f"${x:,.0f}").to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Educación y Urgencia de Contratación", fontsize=15, fontweight="bold")

# Salario por educación
edu_sal = df.groupby("education_level")["salary"].mean().sort_values(ascending=False)
bars = axes[0].bar(edu_sal.index, edu_sal.values/1000, color=[C1,C2,C3,C4][:len(edu_sal)], edgecolor="white")
axes[0].bar_label(bars, fmt=lambda x: f"${x:.0f}k", padding=3, fontsize=10)
axes[0].set_title("Salario Medio por Nivel Educativo")
axes[0].set_ylabel("Salario medio (USD miles)")
axes[0].tick_params(axis="x", rotation=15)

# Urgencia
urg_c = df["hiring_urgency"].value_counts()
axes[1].bar(urg_c.index, urg_c.values, color=[C1,C2,C3][:len(urg_c)], edgecolor="white")
axes[1].bar_label(axes[1].containers[0], padding=3, fontsize=10)
axes[1].set_title("Distribución de Urgencia de Contratación")
axes[1].set_ylabel("Número de ofertas")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "06_educacion_urgencia.png"), dpi=150)
plt.close()
print("\n  Guardada: 06_educacion_urgencia.png")


# ── 9. Correlaciones y heatmap ────────────────────────────────────────────────
print(f"\n{SEP}\n[9] Correlaciones\n{SEP}")

num_cols = ["salary","years_experience","job_openings"] + skills_cols
corr = df[num_cols].corr().round(3)
print(corr.rename(columns=skills_map, index=skills_map).to_string())

fig, ax = plt.subplots(figsize=(10, 8))
labels_corr = ["Salario","Años Exp.","Vacantes","Python","SQL","ML","Deep Learning","Cloud"]
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            xticklabels=labels_corr, yticklabels=labels_corr,
            center=0, square=True, linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Mapa de Correlaciones", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "07_correlaciones.png"), dpi=150)
plt.close()
print("\n  Guardada: 07_correlaciones.png")


# ── 10. Perfil del candidato ideal por rol ────────────────────────────────────
print(f"\n{SEP}\n[10] Perfil del candidato ideal (top 5 roles)\n{SEP}")

top5_roles = df["job_title"].value_counts().head(5).index
perfil = (df[df["job_title"].isin(top5_roles)]
          .groupby("job_title")
          .agg(
              salario_medio=("salary","mean"),
              experiencia_media=("years_experience","mean"),
              python_pct=("skills_python","mean"),
              sql_pct=("skills_sql","mean"),
              ml_pct=("skills_ml","mean"),
              cloud_pct=("skills_cloud","mean"),
              remoto_pct=("remote_type", lambda x: (x=="Remote").mean())
          ).round(2))
perfil[["salario_medio"]] = perfil[["salario_medio"]].applymap(lambda x: f"${x:,.0f}")
print(perfil.to_string())


# ── Resumen ejecutivo final ───────────────────────────────────────────────────
print(f"\n{SEP}")
print("RESUMEN EJECUTIVO")
print(SEP)
print(f"  Ofertas analizadas   : {df.shape[0]:,}")
print(f"  Periodo              : {int(df['job_posting_year'].min())} – {int(df['job_posting_year'].max())}")
print(f"  Salario promedio     : ${df['salary'].mean():,.0f} USD")
print(f"  Salario mediano      : ${df['salary'].median():,.0f} USD")
print(f"  Rol más demandado    : {df['job_title'].value_counts().idxmax()}")
print(f"  País con más ofertas : {df['country'].value_counts().idxmax()}")
print(f"  Skill más requerida  : {max(skills_pct, key=skills_pct.get)} ({max(skills_pct.values()):.1f}%)")
print(f"  Skill mejor pagada   : {max({l: df[df[k]==1]['salary'].mean() for k,l in skills_map.items()}, key=lambda x: df[df[skills_cols[list(skills_map.values()).index(x)]]==1]['salary'].mean())}")
print(f"  Modalidad más común  : {df['remote_type'].value_counts().idxmax()}")
print(f"\n  Gráficas guardadas en: {OUTPUT}/")
print(SEP)
