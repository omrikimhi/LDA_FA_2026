
"""
Functions for LDA analysis of turbulent flow over a 2D hill.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


REQUIRED_COLUMNS = ["XX [mm]", "YY [mm]", "ZZ+ZLDA [mm]", "Ave U [m/s]", "Ave W [m/s]", "StdDev U [m/s]", "StdDev W [m/s]", "UpWp [m^2/s^2]"]

# ============================================================
# Read Processed LDA Data
# ============================================================

def read_lda_file(file_path):
    """
    Read a processed LDA file and standardize column names.
    """
    df = pd.read_csv(file_path, sep=r"\s+", quotechar='"')
    df.columns = [col.replace("_", " ") for col in df.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df


def load_lda_data(processing_dir):
    """Load BLMR, BLR and the selected Without Hill reference."""

    processing_dir = Path(processing_dir)
    dataframes, load_errors = [], []

    # BLMR and BLR: all weighted AVEPY files
    for condition in ["BLMR", "BLR"]:
        folder = processing_dir / condition
        files = sorted(f for f in folder.rglob("*.txt")
                       if "weighted_data" in f.parts and f.name.lower().startswith("avepy"))

        for file in files:
            try:
                df = read_lda_file(file)
                parts = file.relative_to(folder).parts

                df["boundary_layer"] = condition
                df["experiment"] = condition
                df["profile_type"] = next((p for p in parts if p in ["x_profile", "z_profile"]), "unknown")
                df["profile_geometry"] = next((p for p in parts if p in ["constant_height", "follows_topography"]), "unknown")
                df["source_file"] = file.name

                dataframes.append(df)

            except Exception as e:
                load_errors.append((str(file), str(e)))

    # Without Hill: selected BL reference profile
    baseline_name = "BL-Sp1-Fn-ElR-ChMR"
    baseline_file = (processing_dir / "BL" / f"{baseline_name}_ReSulTs" /
                     "ReSulTs" / "avepy-Sp1-Fn-ElR-ChMR-X200Y0-40Hz-LDA.txt")

    if baseline_file.is_file():
        try:
            df = read_lda_file(baseline_file)

            df["boundary_layer"] = "Without Hill"
            df["experiment"] = baseline_name
            df["profile_type"] = "z_profile"
            df["profile_geometry"] = "without_hill"
            df["source_file"] = baseline_file.name

            dataframes.append(df)

        except Exception as e:
            load_errors.append((str(baseline_file), str(e)))
    else:
        load_errors.append((str(baseline_file), "Reference file not found"))

    if not dataframes:
        raise ValueError("No processed LDA files were loaded.")

    return pd.concat(dataframes, ignore_index=True), load_errors

# ============================================================
# Hill Geometry & Data Preparation
# ============================================================

def hill_height(x, H=100.0, L=500.0):
    """
    Calculate the 2D cosine hill height [mm].

    Hill extends from x=0 to x=4L.
    Crest is located at x=2L.
    """
    x = np.asarray(x, dtype=float)
    z = np.zeros_like(x)

    mask = (x >= 0) & (x <= 4 * L)

    z[mask] = 0.5 * H * (
        1 - np.cos(np.pi * x[mask] / (2 * L))
    )

    return z


def prepare_lda_data(df, H=100.0, L=500.0):
    """
    Add normalized coordinates and derived velocity statistics.
    """
    data = df.copy()

    # Spatial coordinates
    data["x_norm"] = data["XX [mm]"] / (2 * L)
    data["z_norm"] = data["ZZ+ZLDA [mm]"] / H

    # Hill geometry: only for hill experiments
    data["hill_z"] = np.nan
    hill_mask = data["boundary_layer"].isin(["BLMR", "BLR"])

    data.loc[hill_mask, "hill_z"] = hill_height(
        data.loc[hill_mask, "XX [mm]"], H, L
    )

    data["z_relative"] = (
        data["ZZ+ZLDA [mm]"] - data["hill_z"]
    )
    data["z_relative_norm"] = data["z_relative"] / H

    # Second-order velocity moments
    data["uu"] = data["StdDev U [m/s]"] ** 2
    data["ww"] = data["StdDev W [m/s]"] ** 2
    data["uw"] = data["UpWp [m^2/s^2]"]

    # Two-component turbulent kinetic energy
    data["k_2C"] = 0.5 * (data["uu"] + data["ww"])

    return data


# ============================================================
# X-Profile Visualization
# ============================================================

def add_hill_background(ax, H=100, L=500, alpha=0.12):
    """Add a transparent hill silhouette using axis-relative height."""
    from matplotlib.transforms import blended_transform_factory

    x = np.linspace(0, 2, 400)
    z = hill_height(x * 2 * L, H, L) / H
    trans = blended_transform_factory(ax.transData, ax.transAxes)

    ax.fill_between(x, 0.02, 0.02 + 0.12 * z, transform=trans,
                    color="gray", alpha=alpha, zorder=0)
    ax.plot(x, 0.02 + 0.12 * z, transform=trans,
            color="gray", alpha=0.4, linewidth=1, zorder=0)




def plot_x_profiles(data, quantity, ylabel, title, conditions=("BLMR", "BLR"),
                    geometry="constant_height", H=100, L=500, U_ref=8.2):
    """Plot X profiles by measurement height, with independent side-by-side figures."""
    import io
    import base64
    from IPython.display import HTML, display

    selected = {}
    for condition in conditions:
        df = data[(data["boundary_layer"] == condition) &
                  (data["profile_type"] == "x_profile") &
                  (data["profile_geometry"] == geometry)]
        if not df.empty:
            selected[condition] = df

    if not selected:
        print(f"No X profiles found for geometry='{geometry}'.")
        return

    # Select absolute or relative measurement height
    height_col = "z_relative_norm" if geometry == "follows_topography" else "z_norm"
    height_label = r"(z-z_h)/H" if geometry == "follows_topography" else "z/H"

    # Assign consistent colors to matching heights
    heights = sorted({round(p[height_col].mean(), 2) for df in selected.values()
                      for _, p in df.groupby("source_file")})
    height_colors = {h: f"C{i % 10}" for i, h in enumerate(heights)}

    # Shared vertical limits
    values = pd.concat([df[quantity] for df in selected.values()])
    ymin, ymax = values.min(), values.max()

    if quantity == "Ave U [m/s]":
        ymin, ymax = min(ymin, U_ref), max(ymax, U_ref)
    elif quantity in ["Ave W [m/s]", "uw"]:
        ymin, ymax = min(ymin, 0), max(ymax, 0)

    margin = 0.05 * (ymax - ymin) if ymax > ymin else 0.1
    images = []

    for condition, df in selected.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        profiles = sorted(df.groupby("source_file"), key=lambda p: p[1][height_col].mean(), reverse=True)

        for source, profile in profiles:
            profile = profile.sort_values("x_norm")
            z_mean = profile[height_col].mean()
            ax.plot(profile["x_norm"], profile[quantity], color=height_colors[round(z_mean, 2)],
                    marker="o", markersize=3, linewidth=1.5,
                    label=fr"${height_label} \approx {z_mean:.2f}$")

        add_hill_background(ax, H, L)

        if quantity == "Ave U [m/s]":
            ax.axhline(U_ref, color="black", linestyle="--", label=fr"$U_{{ref}}={U_ref}$ m/s")
        elif quantity in ["Ave W [m/s]", "uw"]:
            ax.axhline(0, color="black", linestyle="--", label="Zero")

        ax.set(xlabel=r"$x/(2L)$", ylabel=ylabel, title=f"{condition} – {title}")
        ax.set_xlim(-0.05, 2.05)
        ax.set_ylim(ymin - margin, ymax + margin)
        ax.grid(alpha=0.3)
        ax.legend(title="Measurement height", fontsize=8, loc="upper left")
        fig.tight_layout()

        # Display independent figures side by side
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
        images.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        plt.close(fig)

    html = "".join(f'<img src="data:image/png;base64,{img}" style="width:49%;height:auto;">' for img in images)
    display(HTML(f'<div style="display:flex;gap:1%;align-items:flex-start;">{html}</div>'))

# ============================================================
# Z-Profile Visualization
# ============================================================

def plot_z_profiles(data, quantity, xlabel, title, conditions=("BLMR", "BLR"), U_ref=8.2):
    """Plot Z profiles side by side, including the Without Hill reference."""

    import io, base64
    from IPython.display import HTML, display

    selected = {c: data[(data["boundary_layer"] == c) & (data["profile_type"] == "z_profile")].copy()
                for c in conditions}
    selected = {c: df for c, df in selected.items() if not df.empty}

    baseline = data[(data["boundary_layer"] == "Without Hill") & (data["profile_type"] == "z_profile")]

    if not selected:
        print("No matching Z profiles found.")
        return

    if not baseline.empty:
        target = "BLR" if "BLR" in selected else "BLMR"
        selected[target] = pd.concat([selected[target], baseline], ignore_index=True)
    else:
        print("Warning: Without Hill reference profile not found.")

    values = pd.concat([df[quantity] for df in selected.values()])
    z_values = pd.concat([df["z_norm"] for df in selected.values()])
    xmin, xmax = values.min(), values.max()

    if quantity == "Ave U [m/s]":
        xmin, xmax = min(xmin, U_ref), max(xmax, U_ref)
    elif quantity in ["Ave W [m/s]", "uw"]:
        xmin, xmax = min(xmin, 0), max(xmax, 0)

    margin = 0.05 * (xmax - xmin) if xmax > xmin else 0.1
    images = []

    for condition, df in selected.items():
        fig, ax = plt.subplots(figsize=(7, 6))

        groups = sorted(df.groupby("source_file"), key=lambda p: p[1]["x_norm"].mean())

        for i, (name, profile) in enumerate(groups):
            profile = profile.sort_values("z_norm")
            is_baseline = (profile["profile_geometry"] == "without_hill").any()

            label = "Without Hill" if is_baseline else fr"$x/(2L) \approx {profile['x_norm'].mean():.2f}$"
            ax.plot(profile[quantity], profile["z_norm"], marker="o", markersize=3,
                    linewidth=2 if is_baseline else 1.4,
                    color="black" if is_baseline else f"C{i % 10}",
                    linestyle="--" if is_baseline else "-", label=label)

        if quantity == "Ave U [m/s]":
            ax.axvline(U_ref, color="black", linestyle=":", label=fr"$U_{{ref}}={U_ref}$ m/s")
        elif quantity in ["Ave W [m/s]", "uw"]:
            ax.axvline(0, color="black", linestyle=":", label="Zero")

        ax.set(xlabel=xlabel, ylabel=r"$z/H$", title=f"{condition} – {title}")
        ax.set_xlim(xmin - margin, xmax + margin)
        ax.set_ylim(0, z_values.max() * 1.05)
        ax.grid(alpha=0.3)
        ax.legend(title="Streamwise position", fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
        images.append(f'<img src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}" style="width:49%;height:auto;">')
        plt.close(fig)

    display(HTML('<div style="display:flex;gap:1%;align-items:flex-start;">' + "".join(images) + '</div>'))

def plot_z_spatial(data, quantity, label, title, condition="BLMR", H=100, L=500):
    """Plot measured velocity statistics at their spatial locations."""
    df = data[(data["boundary_layer"] == condition) & (data["profile_type"] == "z_profile")].copy()

    if df.empty:
        print(f"No Z profiles found for {condition}.")
        return

    fig, ax = plt.subplots(figsize=(11, 6))
    sc = ax.scatter(df["x_norm"], df["z_norm"], c=df[quantity], cmap="coolwarm",
                    marker="s", s=18, linewidths=0, zorder=3)

    x = np.linspace(0, 4 * L, 500)
    z = hill_height(x, H, L) / H
    ax.fill_between(x / (2 * L), 0, z, color="lightgray", zorder=1)
    ax.plot(x / (2 * L), z, color="gray", linewidth=2, zorder=2)

    ax.set(xlabel=r"$x/(2L)$", ylabel=r"$z/H$", title=f"{condition} – {title}")
    ax.set_xlim(-0.65, 2.15)
    ax.set_ylim(0, max(4.5, df["z_norm"].max() * 1.05))
    ax.grid(alpha=0.3)

    cbar = fig.colorbar(sc, ax=ax, pad=0.03)
    cbar.set_label(label)
    plt.tight_layout()
    plt.show()


# ============================================================
# 2D Flow Field & Streamlines
# ============================================================

def plot_measurement_locations(data, condition="BLMR", H=100, L=500):
    """Visualize LDA measurement locations before spatial interpolation."""
    df = data[data["boundary_layer"] == condition].copy()
    fig, ax = plt.subplots(figsize=(11, 6))

    styles = {"z_profile": ("C0", "Z profiles"), "x_profile": ("C3", "X profiles")}

    for profile_type, (color, label) in styles.items():
        subset = df[df["profile_type"] == profile_type]
        ax.scatter(subset["x_norm"], subset["z_norm"], s=12, color=color, alpha=0.7, label=f"{label} ({len(subset)})")

    x = np.linspace(0, 4 * L, 500)
    z = hill_height(x, H, L) / H
    ax.fill_between(x / (2 * L), 0, z, color="lightgray")
    ax.plot(x / (2 * L), z, color="gray", linewidth=2)

    ax.set(xlabel=r"$x/(2L)$", ylabel=r"$z/H$", title=f"{condition} – LDA Measurement Locations")
    ax.set_xlim(-0.65, 2.15)
    ax.set_ylim(0, max(4.5, df["z_norm"].max() * 1.05))
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# 2D Mean Velocity Field
# ============================================================

def interpolate_velocity_field(data, condition="BLMR", H=100, L=500, nx=200, nz=160, terrain_following=True):
    """Interpolate mean velocity using physical or terrain-following coordinates."""
    from scipy.interpolate import griddata

    df = data[data["boundary_layer"] == condition].copy()
    cols = ["XX [mm]", "ZZ+ZLDA [mm]", "Ave U [m/s]", "Ave W [m/s]"]
    df = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    df = df.groupby(["XX [mm]", "ZZ+ZLDA [mm]"], as_index=False).mean()

    x = df["XX [mm]"].to_numpy()
    z = df["ZZ+ZLDA [mm]"].to_numpy()

    x_grid = np.linspace(x.min(), x.max(), nx)
    z_grid = np.linspace(0, z.max(), nz)
    X, Z = np.meshgrid(x_grid, z_grid)

    if terrain_following:
        points = np.column_stack((x, z - hill_height(x, H, L)))
        targets = (X, Z - hill_height(X, H, L))
    else:
        points = np.column_stack((x, z))
        targets = (X, Z)

    U = griddata(points, df["Ave U [m/s]"], targets, method="linear")
    W = griddata(points, df["Ave W [m/s]"], targets, method="linear")

    mask = (Z <= hill_height(X, H, L)) | ~np.isfinite(U) | ~np.isfinite(W)
    U = np.ma.masked_where(mask, U)
    W = np.ma.masked_where(mask, W)

    return X, Z, U, W


# ============================================================
# Mean Flow Streamlines
# ============================================================


def plot_measurement_locations(data, condition="BLMR", H=100, L=500):
    """Plot measurement locations by profile type and geometry."""

    df = data[data["boundary_layer"] == condition].copy()

    if df.empty:
        print(f"No measurement locations found for {condition}.")
        return

    groups = [
        ("X-profile: Constant Height",
         (df["profile_type"] == "x_profile") &
         (df["profile_geometry"] == "constant_height"), "C0"),

        ("X-profile: Follows Topography",
         (df["profile_type"] == "x_profile") &
         (df["profile_geometry"] == "follows_topography"), "C1"),

        ("Z-profile",
         df["profile_type"] == "z_profile", "C3")
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    # Hill geometry
    x_hill = np.linspace(0, 4 * L, 500)
    z_hill = hill_height(x_hill, H, L)

    ax.fill_between(
        x_hill / (2 * L), 0, z_hill / H,
        color="lightgray", zorder=1
    )
    ax.plot(
        x_hill / (2 * L), z_hill / H,
        color="gray", linewidth=1.5, zorder=2
    )

    # Measurement groups
    for label, mask, color in groups:
        points = df.loc[mask, ["XX [mm]", "ZZ+ZLDA [mm]"]].drop_duplicates()

        if points.empty:
            continue

        ax.scatter(
            points["XX [mm]"] / (2 * L),
            points["ZZ+ZLDA [mm]"] / H,
            s=18, color=color, alpha=0.8,
            label=f"{label} ({len(points)} points)",
            zorder=3
        )

    ax.set(
        xlabel=r"$x/(2L)$",
        ylabel=r"$z/H$",
        title=f"{condition} – LDA Measurement Locations"
    )

    ax.set_xlim(-0.65, 2.15)
    ax.set_ylim(0, max(4.5, df["z_norm"].max() * 1.05))
    ax.grid(alpha=0.25)
    ax.legend()

    plt.tight_layout()
    plt.show()

# ============================================================
# Mean Flow Vorticity
# ============================================================

def calculate_vorticity(X, Z, U, W):
    """Calculate spanwise mean vorticity [1/s] from velocity gradients."""
    x = X[0, :] / 1000  # mm to m
    z = Z[:, 0] / 1000

    u = np.ma.filled(U, np.nan)
    w = np.ma.filled(W, np.nan)

    dU_dz = np.gradient(u, z, axis=0)
    dW_dx = np.gradient(w, x, axis=1)

    omega_y = dU_dz - dW_dx
    return np.ma.masked_invalid(omega_y)


# ============================================================
# Pointwise Vorticity – Local Weighted Least Squares
# ============================================================

def plot_pointwise_vorticity(data, condition="BLMR", H=100, L=500, step=8,
                            dx_max=0.30, dz_max=0.08, percentile=98):
    """Estimate spanwise vorticity at Z-profile points using local weighted least squares."""
    from scipy.spatial import cKDTree

    df = data[data["boundary_layer"] == condition].copy()
    df = df.groupby(["XX [mm]", "ZZ+ZLDA [mm]"], as_index=False)[["Ave U [m/s]", "Ave W [m/s]"]].mean()

    x = df["XX [mm]"].to_numpy() / 1000
    z = df["ZZ+ZLDA [mm]"].to_numpy() / 1000
    u = df["Ave U [m/s]"].to_numpy()
    w = df["Ave W [m/s]"].to_numpy()

    z_df = data[(data["boundary_layer"] == condition) & (data["profile_type"] == "z_profile")]
    if z_df.empty:
        print(f"No Z profiles found for {condition}.")
        return pd.DataFrame()

    targets = pd.concat([p.sort_values("z_norm").iloc[::step] for _, p in z_df.groupby("source_file")])
    tree = cKDTree(np.column_stack((x, z)))
    results = []

    for _, point in targets.iterrows():
        x0, z0 = point["XX [mm]"] / 1000, point["ZZ+ZLDA [mm]"] / 1000
        idx = tree.query_ball_point([x0, z0], r=np.hypot(dx_max, dz_max))
        idx = [i for i in idx if abs(x[i]-x0) <= dx_max and abs(z[i]-z0) <= dz_max]

        if len(idx) < 8 or np.ptp(x[idx]) < 0.10 or np.ptp(z[idx]) < 0.025:
            continue

        dx, dz = x[idx]-x0, z[idx]-z0
        A = np.column_stack((np.ones(len(idx)), dx, dz))
        weights = 1 / (1 + (dx/0.15)**2 + (dz/0.04)**2)
        Aw = A * np.sqrt(weights[:, None])

        cu = np.linalg.lstsq(Aw, u[idx]*np.sqrt(weights), rcond=None)[0]
        cw = np.linalg.lstsq(Aw, w[idx]*np.sqrt(weights), rcond=None)[0]

        results.append((x0*1000, z0*1000, cu[2]-cw[1], len(idx)))

    vort_points = pd.DataFrame(results, columns=["x_mm", "z_mm", "omega_y", "neighbors"])

    if vort_points.empty:
        print("No points passed the local gradient quality checks.")
        return vort_points

    fig, ax = plt.subplots(figsize=(11, 5))
    limit = np.percentile(np.abs(vort_points["omega_y"]), percentile)

    sc = ax.scatter(vort_points["x_mm"]/(2*L), vort_points["z_mm"]/H,
                    c=vort_points["omega_y"], cmap="RdBu_r", vmin=-limit, vmax=limit,
                    s=35, marker="s")

    xh = np.linspace(0, 4*L, 500)
    zh = hill_height(xh, H, L)/H
    ax.fill_between(xh/(2*L), 0, zh, color="lightgray")
    ax.plot(xh/(2*L), zh, color="gray", linewidth=1.5)

    ax.set(xlabel=r"$x/(2L)$", ylabel=r"$z/H$",
           title=f"{condition} – Pointwise Spanwise Vorticity (Local Least Squares)")
    ax.set_xlim(-0.6, 2.15)
    ax.set_ylim(0, 6.2)
    ax.grid(alpha=0.2)

    fig.colorbar(sc, ax=ax, label=r"$\omega_y$ [s$^{-1}$]")
    plt.tight_layout()
    plt.show()

    print(f"Calculated vorticity at {len(vort_points)} measurement locations")
    return vort_points