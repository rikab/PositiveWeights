import os
import matplotlib.pyplot as plt
from rikabplotlib.plot_utils import badge, ORANGE, PURPLE, DARK

# colors of the two smearings
smearing_colors = {"Logs Only": "#4A78A8", "Leading Power": "#E3A33B"}

# colors of the flat and log samplers
sampler_colors = {"Flat": PURPLE, "Log": ORANGE}

# colors of the cross section pieces
piece_colors = {"Unresolved": "cornflowerblue", "Resolved": "lightcoral", "Two Parton": "cornflowerblue", "Three Parton": "lightcoral", "Four Parton": "sandybrown", "Total": DARK}

# title color of a label block with no smearing line
DARK_RED = "darkred"

# smearing radius axis
radius_label = r"Smearing Radius $x = 2d^2/Q^2$"

# observable names in label blocks and legends
observable_names = {
    "thrust": "Thrust",
    "c_parameter": "C-Parameter",
    "heavy_jet_mass": "Heavy Jet Mass",
    "total_broadening": "Total Broadening",
    "wide_broadening": "Wide Broadening",
    "jade_y3": "JADE",
    "eec": "EEC",
    "eec_z": "EEC",
    "angularity": "Les Houches Angularity",
    "isotropy": "Event Isotropy",
}

# observable axis labels
observable_labels = {
    "thrust": r"Thrust $\tau$",
    "c_parameter": r"C-Parameter $C$",
    "heavy_jet_mass": r"Heavy Jet Mass $\rho_H$",
    "total_broadening": r"Total Broadening $B_T$",
    "wide_broadening": r"Wide Broadening $B_W$",
    "jade_y3": r"JADE $y_3$",
    "eec": r"EEC $z = (1 - \cos\chi)/2$",
    "eec_z": r"EEC $z = (1 - \cos\chi)/2$",
    "angularity": r"Les Houches Angularity $\lambda^1_{1/2}$",
    "isotropy": r"Event Isotropy $1 - \mathcal{I}$",
}

# observable distribution labels
distribution_labels = {
    "thrust": r"$(1/\sigma_0)\, d\sigma/d\tau$",
    "c_parameter": r"$(1/\sigma_0)\, d\sigma/dC$",
    "heavy_jet_mass": r"$(1/\sigma_0)\, d\sigma/d\rho_H$",
    "total_broadening": r"$(1/\sigma_0)\, d\sigma/dB_T$",
    "wide_broadening": r"$(1/\sigma_0)\, d\sigma/dB_W$",
    "jade_y3": r"$(1/\sigma_0)\, d\sigma/dy_3$",
    "eec": r"$(1/\sigma_0)\, d\Sigma/dz$",
    "eec_z": r"$(1/\sigma_0)\, d\Sigma/dz$",
    "angularity": r"$(1/\sigma_0)\, d\sigma/d\lambda^1_{1/2}$",
    "isotropy": r"$(1/\sigma_0)\, d\sigma/d(1 - \mathcal{I})$",
}


# save into figure_dir and show the figure
def finish(fig, filename, figure_dir="Figures"):

    # save
    os.makedirs(figure_dir, exist_ok=True)
    fig.savefig(os.path.join(figure_dir, filename), bbox_inches="tight")

    # show
    plt.show()
    plt.close(fig)


# colorbar flush against the right spine of one panel or a stack of two
def flush_colorbar(fig, mappable, label, top, bottom=None):

    # panel boxes after apply_aspect
    bottom = top if bottom is None else bottom
    top.apply_aspect()
    bottom.apply_aspect()
    upper = top.get_position()
    lower = bottom.get_position()

    # colorbar on separate axes
    bar = fig.colorbar(mappable, cax=fig.add_axes([upper.x1, lower.y0, 0.05 * upper.width, upper.y1 - lower.y0]))
    bar.set_label(label)
    return bar


# label block corners and the point above the upper left corner
corners = {"upper left": ((0.04, 0.96), (0, 1)), "upper right": ((0.96, 0.96), (1, 1)), "lower left": ((0.04, 0.04), (0, 0)), "lower right": ((0.96, 0.04), (1, 0)), "above": ((0.0, 1.02), (0, 0))}


# label block in one corner with one colored line
def label_block(ax, lines, corner, title_color=DARK, colored=0):

    # one colored line
    colors = [DARK_RED] + [DARK] * (len(lines) - 1)
    colors[colored] = title_color

    # position and weights of the lines
    xy, loc = corners[corner]
    weights = ["bold"] + ["normal"] * (len(lines) - 1)
    return badge(ax, lines, xy=xy, loc=loc, colors=colors, weights=weights)
