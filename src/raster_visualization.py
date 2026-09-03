### This includes raster visualizations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

#: Fill color for pixels whose raster value/habitat code isn't found in the
#: description table. Very light gray reads as "no data / unclassified"
#: without competing visually against real habitat/landscape-element colors,
#: which black can (it reads as a real, intentional category).
_UNKNOWN_RGBA = (0.92, 0.92, 0.92, 1)

#: Legend/label text for the same case - "Unknown" read as a data-quality
#: problem; this phrasing says plainly what it means for the simulation.
_UNKNOWN_LABEL = "No floral resources attributed"

def rgb_to_rgba(rgb_str):
    """
    Converts "R-G-B" or "R,G,B" string to normalized RGBA tuple.
    """
    rgb_str = rgb_str.replace("-", ",")
    R, G, B = [int(x) for x in rgb_str.split(",")]
    return (R/255, G/255, B/255, 1)

def plotting_landscape_elements(raster_array, description_df):
    """
    Vectorized version: raster values -> RGBA from description_df.
    Returns matplotlib Figure.
    """
    # --- Step 1: Map raster values to RGBA and labels ---
    # Build dictionaries for fast lookup
    value_to_rgba = {}
    value_to_label = {}
    
    for _, row in description_df.iterrows():
        value_to_rgba[row["Value"]] = rgb_to_rgba(row["RGB"])
        value_to_label[row["Value"]] = row["LE_name"]
    
    # Assign default for unknown values
    unique_values = np.unique(raster_array)
    for val in unique_values:
        if val not in value_to_rgba:
            value_to_rgba[val] = _UNKNOWN_RGBA
            value_to_label[val] = _UNKNOWN_LABEL
    
    # --- Step 2: Build RGBA image vectorized ---
    rgb_image = np.zeros(raster_array.shape + (4,))
    
    # Use broadcasting to assign colors
    for val in unique_values:
        mask = raster_array == val
        rgb_image[mask] = value_to_rgba[val]
    
    # --- Step 3: Plot ---
    fig, ax = plt.subplots(figsize=(10,6))
    ax.imshow(rgb_image, interpolation="none")
    
    # Legend
    patches = [mpatches.Patch(color=value_to_rgba[val], label=value_to_label[val]) 
               for val in unique_values]
    #ax.legend(handles=patches, bbox_to_anchor=(1.05,1), loc="upper left", borderaxespad=0.)
    
    
    handles, labels = zip(*{p.get_label(): p for p in patches}.items())  # unique labels
    ax.legend(
        handles=labels,
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
        borderaxespad=0.,
        frameon=True,
        title="Landscape elements",
        fontsize=9,
        title_fontsize=10
    )
    
    ax.set_title("Landscape elements")
    ax.grid(False)
    plt.tight_layout()
    return fig


def plotting_habitat_types(raster_array, land_raster_description, hab_list):
    """
    Vectorized version: raster values -> Hab -> RGB from hab_list.
    Produces a full-size figure with legend and title (consistent with landscape plot).
    """

    # --- Step 1: Map raster values -> Habitat codes ---
    # Ensure consistent string typing and handle missing
    land_raster_description = land_raster_description.copy()
    land_raster_description["Hab"] = land_raster_description["Hab"].astype(str).replace("nan", None)
    value_to_hab = dict(zip(land_raster_description["Value"], land_raster_description["Hab"]))

    raster_habs = np.vectorize(lambda x: value_to_hab.get(x, None))(raster_array)

    # --- Step 2: Map Habitat codes -> RGBA + labels ---
    hab_list = hab_list.copy()
    hab_list["Habitat_code"] = hab_list["Habitat_code"].astype(str)

    hab_dict = {
        str(code): (rgb_to_rgba(rgb), name)
        for code, rgb, name in zip(
            hab_list["Habitat_code"], hab_list["RGB"], hab_list["Habitat_name"]
        )
    }

    unique_habs = [h for h in np.unique(raster_habs) if h not in (None, "None", "nan", np.nan)]
    if not unique_habs:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No valid habitat data", ha="center", va="center", fontsize=14)
        ax.axis("off")
        return fig

    color_map, label_map = {}, {}
    for hab in unique_habs:
        key = str(hab)
        if key in hab_dict:
            color_map[key] = hab_dict[key][0]
            label_map[key] = hab_dict[key][1]
        else:
            color_map[key] = _UNKNOWN_RGBA
            label_map[key] = _UNKNOWN_LABEL

    # --- Step 3: Build RGBA image vectorized ---
    rgb_image = np.zeros(raster_array.shape + (4,))
    for hab, rgba in color_map.items():
        mask = raster_habs == hab
        rgb_image[mask] = rgba

    # --- Step 4: Plot ---
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(rgb_image, interpolation="none")

    # --- Step 5: Legend (with unique labels, forced visible) ---
    patches = [
        mpatches.Patch(color=color_map[hab], label=label_map[hab])
        for hab in sorted(color_map.keys())
    ]
    handles, labels = zip(*{p.get_label(): p for p in patches}.items())  # unique labels
    ax.legend(
        handles=labels,
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
        borderaxespad=0.,
        frameon=True,
        title="Habitat Types",
        fontsize=9,
        title_fontsize=10
    )


    ax.set_title("Habitat types")
    ax.grid(False)
    plt.tight_layout()

    return fig
