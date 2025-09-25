import os
import re
import csv
import pandas as pd
pd.set_option('future.no_silent_downcasting', True)
import matplotlib.pyplot as plt
import numpy as np
from shapely import geometry
from matplotlib.lines import Line2D

def percent_diff(a, b):
    return abs(a - b) / max(abs(a), abs(b)) * 100

def process_dat_file(filename, output_folder):
    """
    Process the DAT file to extract BERNOULLI sections and create output files.
    """
    if not os.path.exists(filename):
        print(f"Error: File {filename} not found.")
        return

    print(f"Processing file: {filename}")

    with open(filename, 'r') as f:
        content = f.read()

    # Find all BERNOULLI sections with context
    # We're looking for the pattern from the line before BERNOULLI through the end of the data section
    bernoulli_pattern = r'(BERNOULLI.*?\n(.{1,12})(.{1,12})\n\s*([0-9]+)(?:\s+([^\s]+))?\s*\n(?:(?:\s*[-+]?[0-9.]+\s+[-+]?[0-9.]+\s+[-+]?[0-9.]+\s+[-+]?[0-9.]+\s+[-+]?[0-9.]+\s*\n){1,}))(?=[A-Z]|$)'
    bernoulli_matches = re.finditer(bernoulli_pattern, content, re.DOTALL)

    sections_processed = 0

    for match in bernoulli_matches:
        full_section = match.group(1)  # The entire BERNOULLI section as found in the file
        label1 = match.group(2).strip()
        label2 = match.group(3).strip()
        n_data_sets = int(match.group(4))

        # Get the BERNOULLI line for the comment
        bernoulli_line = re.search(r'BERNOULLI.*$', full_section.split('\n')[0], re.MULTILINE)
        comment = bernoulli_line.group(0)[9:].strip() if bernoulli_line else ""

        # Create the .node file - keep original formatting exactly as found
        node_filename = f"{output_folder}/{label1}.bernoulli.node"
        with open(node_filename, 'w') as node_file:
            node_file.write(full_section)

        # Now parse the data for CSV creation
        data_lines = full_section.strip().split('\n')[3:]  # Skip the BERNOULLI, labels, and count lines
        data = []

        for line in data_lines:
            if len(line.strip()) == 0:
                continue

            try:
                # Fixed width parsing - each field is 10 characters
                fields = [line[i:i+10].strip() for i in range(0, len(line), 10)]
                if len(fields) >= 5:
                    h = float(fields[0])
                    a1 = float(fields[1])
                    a2 = float(fields[2])
                    k1 = float(fields[3])
                    k2 = float(fields[4])
                    data.append((h, a1, a2, k1, k2))
            except ValueError:
                print(f"Warning: Could not parse data line: {line}")

        if not data:
            print(f"Warning: No valid data found for section {label1}-{label2}")
            continue

        # Sort data by elevation (just in case)
        data.sort(key=lambda x: x[0])
        # This checks if the step from the first to the second point (h2 - h1) is larger than the step from the second to the last (h_last - h2). If so, it removes the first row.
        h1 = data[0][0]
        h2 = data[1][0]
        h_last = data[-1][0]

        # Compare the differences
        if abs(h2 - h1) > abs(h_last - h2) and h1 == 0:
            print(f"CHECK! Removing first row as abs(h2 - h1) > abs(h_last - h2)")
            data.pop(0)  # Remove the first element

        # Process data for width calculations
        processed_data = process_section_data(data, label1)

        # Create the .csv file
        csv_filename = f"{output_folder}/{label1}.bernoulli.csv"
        with open(csv_filename, 'w', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(['H', 'W', 'A', 'A1', 'A2', 'K', 'K1', 'K2', 'SliceA', 'CumA', 'Virtual'])
            for row in processed_data:
                writer.writerow(row)

        png_filename = f"{output_folder}/{label1}.bernoulli.png"
        df = pd.read_csv(csv_filename)
        myflag = 'A'

        # Create figure and axis objects
        print(f"Plotting: {png_filename}")
        fig, ax = plt.subplots(figsize=(16, 9))

        # Area value placeholder (will be set for HW type)
        polygon_area = None

        # HW plot type (half-width)
        poswidth = df['W']/2
        negwidth = -poswidth

        # Combine poswidth and negwidth, reverse to ensure continuity, ensure lines close
        x_values = list(poswidth) + list(negwidth)[::-1] + [poswidth.iloc[0]]
        y_values = list(df['H']) + list(df['H'])[::-1] + [df['H'].iloc[0]]

        ax.plot(x_values, y_values, linewidth=2, marker='o', label=f"X column: ±W/2 & Y column: H")

        if myflag.lower() == 'a':
            df_A = df['A'].max()
            df_cumA = df['CumA'].max()
            # Create a secondary y-axis if flag is 'a'
            ax2 = ax.twiny()
            ax2.plot(df['A'], df['H'], 'r-', label=f"A column: A, max = {str(round(df_A, 3))}")
            ax2.plot(df['CumA'], df['H'], 'g--', label=f"CumA column: CumA, max = {str(round(df_cumA, 3))}")
            ax2.set_xlabel('A')
        else:
            ax2 = None  # fallback for handle collection

        ax.set_title(label1)
        ax.set_xlabel('W')
        ax.set_ylabel('H')

        # Calculate area using only the positive side (half of the shape)
        xy_pairs = tuple(zip(list(poswidth), list(df['H'])))

        polygon = geometry.Polygon(xy_pairs)
        polygon_area = polygon.area * 2

        # Add grid
        ax.grid(True, linestyle='--', alpha=0.7)

        # Collect handles from ax and ax2
        handles, labels = ax.get_legend_handles_labels()
        if ax2:
            h2, l2 = ax2.get_legend_handles_labels()
            handles.extend(h2)
            labels.extend(l2)

        # Add area to legend if calculated
        if polygon_area is not None:
            # Add a phantom line with area value to the legend
            diff_ab = percent_diff(df_A, df_cumA)
            diff_ac = percent_diff(df_A, polygon_area)
            diff_bc = percent_diff(df_cumA, polygon_area)
            max_diff = max(diff_ab, diff_ac, diff_bc)

            if max_diff >= 1:
                print(f"CHECK! Areas are not within 1% of each other! {label1}, max_diff={max_diff}")
            area_line = Line2D([0], [0], color='none', label=f"Area: {str(round(polygon_area, 3))} m²")
            handles.append(area_line)
            labels.append(area_line.get_label())

        fig.legend(handles, labels, loc='center left')

        # Add tight layout to ensure everything fits properly
        plt.tight_layout()

        # Save the figure to the specified path
        plt.savefig(png_filename, dpi=100, bbox_inches='tight')
        plt.close(fig)

        sections_processed += 1
        print(f"Processed section {label1}: Created {node_filename} and {csv_filename}")

    print(f"Completed processing. Total BERNOULLI sections found: {sections_processed}")
    return sections_processed

def process_section_data(node_data, node_name):
    """
    Process the elevation-area data to calculate widths, handling special cases:
    1. Initial small areas treated as zero
    2. Adding zero-area point when starting area > 0.01
    3. Adding interpolated points to avoid negative widths
    4. Handling constant area segments (width=0)
    """
    if not node_data:
        return []

    # Create DataFrame with initial parameters
    hw_ratio = 0.05  # Minimum height-to-width ratio
    
    
    min_dh = 0.0001  # Minimum height difference
    min_area = 1e-6  # Minimum area to consider

    df = pd.DataFrame(node_data, columns=['h', 'a1', 'a2', 'k1', 'k2'])
    df = df.set_index('h')

    # Calculate basic metrics
    df['a'] = df[['a1', 'a2']].min(axis=1)
    df['a'] = df['a'].cummax()
    df['da'] = df['a'].diff().fillna(df['a'])
    
    # This checks if the step from the first to the second point (h2 - h1) is larger than the step from the second to the last (h_last - h2). If so, it removes the first row.
    h_first = df.index.min()
    h_last = df[df['da'] != 0].index.max()
    if (h_last - h_first) < 1:
        h_last = h_first + 1
        
    a_last = df['a'].max()
    max_w = (a_last / abs(h_last - h_first)) * 5
    
    df['dh'] = df.index.to_series().diff().fillna(0)
    first_row_da = df.iloc[0]['da']  # Store to add later
    df['slice_da'] = df['da'].shift(-1)
    df['slice_h'] = df['dh'].shift(-1)

    df = df.fillna(0)
    df['slice_w'] = df['slice_da'] / df['slice_h'].replace(0, np.inf)
    df['slice_ratio'] = df['slice_h'] / df['slice_w'].replace(0, np.inf)
    df['virtual'] = False
    df['rows_need_adj'] = (df['slice_w'] > max_w + min_area) & (df['slice_da'] > min_area)

    # Original minimum height for reference
    original_min_h = df.index.min()
    virt_idx = None
    virtual_area = 0  # Track area that needs to go to virtual row

    # Function to redistribute excess area upward
    def redistribute_upward(df, excess_area, idx, max_w):
        """Redistribute excess area to rows above the current index"""
        remaining_excess = excess_area

        # Sort in reverse order to go upward from current index
        rows_above = df[df.index < idx].sort_index(ascending=False)

        for upper_idx in rows_above.index:
            if remaining_excess <= min_area:
                break

            # Calculate how much area can this upper row accept while maintaining hw_ratio
            upper_slice_h = df.loc[upper_idx, 'slice_h']
            if upper_slice_h <= 0:
                continue

            current_area = df.loc[upper_idx, 'slice_da']
            max_possible_area = max_w * upper_slice_h
            capacity = max_possible_area - current_area

            if capacity <= min_area:
                continue  # This row is already at maximum capacity

            # Transfer area (limited by capacity)
            area_to_transfer = min(remaining_excess, capacity)
            df.at[upper_idx, 'slice_da'] += area_to_transfer
            remaining_excess -= area_to_transfer

            # Update slice metrics for this row
            df.at[upper_idx, 'slice_w'] = df.loc[upper_idx, 'slice_da'] / upper_slice_h
            df.at[upper_idx, 'slice_ratio'] = upper_slice_h / df.loc[upper_idx, 'slice_w']

        return df, remaining_excess

    # Adjustment loop
    i = 0
    while df['rows_need_adj'].any() and i < 10:
        # Sort from highest to lowest to process bottom rows first
        idxs = df[df['rows_need_adj']].sort_index(ascending=False).index.tolist()

        for idx in idxs:
            slice_da = df.loc[idx, 'slice_da']
            slice_h = df.loc[idx, 'slice_h']

            if slice_h <= 0 or slice_da <= min_area:
                continue

            max_area = max_w * slice_h
            excess_area = slice_da - max_area

            if excess_area <= min_area:
                continue  # Skip if excess is negligible

            # Reduce area in this row to meet hw_ratio
            df.at[idx, 'slice_da'] = max_area
            df.at[idx, 'slice_w'] = max_area / slice_h
            df.at[idx, 'slice_ratio'] = slice_h / df.at[idx, 'slice_w']

            # Try to redistribute excess area upward
            df, remaining_excess = redistribute_upward(df, excess_area, idx, max_w)

            # If there's still excess after trying all rows above, add to virtual area
            if remaining_excess > min_area:
                virtual_area += remaining_excess

        # Recalculate flags for rows that need adjustment
        df['rows_need_adj'] = (df['slice_w'] > max_w + min_area) & (df['slice_da'] > min_area)
        i += 1

        if i >= 5 and not df['rows_need_adj'].any():
            break

    # Add the first row's area to virtual area if needed
    virtual_area += first_row_da

    # Create virtual row if needed
    if virtual_area > min_area:
        virt_h_needed = virtual_area / max_w
        virt_h = original_min_h - virt_h_needed

        virt_row = df.iloc[0].copy()
        virt_row.name = virt_h
        virt_row[['a', 'a1', 'a2', 'da']] = 0
        virt_row['virtual'] = True
        virt_row['slice_da'] = virtual_area
        virt_row['slice_h'] = virt_h_needed
        virt_row['slice_w'] = virtual_area / virt_h_needed
        virt_row['slice_ratio'] = virt_h_needed / virt_row['slice_w']
        virt_row['rows_need_adj'] = False

        df = pd.concat([pd.DataFrame(virt_row).T, df])

    # Final recalculation of metrics
    df.sort_index(inplace=True)
    df['dh'] = df.index.to_series().diff().fillna(0)
    df['slice_h'] = df['dh'].shift(-1).fillna(0)
    df['slice_w'] = df['slice_da'] / df['slice_h'].replace(0, np.inf)
    df['slice_ratio'] = df['slice_h'] / df['slice_w'].replace(0, np.inf)
    df['rows_need_adj'] = (df['slice_w'] > max_w + min_area) & (df['slice_da'] > min_area)

    # Calculate cumulative area
    df['cum_a'] = df['slice_da'].cumsum().shift(1).fillna(0)

    # Check if any rows still need adjustment
    if df['rows_need_adj'].any():
        print("WARNING: Some rows still need adjustment after the redistribution process")

    hw = []
    for i in range(len(df) - 1):  # up to second-last row
        h0 = df.index[i]
        h1 = df.index[i + 1]
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        w0 = w1 = row['slice_w']
        a0 = row['a']
        a1 = next_row['a']
        a10 = row['a1']
        a11 = next_row['a1']
        a20 = row['a2']
        a21 = next_row['a2']
        k10 = row['k1']
        k11 = next_row['k1']
        k20 = row['k2']
        k21 = next_row['k2']
        k0 = (k10 + k20) / 2
        k1 = (k11 + k21) / 2
        slice_a0 = row["slice_da"]
        slice_a1 = next_row["slice_da"]
        cum_a0 = row["cum_a"]
        cum_a1 = next_row["cum_a"]
        virtual0 = row['virtual']
        virtual1 = next_row['virtual']

        if i == 0:
            hw.append((h0, 0, 0, a10, a20, k0, k10, k20, slice_a0, cum_a0, virtual0))

        hw.append((h0 + min_dh, w0, a0, a10, a20, k0, k10, k20, slice_a0, cum_a0, virtual0))
        hw.append((h1 - min_dh, w1, a1, a11, a21, k1, k11, k21, slice_a1, cum_a1, virtual1))

        if i == len(df) - 2:
            hw.append((h1, 0, a1, a11, a21, k1, k11, k21, slice_a1, cum_a1, virtual1))

    return hw

def extract_bernoulli_sections(filename, output_folder):
    """
    Extract all BERNOULLI sections as they appear in the original file
    and save them to individual .node files
    """
    if not os.path.exists(filename):
        print(f"Error: File {filename} not found.")
        return

    print(f"Extracting BERNOULLI sections from file: {filename}")

    with open(filename, 'r') as f:
        content = f.read()

    # Pattern to match BERNOULLI line, followed by two labels, a number line, and data lines
    pattern = r'(BERNOULLI.*\n[^\n]+\n\s*\d+(?:\s+[^\n]+)?\n(?:(?:\s*-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s*\n)+))'

    sections = re.finditer(pattern, content, re.MULTILINE)
    sections_count = 0

    for match in sections:
        section_text = match.group(1)
        # Extract the first label (upstream node)
        lines = section_text.strip().split('\n')
        labels_line = lines[1]
        label1 = labels_line[:12].rstrip()
        label2 = labels_line[12:24].rstrip()

        # Write the section to a .node file
        node_filename = f"{output_folder}/{label1}.bernoulli.node"
        with open(node_filename, 'w') as node_file:
            node_file.write(section_text)

        sections_count += 1
        print(f"Extracted section to {node_filename}")

    print(f"Extracted {sections_count} BERNOULLI sections")
    return sections_count

if __name__ == "__main__":
    dat_files = [
        [("Lambourn_v1.DAT"), ("Lam")],
        [("Newb_Tyle_v1.DAT"), ("K-DS")],
        [("Marl_Newb_v1.DAT"), ("K-US")]
    ]

    for dat_file, output_folder in dat_files:
        os.makedirs(output_folder, exist_ok=True)

        # First extract the original BERNOULLI sections to .node files
        extract_bernoulli_sections(dat_file, output_folder)

        # Then process the data to create the .csv files
        process_dat_file(dat_file, output_folder)