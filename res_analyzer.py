import warnings
import os
import time
import subprocess
import csv
from pathlib import Path
from math import gcd
from itertools import cycle
from collections import Counter
from functools import partial, lru_cache
from typing import List, Tuple, Optional, Dict, Any
import concurrent.futures
import tempfile
import numpy as np
from scipy import constants, spatial
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
import ipywidgets as widgets
from IPython.display import display

# Scientific computing imports
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from ase import io, Atoms
from ase.neighborlist import neighbor_list
from ase.io import read
from ase.data import atomic_masses
from ase.data import atomic_numbers
from ase.geometry import cellpar_to_cell
from ase.geometry import distance

# Configure warnings
warnings.filterwarnings("ignore", message="WARNING - doing cell minimisation without finite basis correction:")
warnings.filterwarnings("ignore", module="ase")

# Enable interactive plotting

# --- Constants ---
DENSITY_CONVERSION_FACTOR = 1/(constants.N_A * 1e-24)  # AMU/A³ → g/cm³
meV_CONVERSION_FACTOR = 1000  # eV to meV
LOW_ENERGY_THRESHOLD = 30.0  # meV/atom
MAX_WORKERS = 8

# --- Configuration ---
import shutil


class Config:
    """Configuration class for analysis parameters"""
    def __init__(self):
        self.relative_energies_on = True
        self.apply_cyanurate_filter = False
        self.apply_keep_octahedral = False
        self.apply_keep_tetrahedral = False
        self.apply_InN6_InS6_structure = False
        self.apply_keep_layer = False
        self.apply_keep_chain = False
        self.do_low_energy_file = False
        self.vesta_path = r"C:\\VESTA-win64\\VESTA-win64\\VESTA.exe"
        self.convex_hull = False
        self.filter_folder = True
        self.print_results = True
        self.export_csv_summary = False
        self.csv_output_name = "file_summary.csv"


class RESAnalyzer:
    """Main class for .res file analysis with optimized filtering."""

    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.marker_cycle = cycle(['o', '*', '^', 'D', 'P', 'v', '<', '>', 's', 'X'])
        self.fu_to_color = {
            1: 'red', 2: 'green', 3: 'blue',
            4: 'purple', 6: 'magenta', 8: 'cyan',
            'other': 'black', 'Filtered out': 'lightgray'
        }
        self._atomic_mass_cache = {}
        self.failed_cif_files = []
        self._structure_cache = {}
        self._neighbor_cache = {}

    @lru_cache(maxsize=128)
    def _get_atomic_mass(self, element: str) -> float:
        return atomic_masses[atomic_numbers[element]]

    def _get_cached_structure(self, file_path: Path) -> Optional[Atoms]:
        if file_path in self._structure_cache:
            return self._structure_cache[file_path]

        try:
            atoms = read(file_path, format='res')
            self._structure_cache[file_path] = atoms
            return atoms
        except Exception as e:
            print(f"Error reading structure from {file_path}: {e}")
            return None

    def _get_cached_neighbors(self, atoms: Atoms, cutoff: float) -> Dict[str, np.ndarray]:
        atoms_hash = hash((
            tuple(atoms.get_positions().flatten()),
            tuple(atoms.get_cell().flatten()) if atoms.cell is not None else (),
            tuple(atoms.get_chemical_symbols()),
            cutoff
        ))

        if atoms_hash in self._neighbor_cache:
            return self._neighbor_cache[atoms_hash]

        try:
            i, j, d = neighbor_list('ijd', atoms, cutoff=cutoff, self_interaction=False)
            neighbors = {'i': i, 'j': j, 'd': d}
            self._neighbor_cache[atoms_hash] = neighbors
            return neighbors
        except Exception:
            return {'i': np.array([], dtype=int), 'j': np.array([], dtype=int), 'd': np.array([], dtype=float)}

    def create_cif_from_file(self, file_path: Path) -> bool:
        try:
            base_cif = file_path.with_suffix('.cif')
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            tmp = tempfile.NamedTemporaryFile(mode='w+', suffix='.res', delete=False)
            try:
                tmp.write(content)
                tmp.close()
                atoms = read(tmp.name, format='res')
            finally:
                os.unlink(tmp.name)

            structure = AseAtomsAdaptor.get_structure(atoms)
            sym_structure = SpacegroupAnalyzer(structure, symprec=0.1).get_symmetrized_structure()
            CifWriter(sym_structure, symprec=0.1).write_file(base_cif)
            return True
        except Exception as e:
            print(f"Error creating CIF from {file_path}: {e}")
            return False

    def _calculate_stoichiometry(self, atom_counts: Counter) -> str:
        if not atom_counts:
            return "?"

        valid_counts = {el: count for el, count in atom_counts.items() if count > 0}
        if not valid_counts:
            return "?"

        counts = list(valid_counts.values())
        gcd_value = counts[0]
        for count in counts[1:]:
            gcd_value = gcd(gcd_value, count)
        gcd_value = max(1, gcd_value)

        return ''.join(
            f"{el}{c // gcd_value if c // gcd_value > 1 else ''}"
            for el, c in sorted(valid_counts.items())
        )

    def _get_gcd_from_atom_counts(self, atom_counts: Counter) -> int:
        if not atom_counts:
            return 1

        valid_counts = [count for count in atom_counts.values() if count > 0]
        if not valid_counts:
            return 1

        result = valid_counts[0]
        for count in valid_counts[1:]:
            result = gcd(result, count)
        return max(1, result)

    def parse_castep_file(self, file_path: Path) -> Dict[str, Any]:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            tmp = tempfile.NamedTemporaryFile(mode='w+', suffix='.res', delete=False)
            try:
                tmp.write(content)
                tmp.close()
                atoms = read(tmp.name, format='res')
            finally:
                os.unlink(tmp.name)

            atom_counts = Counter(atoms.get_chemical_symbols())
            if not atom_counts or sum(atom_counts.values()) == 0:
                raise ValueError(f"No valid atoms found in {file_path}")

            number_of_atoms = sum(atom_counts.values())
            enthalpies = []
            densities = []

            with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                lines = file.readlines()

            for line in lines:
                if "Final Enthalpy" in line:
                    parts = line.strip().split()
                    if len(parts) > 1:
                        try:
                            enthalpy_val = float(parts[-2])
                            if not (-100000 < enthalpy_val < 100000):
                                print(f"Warning: Unusual enthalpy value {enthalpy_val} in {file_path}")
                            enthalpies.append(enthalpy_val)
                        except (ValueError, IndexError):
                            continue
                elif "density =" in line:
                    parts = line.strip().split()
                    if len(parts) > 2:
                        try:
                            density_val = float(parts[2])
                            if not (0.1 < density_val < 50):
                                print(f"Warning: Unusual density value {density_val} in {file_path}")
                            densities.append(density_val)
                        except (ValueError, IndexError):
                            continue

            if not enthalpies:
                raise ValueError(f"No enthalpy data found in {file_path}")
            if not densities:
                raise ValueError(f"No density data found in {file_path}")

            density = densities[-1] / DENSITY_CONVERSION_FACTOR
            enthalpy = enthalpies[-1]
            energy_per_atom = (enthalpy * meV_CONVERSION_FACTOR) / number_of_atoms
            stoichiometry = self._calculate_stoichiometry(atom_counts)

            return {
                'density': density,
                'energy_per_atom': energy_per_atom,
                'formula_units': self._get_gcd_from_atom_counts(atom_counts),
                'stoichiometry': stoichiometry,
            }
        except Exception as e:
            raise Exception(f"Error parsing {file_path}: {e}")

    def parse_res_file(self, file_path: Path) -> Dict[str, Any]:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                lines = f.readlines()

        if not lines:
            raise ValueError("Empty file")

        first_line = lines[0].strip().split()
        if len(first_line) < 5 or first_line[0] != "TITL":
            raise ValueError(f"Invalid TITL line: {lines[0].strip()}")

        try:
            energy = float(first_line[4])
            if not (-100000 < energy < -1000):
                print(f"Warning: Unusual energy value {energy} eV in {file_path}")
                print(first_line)
                try:
                    energy = float(first_line[5])
                except (ValueError, IndexError):
                    raise ValueError(f"Invalid energy value in TITL line: {first_line[5]}")
        except ValueError:
            raise ValueError(f"Could not extract energy from TITL line: {first_line[4]}")

        cell_line = None
        for line in lines:
            if line.startswith("CELL"):
                cell_line = line.strip().split()
                break

        if not cell_line or len(cell_line) < 8:
            raise ValueError("CELL line not found or invalid")

        try:
            a, b, c = map(float, cell_line[2:5])
            alpha, beta, gamma = map(float, cell_line[5:8])
            if not all(0.1 < param < 100 for param in [a, b, c]):
                raise ValueError(f"Invalid cell lengths: a={a}, b={b}, c={c}")
            if not all(10 < angle < 170 for angle in [alpha, beta, gamma]):
                raise ValueError(f"Invalid cell angles: α={alpha}, β={beta}, γ={gamma}")
        except ValueError as e:
            raise ValueError(f"Invalid cell parameters in CELL line: {cell_line}, error: {e}")

        sfac_elements = []
        for line in lines:
            if line.startswith("SFAC"):
                parts = line.strip().split()[1:]
                sfac_elements = [elem.strip() for elem in parts if elem.strip()]
                break

        atom_counts = Counter()
        positions = []

        for line in lines:
            line = line.strip()
            if not line or line.startswith('!'):
                continue

            parts = line.split()
            if not parts or parts[0] in ['TITL', 'CELL', 'LATT', 'SYMM', 'SFAC', 'UNIT', 'END', 'HKLF']:
                continue

            if len(parts) >= 5:
                atom_name = parts[0]
                element = None
                clean_name = atom_name.strip('0123456789')

                if clean_name in atomic_numbers:
                    element = clean_name
                else:
                    for i in [2, 1]:
                        test_elem = clean_name[:i]
                        if test_elem in atomic_numbers:
                            element = test_elem
                            break

                if not element and len(parts) >= 6 and sfac_elements:
                    try:
                        sfac_num = int(float(parts[1]))
                        if 1 <= sfac_num <= len(sfac_elements):
                            element = sfac_elements[sfac_num - 1]
                    except (ValueError, IndexError):
                        pass

                if element and element in atomic_numbers:
                    try:
                        x, y, z = map(float, parts[2:5])
                        if -2 <= x <= 2 and -2 <= y <= 2 and -2 <= z <= 2:
                            occupancy = 1.0
                            if len(parts) >= 6:
                                try:
                                    occ_val = float(parts[5])
                                    if 0 < occ_val <= 1:
                                        occupancy = occ_val
                                    else:
                                        print(f"Warning: Invalid occupancy {occ_val} for atom {atom_name} in {file_path}")
                                except ValueError:
                                    pass
                            atom_counts[element] += occupancy
                            positions.append([x, y, z])
                    except ValueError:
                        continue

        if not atom_counts:
            raise ValueError("No valid atoms found in file")

        rounded_counts = Counter()
        for element, count in atom_counts.items():
            if count <= 0:
                print(f"Warning: Non-positive atom count {count} for {element} in {file_path}")
                continue
            rounded_counts[element] = max(1, round(count))

        atom_counts = rounded_counts
        number_of_atoms = sum(atom_counts.values())
        if number_of_atoms == 0:
            raise ValueError("No atoms with positive counts found")

        alpha_rad = np.radians(alpha)
        beta_rad = np.radians(beta)
        gamma_rad = np.radians(gamma)

        cos_alpha = np.cos(alpha_rad)
        cos_beta = np.cos(beta_rad)
        cos_gamma = np.cos(gamma_rad)

        volume = a * b * c * np.sqrt(
            1 + 2*cos_alpha*cos_beta*cos_gamma - cos_alpha**2 - cos_beta**2 - cos_gamma**2
        )
        if volume <= 0:
            raise ValueError(f"Invalid cell volume: {volume}")

        if volume > 100000:
            print(f"Warning: Very large cell volume {volume:.2f} Å in {file_path}")

        total_mass = sum(self._get_atomic_mass(element) * count for element, count in atom_counts.items())
        density = (total_mass / volume) * DENSITY_CONVERSION_FACTOR
        energy_per_atom = (energy * meV_CONVERSION_FACTOR) / number_of_atoms
        stoichiometry = self._calculate_stoichiometry(atom_counts)
        formula_units = self._get_gcd_from_atom_counts(atom_counts)

        base_cif = file_path.with_suffix('.cif')
        out_cif = file_path.with_name(file_path.stem + '-out.cif')

        if not base_cif.exists() and not out_cif.exists():
            try:
                symbols = []
                coords = []
                for element, count in atom_counts.items():
                    for i in range(int(count)):
                        if len(coords) < len(positions):
                            symbols.append(element)
                            coords.append(positions[len(coords)])

                if symbols and coords:
                    atoms = Atoms(
                        symbols=symbols,
                        scaled_positions=coords,
                        cell=cellpar_to_cell([a, b, c, alpha, beta, gamma]),
                        pbc=True
                    )
                    io.write(base_cif, atoms, format='cif')
            except Exception as e:
                print(f"Error writing CIF file for {file_path}: {e}")
                self.failed_cif_files.append(file_path)

        return {
            'density': density,
            'energy_per_atom': energy_per_atom,
            'formula_units': formula_units,
            'stoichiometry': stoichiometry,
        }

    def apply_structural_filters(self, file_path: Path) -> bool:
        try:
            active_filters = [
                self.config.apply_cyanurate_filter,
                self.config.apply_keep_octahedral,
                self.config.apply_keep_tetrahedral,
                self.config.apply_keep_layer,
                self.config.apply_keep_chain,
                self.config.apply_InN6_InS6_structure,
            ]

            if not any(active_filters):
                return False

            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()

                with tempfile.NamedTemporaryFile(mode='w+', suffix='.res', delete=False) as tmp:
                    tmp.write(content)
                    tmp_path = tmp.name

                try:
                    atoms = read(tmp_path, format='res')
                finally:
                    os.unlink(tmp_path)
            except Exception:
                return False

            required_cutoffs = set()
            if self.config.apply_cyanurate_filter:
                required_cutoffs.add(1.8)
            if self.config.apply_keep_octahedral or self.config.apply_keep_tetrahedral:
                required_cutoffs.add(3.0)
            if self.config.apply_keep_layer or self.config.apply_keep_chain:
                required_cutoffs.add(2.8)
            if self.config.apply_InN6_InS6_structure:
                required_cutoffs.add(3.0)

            cutoff_map = {}
            for cutoff in required_cutoffs:
                cutoff_map[cutoff] = self._get_cached_neighbors(atoms, cutoff)

            if self.config.apply_cyanurate_filter:
                symbols = atoms.get_chemical_symbols()
                if 'C' in symbols and self._has_cyanurate_structure(atoms, cutoff_map[1.8]):
                    return True

            if self.config.apply_keep_octahedral:
                symbols = atoms.get_chemical_symbols()
                if 'In' in symbols and not self._has_octahedral_indium(atoms, cutoff_map[3.0]):
                    return True

            if self.config.apply_InN6_InS6_structure:
                symbols = atoms.get_chemical_symbols()
                if 'In' in symbols and not self._has_InN6_InS6_structure(atoms, cutoff_map[3.0]):
                    return True

            return False
        except Exception as e:
            print(f"Error filtering {file_path}: {e}")
            return False

    def _has_cyanurate_structure(self, atoms, neighbors) -> bool:
        try:
            symbols = atoms.get_chemical_symbols()
            carbon_indices = [i for i, sym in enumerate(symbols) if sym == 'C']
            if not carbon_indices:
                return False

            i_array = neighbors['i']
            if len(i_array) == 0:
                return False

            carbon_coords = np.bincount(i_array[np.isin(i_array, carbon_indices)], minlength=len(symbols))
            return bool(np.any(carbon_coords[carbon_indices] > 2))
        except Exception:
            return False

    def _has_octahedral_indium(self, atoms, neighbors) -> bool:
        try:
            symbols = np.array(atoms.get_chemical_symbols())
            indium_mask = symbols == 'In'
            if not np.any(indium_mask):
                return False

            i_array = neighbors['i']
            if len(i_array) == 0:
                return False

            indium_indices = np.where(indium_mask)[0]
            neighbor_symbols = symbols[neighbors['j']]
            ns_mask = (neighbor_symbols == 'N') | (neighbor_symbols == 'S')
            coordination = np.bincount(i_array[ns_mask], minlength=len(symbols))
            return bool(np.all(coordination[indium_indices] == 6))
        except Exception:
            return False

    def _has_InN6_InS6_structure(self, atoms, neighbors) -> bool:
        try:
            symbols = np.array(atoms.get_chemical_symbols())
            indium_indices = np.where(symbols == 'In')[0]
            if len(indium_indices) == 0:
                return False

            i_array = neighbors['i']
            if len(i_array) == 0:
                return False

            for idx in indium_indices:
                nearby = np.where(i_array == idx)[0]
                if len(nearby) == 0:
                    continue
                neighbor_indices = neighbors['j'][nearby]
                neighbor_symbols = symbols[neighbor_indices]
                if np.count_nonzero(neighbor_symbols == 'N') == 6:
                    return True
                if np.count_nonzero(neighbor_symbols == 'S') == 6:
                    return True
            return False
        except Exception:
            return False

    def process_single_file(self, file_path: Path) -> Tuple[Optional[Tuple], float]:
        start_time = time.time()
        try:
            if self.apply_structural_filters(file_path):
                return None, time.time() - start_time

            if not file_path.with_suffix('.cif').exists() and not file_path.with_name(file_path.stem + '-out.cif').exists():
                self.create_cif_from_file(file_path)

            if file_path.suffix == '.castep':
                data = self.parse_castep_file(file_path)
            else:
                data = self.parse_res_file(file_path)

            if not all(key in data for key in ['density', 'energy_per_atom', 'formula_units', 'stoichiometry']):
                raise ValueError("Missing required data fields")

            if not isinstance(data['density'], (int, float)) or not isinstance(data['energy_per_atom'], (int, float)):
                raise ValueError("Invalid numeric data")

            if data['formula_units'] <= 0:
                raise ValueError("Invalid formula units")

            result = (
                file_path,
                data['density'],
                data['energy_per_atom'],
                data['formula_units'],
                data['stoichiometry']
            )
            return result, time.time() - start_time

        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None, time.time() - start_time

    def copy_file_safe(self, src: Path, dst: Path) -> bool:
        try:
            shutil.copy2(src, dst)
            return True
        except Exception as e:
            print(f"Copy failed for {src}: {e}")
            return False

    def densify_polyline_xy(self, xv, yv, N):
        xv = np.asarray(xv, dtype=float)
        yv = np.asarray(yv, dtype=float)

        order = np.argsort(xv)
        xv = xv[order]
        yv = yv[order]

        x_dense = np.linspace(xv[0], xv[-1], N)
        x_all = np.unique(np.concatenate([x_dense, xv]))
        y_all = np.interp(x_all, xv, yv)

        return x_all, y_all

    def Create_convex_hull(self, densities: np.ndarray, energies: np.ndarray):
        """Create the lower leading-edge envelope, tethered to the graph edges.

        The boundary should run from the left edge to the right edge without looping
        back on itself. To enforce that, we add explicit edge anchors and then build
        the monotone lower hull from left to right using the real data only.
        """
        densities = np.asarray(densities, dtype=float)
        energies = np.asarray(energies, dtype=float)

        valid = np.isfinite(densities) & np.isfinite(energies)
        densities = densities[valid]
        energies = energies[valid]

        if densities.size == 0:
            return np.array([], dtype=float), np.array([], dtype=float)
        if densities.size == 1:
            return np.array([energies[0], energies[0]], dtype=float), np.array([densities[0], densities[0]], dtype=float)

        x_min = densities.min()
        x_max = densities.max()
        y_max = energies.max()
        pad_x = max(0.05, 0.05 * (x_max - x_min)) if x_max > x_min else 0.05
        pad_y = max(10.0, 0.05 * abs(y_max))

        left_anchor = np.array([x_min - pad_x, y_max + pad_y], dtype=float)
        right_anchor = np.array([x_max + pad_x, y_max + pad_y], dtype=float)

        unique_densities = np.unique(densities)
        min_energies = np.array([
            energies[densities == density].min() for density in unique_densities
        ], dtype=float)
        points = np.column_stack((unique_densities, min_energies))
        points = np.vstack([points, left_anchor, right_anchor])

        ordered = points[np.lexsort((points[:, 1], points[:, 0]))]
        lower = []
        for point in ordered:
            while len(lower) >= 2:
                a = lower[-2]
                b = lower[-1]
                cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
                if cross <= 0:
                    lower.pop()
                else:
                    break
            lower.append(point)

        lower = np.asarray(lower, dtype=float)
        lower = lower[np.argsort(lower[:, 0])]

        x_dense = np.linspace(lower[:, 0].min(), lower[:, 0].max(), max(200, len(lower) * 10))
        y_dense = np.interp(x_dense, lower[:, 0], lower[:, 1])
        return y_dense, x_dense
    
    def save_low_energy_files(self, folder: Path, file_names: np.ndarray, relative_energies: np.ndarray, densities: np.ndarray) -> None:
        low_energy_folder = folder.parent / "low_energies_from_plot"
        low_energy_folder.mkdir(exist_ok=True)

        hull_energies, hull_densities = self.Create_convex_hull(densities, relative_energies)
        hull_energies = hull_energies + LOW_ENERGY_THRESHOLD
        y_line_at_points = np.interp(densities, hull_densities, hull_energies)
        low_mask = (relative_energies <= y_line_at_points) & (relative_energies <= 100)
        low_indices = np.where(low_mask)[0]

        for idx in low_indices:
            src_res = file_names[idx]
            self.copy_file_safe(src_res, low_energy_folder / src_res.name)
            cif_file = src_res.with_suffix('.cif')
            if cif_file.exists():
                self.copy_file_safe(cif_file, low_energy_folder / cif_file.name)

    def clear_caches(self):
        self._structure_cache.clear()
        self._neighbor_cache.clear()

    def process_folder(self, folder: Path) -> Tuple[np.ndarray, ...]:
        res_files = []
        for pattern in ['*.res', '*.RES']:
            res_files.extend(list(folder.rglob(pattern)))

        seen = set()
        unique_files = []
        for f in res_files:
            if f not in seen:
                seen.add(f)
                unique_files.append(f)
        res_files = unique_files

        if not res_files:
            print("No .res files found!")
            return tuple()

        if any([
            self.config.apply_cyanurate_filter,
            self.config.apply_keep_octahedral,
            self.config.apply_keep_tetrahedral,
            self.config.apply_keep_layer,
            self.config.apply_keep_chain,
            self.config.apply_InN6_InS6_structure,
        ]):
            print("Pre-filtering files...")
            filtered_files = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, MAX_WORKERS)) as executor:
                filter_futures = {executor.submit(self.apply_structural_filters, f): f for f in res_files}
                for future in tqdm(concurrent.futures.as_completed(filter_futures), total=len(filter_futures), desc="Filtering files"):
                    file_path = filter_futures[future]
                    try:
                        is_filtered = future.result()
                        if not is_filtered:
                            filtered_files.append(file_path)
                    except Exception:
                        filtered_files.append(file_path)
            res_files = filtered_files
            if len(self._structure_cache) > 100:
                self.clear_caches()

        if not res_files:
            print("All files were filtered out!")
            return tuple()

        results = []
        times = []
        failed_files = []
        process_fn = partial(self.process_single_file)
        total_start = time.time()

        batch_size = min(1000, len(res_files))
        for batch_start in range(0, len(res_files), batch_size):
            batch_end = min(batch_start + batch_size, len(res_files))
            batch_files = res_files[batch_start:batch_end]

            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = [executor.submit(process_fn, file_path) for file_path in batch_files]
                for i, future in enumerate(tqdm(concurrent.futures.as_completed(futures), total=len(batch_files), desc="Processing batch")):
                    result, duration = future.result()
                    if result is None:
                        failed_files.append(batch_files[i])
                        continue
                    results.append(result)
                    times.append(duration)

            if len(self._structure_cache) > 500:
                self.clear_caches()

        total_duration = time.time() - total_start
        print(f"Successfully processed: {len(results)} files")
        print(f"Failed to process: {len(failed_files)} files")

        if not results:
            print("No valid data processed.")
            return tuple()

        self._print_processing_stats(len(results), total_duration, times)
        self.clear_caches()

        file_names, densities, energies, formula_units, stoichiometries = zip(*results)
        file_names = np.array(file_names, dtype='object')
        densities = np.array(densities, dtype='float64')
        energies = np.array(energies, dtype='float64')
        formula_units = np.array(formula_units, dtype='int32')
        stoichiometries = np.array(stoichiometries, dtype='object')

        if self.config.relative_energies_on:
            min_energy = energies.min()
            relative_energies = energies - min_energy

            if self.config.do_low_energy_file:
                self.save_low_energy_files(folder, file_names, relative_energies, densities)
            return file_names, densities, relative_energies, formula_units, stoichiometries
        else:
            if self.config.do_low_energy_file:
                self.save_low_energy_files(folder, file_names, energies, densities)
            return file_names, densities, energies, formula_units, stoichiometries

    def save_filtered_files(self, folder: Path, file_names: np.ndarray, output_suffix: str = "_filtered") -> Path:
        source_folder = Path(folder)
        output_folder = source_folder.parent / f"{source_folder.name}{output_suffix}"
        output_folder.mkdir(parents=True, exist_ok=True)

        for cached_file in output_folder.iterdir():
            if cached_file.is_file() and cached_file.suffix.lower() in {".res", ".cif"}:
                cached_file.unlink()

        copied = 0
        for file_path in file_names:
            source_file = Path(file_path)
            shutil.copy2(source_file, output_folder / source_file.name)
            copied += 1

            for cif_file in (
                source_file.with_suffix(".cif"),
                source_file.with_name(source_file.stem + "-out.cif"),
            ):
                if cif_file.exists():
                    shutil.copy2(cif_file, output_folder / cif_file.name)

        print(f"Saved {copied} filter-passing files to: {output_folder}")
        return output_folder

    def process_multiple_folders(self, folders: List[Path]) -> Dict[str, Tuple[np.ndarray, ...]]:
        if not folders:
            print("No folders provided!")
            return {}

        folder_results = {}
        all_energies = []

        for folder in folders:
            result = self.process_folder(folder)
            if result:
                folder_name = folder.name
                folder_results[folder_name] = result
                _, _, energies, _, _ = result
                all_energies.extend(energies)

        if not folder_results:
            print("No valid data processed from any folder!")
            return {}

        global_min_energy = min(all_energies)
        final_results = {}

        for folder_name, (file_names, densities, energies, formula_units, stoichiometries) in folder_results.items():
            if self.config.relative_energies_on:
                relative_energies = energies - global_min_energy
                if self.config.do_low_energy_file:
                    folder_path = Path(file_names[0]).parent
                    while folder_path.name != folder_name and folder_path.parent != folder_path:
                        folder_path = folder_path.parent
                    self.save_low_energy_files(folder_path, file_names, relative_energies, densities)
                final_results[folder_name] = (file_names, densities, relative_energies, formula_units, stoichiometries)
            else:
                if self.config.do_low_energy_file:
                    folder_path = Path(file_names[0]).parent
                    while folder_path.name != folder_name and folder_path.parent != folder_path:
                        folder_path = folder_path.parent
                    self.save_low_energy_files(folder_path, file_names, energies, densities)
                final_results[folder_name] = (file_names, densities, energies, formula_units, stoichiometries)

        return final_results

    def _print_processing_stats(self, num_files: int, total_duration: float, times: List[float]) -> None:
        avg_time = sum(times) / len(times) if times else 0
        print(f"\n✅ Processed {num_files} files")
        print(f"⏱️ Total time: {total_duration:.2f} seconds")
        print(f"⏱️ Average time per file: {avg_time:.3f} seconds")
        print(f"⏱️ Files per second: {num_files / total_duration:.2f}")

    def create_interactive_plot(self, file_names: np.ndarray, energies: np.ndarray, 
                                densities: np.ndarray, formula_units: np.ndarray, 
                                stoichiometries: np.ndarray) -> None:
            """Create interactive plot with corrected hover labels"""
            # Create marker mapping
            unique_stoichiometries = sorted(set(stoichiometries))
            stoich_to_marker = {stoich: next(self.marker_cycle) for stoich in unique_stoichiometries}
            
            # Group data
            fu_labels = np.array([
                fu if fu in self.fu_to_color else 'other' 
                for fu in formula_units
            ])
            
            group_keys = np.array([f"{s}_{fu}" for s, fu in zip(stoichiometries, fu_labels)])
            unique_groups = np.unique(group_keys)
            
            grouped = {}
            for group in unique_groups:
                mask = group_keys == group
                indices = np.where(mask)[0]
                stoich, fu_label = group.rsplit('_', 1)
                grouped[(stoich, fu_label)] = indices
            
            hull_energies, hull_densities = self.Create_convex_hull(densities=densities, energies=energies)
            possible_energies= hull_energies+30
    
    
            # Create plot
            fig, ax = plt.subplots(figsize=(10, 6))
            plt.subplots_adjust(right=0.75)
            
            scatter_points = []
            ax.plot(hull_densities, hull_energies, label= 'leading edge', c='k', linestyle= '--')
            ax.plot(hull_densities, possible_energies, label= '30 meV/atom above leading edge', c='r', linestyle= '--')
            for (stoich, fu_label), idxs in grouped.items():
                marker = stoich_to_marker[stoich]
                if fu_label == 'Filtered out':
                    color = self.fu_to_color['Filtered out']
                else:
                    try:
                        fu_int = int(fu_label)
                        color = self.fu_to_color.get(fu_int, self.fu_to_color['other'])
                    except ValueError:
                        color = self.fu_to_color['other']
                alpha = 0.8 if fu_label != 'Filtered out' else 0.5
                size = 60 if fu_label != 'Filtered out' else 30
                sc = ax.scatter(
                    densities[idxs], energies[idxs],
                    marker=marker, color=color, alpha=alpha,
                    label=f"{stoich} | {fu_label} FU", picker=True, s=size ,edgecolors='black', linewidth=0.5
                )
                scatter_points.append((sc, idxs))
            
            # Add legend
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(
                by_label.values(), by_label.keys(),
                loc='upper left', bbox_to_anchor=(1.05, 1),
                title="Stoichiometry | F.U."
            )
            
            # Set labels with correct energy type
            ax.set_xlabel('Density (g/cm³)')
            ylabel = ('Relative energy (meV/atom)' if self.config.relative_energies_on 
                    else 'Energy per atom (meV/atom)')
            ax.set_ylabel(ylabel)
            
            # Add interactivity with corrected labels
            self._add_plot_interactivity(fig, ax, scatter_points, file_names, 
                                            densities, energies, stoichiometries, fu_labels)
            
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0,4)
            ax.set_ylim(min(energies)-10, max(energies)+10)
            plt.tight_layout()
            plt.show()

    def create_comparison_plot(self,
                        file_names_1: np.ndarray, energies_1: np.ndarray,
                        densities_1: np.ndarray, formula_units_1: np.ndarray,
                        stoichiometries_1: np.ndarray,
                        file_names_2: np.ndarray, energies_2: np.ndarray,
                        densities_2: np.ndarray, formula_units_2: np.ndarray,
                        stoichiometries_2: np.ndarray) -> None:
        all_stoichiometries = sorted(set(list(stoichiometries_1) + list(stoichiometries_2)))
        stoich_to_marker = {stoich: next(self.marker_cycle) for stoich in all_stoichiometries}
        fig, ax = plt.subplots(figsize=(12, 7))
        plt.subplots_adjust(right=0.75)

        fu_labels_1 = np.array([fu if fu in self.fu_to_color else 'other' for fu in formula_units_1])
        group_keys_1 = np.array([f"{s}_{fu}" for s, fu in zip(stoichiometries_1, fu_labels_1)])
        unique_groups_1 = np.unique(group_keys_1)
        grouped_1 = {}

        for group in unique_groups_1:
            mask = group_keys_1 == group
            indices = np.where(mask)[0]
            stoich, fu_label = group.rsplit('_', 1)
            grouped_1[(stoich, fu_label)] = indices

        for (stoich, fu_label), idxs in grouped_1.items():
            marker = stoich_to_marker[stoich]
            try:
                fu_int = int(fu_label)
                color = self.fu_to_color.get(fu_int, self.fu_to_color['other'])
            except ValueError:
                color = self.fu_to_color['other']
            ax.scatter(densities_1[idxs], energies_1[idxs], marker=marker, color=color, alpha=0.8, label=f"{stoich} | {fu_label} FU | Set 1", picker=True, s=60, edgecolors='black', linewidth=0.5)

        fu_labels_2 = np.array([fu if fu in self.fu_to_color else 'other' for fu in formula_units_2])
        group_keys_2 = np.array([f"{s}_{fu}" for s, fu in zip(stoichiometries_2, fu_labels_2)])
        unique_groups_2 = np.unique(group_keys_2)
        grouped_2 = {}

        for group in unique_groups_2:
            mask = group_keys_2 == group
            indices = np.where(mask)[0]
            stoich, fu_label = group.rsplit('_', 1)
            grouped_2[(stoich, fu_label)] = indices

        for (stoich, fu_label), idxs in grouped_2.items():
            marker = stoich_to_marker[stoich]
            try:
                fu_int = int(fu_label)
                color = self.fu_to_color.get(fu_int, self.fu_to_color['other'])
            except ValueError:
                color = self.fu_to_color['other']
            ax.scatter(densities_2[idxs], energies_2[idxs], marker=marker, facecolors='none', edgecolors=color, alpha=0.8, label=f"{stoich} | {fu_label} FU | Set 2", picker=True, s=60, linewidth=2)

        basenames_1 = {Path(path_obj).name: (densities_1[i], energies_1[i]) for i, path_obj in enumerate(file_names_1)}
        basenames_2 = {Path(path_obj).name: (densities_2[i], energies_2[i]) for i, path_obj in enumerate(file_names_2)}
        matching_files = set(basenames_1.keys()) & set(basenames_2.keys())

        for filename in matching_files:
            x1, y1 = basenames_1[filename]
            x2, y2 = basenames_2[filename]
            distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            if distance > 0.01:
                ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color='gray', alpha=0.8, lw=1.5, connectionstyle='arc3,rad=0'))

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1.05, 1), title='Stoichiometry | F.U.')
        ax.set_xlabel('Density (g/cm³)')
        ylabel = ('Relative energy (meV/atom)' if self.config.relative_energies_on else 'Energy per atom (meV/atom)')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    def _add_plot_interactivity(self, fig, ax, scatter_points, file_names, 
                                 densities, energies, stoichiometries, fu_labels):
        """Fixed interactivity with correct energy labels"""
        # Determine energy label based on configuration
        energy_label = "Relative E" if self.config.relative_energies_on else "E"
        
        # Pre-compute hover labels with correct energy values
        hover_labels = [
            f"{p.name}\nρ = {d:.2f} g/cm³\n{energy_label} = {e:.4f} meV/atom\n{st} | {fu} FU"
            for p, d, e, st, fu in zip(file_names, densities, energies, 
                                    stoichiometries, fu_labels)
        ]
        
        annot = ax.annotate("", xy=(0, 0), xytext=(-40, 10), 
                        textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w", alpha=0.9),
                        arrowprops=dict(arrowstyle="->"))
        annot.set_visible(False)
    
        def update_annot(ind):
            idx = ind["ind"][0]
            annot.xy = (densities[idx], energies[idx])
            annot.set_text(hover_labels[idx])
        
        def on_motion(event):
            if event.inaxes == ax:
                found_point = False
                for sc, idxs in scatter_points:
                    cont, ind = sc.contains(event)
                    if cont:
                        global_idx = idxs[ind['ind'][0]]
                        update_annot({'ind': [global_idx]})
                        annot.set_visible(True)
                        fig.canvas.draw_idle()
                        found_point = True
                        break
                
                if not found_point and annot.get_visible():
                    annot.set_visible(False)
                    fig.canvas.draw_idle()
            else:
                if annot.get_visible():
                    annot.set_visible(False)
                    fig.canvas.draw_idle()
        
        fig.canvas.mpl_connect("motion_notify_event", on_motion)
        
        # Add other interactive features
        self._add_search_widget(fig, ax, densities, energies, stoichiometries, file_names)
        self._add_vesta_functionality(fig, ax, scatter_points, file_names)
    
    def _add_search_widget(self, fig, ax, densities, energies, stoichiometries, file_names):
        """Add search widget functionality"""
        search_box = widgets.Text(
            value='',
            placeholder='Enter filename or stoichiometry',
            description='Search:',
            disabled=False
        )
        display(search_box)
        
        highlight_scatter = [None]
        
        def search_and_highlight(change):
            term = change['new'].strip().lower()
            if highlight_scatter[0]:
                highlight_scatter[0].remove()
                highlight_scatter[0] = None
            
            if not term:
                fig.canvas.draw_idle()
                return
            
            # More efficient search
            matches = []
            
            # First try exact stoichiometry match
            for i, stoich in enumerate(stoichiometries):
                if term == stoich.lower():
                    matches.append(i)
            
            # If no exact matches, try partial matches
            if not matches:
                for i, (fname, stoich) in enumerate(zip(file_names, stoichiometries)):
                    if term in str(fname).lower() or term in stoich.lower():
                        matches.append(i)
            
            if matches:
                x = densities[matches]
                y = energies[matches]
                highlight_scatter[0] = ax.scatter(
                    x, y, s=200, facecolors='none',
                    edgecolors='orange', linewidths=2, label='Search Result'
                )
                fig.canvas.draw_idle()
        
        search_box.observe(search_and_highlight, names='value')
    
    def _add_vesta_functionality(self, fig, ax, scatter_points, file_names):
        """Add double-click to open in VESTA functionality"""
        def on_click(event):
            if event.inaxes != ax or not event.dblclick:
                return
            
            for sc, idxs in scatter_points:
                contains, attr = sc.contains(event)
                if contains:
                    ind = attr['ind'][0]
                    global_idx = idxs[ind]
                    
                    # Try both .cif and -out.cif files
                    cif_path = file_names[global_idx].with_suffix('.cif')
                    out_cif_path = file_names[global_idx].with_name(
                        file_names[global_idx].stem + '-out.cif'
                    )
                    
                    # Check which CIF file exists
                    if out_cif_path.exists():
                        target_cif = out_cif_path
                    elif cif_path.exists():
                        target_cif = cif_path
                    else:
                        print(f"No CIF file found for {file_names[global_idx]}")
                        return
                    
                    try:
                        subprocess.Popen([self.config.vesta_path, str(target_cif)])
                        print(f"Opened {target_cif} in VESTA")
                    except FileNotFoundError:
                        print(f"VESTA executable not found at: {self.config.vesta_path}")
                        print("Please check the VESTA path in the configuration.")
                    except Exception as e:
                        print(f"Error opening VESTA: {e}")
                    return
        
        fig.canvas.mpl_connect('button_press_event', on_click)

    def compute_filter_flags(self, atoms: Atoms) -> Dict[str, bool]:
        """Return the structural flags using the same cutoffs as the filters."""
        symbols = atoms.get_chemical_symbols()
        nb_c = self._get_cached_neighbors(atoms, 1.8)
        nb_indium = self._get_cached_neighbors(atoms, 3.0)
        return {
            'has_cyanurate_structure': 'C' in symbols and self._has_cyanurate_structure(atoms, nb_c),
            'has_octahedral_indium': 'In' in symbols and self._has_octahedral_indium(atoms, nb_indium),
            'has_InN6_InS6_structure': 'In' in symbols and self._has_InN6_InS6_structure(atoms, nb_indium),
        }

    def export_file_summary_csv(self, folder_path: str | Path, output_name: Optional[str] = None) -> Optional[Path]:
        """Export file metadata, structural flags, filter outcome, and low-energy status."""
        if not getattr(self.config, "export_csv_summary", False):
            return None

        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"Folder does not exist: {folder}")

        output_path = folder / (output_name or getattr(self.config, "csv_output_name", "file_summary.csv"))
        low_energy_dir = folder if folder.name == "low_energies_from_plot" \
            else folder.parent / "low_energies_from_plot"
        fieldnames = [
            'file_name', 'origin_of_structure', 'energy_per_atom', 'density',
            'formula_units', 'stoichiometry',
            'has_cyanurate_structure', 'has_octahedral_indium', 'has_InN6_InS6_structure',
            'excluded_by_current_filters', 'in_low_energy_folder', 'filter_flags',
        ]
        records, errors = [], []

        for file_path in sorted(folder.iterdir()):
            if not file_path.is_file() or file_path.suffix.lower() not in {'.res', '.castep'}:
                continue
            try:
                if file_path.suffix.lower() == '.castep':
                    data = self.parse_castep_file(file_path)
                else:
                    data = self.parse_res_file(file_path)

                atoms = self._get_cached_structure(file_path)
                if isinstance(atoms, list):
                    atoms = atoms[0] if atoms else None
                if atoms is None:
                    raise ValueError(f"Unable to calculate structural flags because the structure could not be read: {file_path}")
                flags = self.compute_filter_flags(atoms)

                name = file_path.stem.lower()
                if 'experimental' in name:
                    origin = 'Experimental'
                elif 'airss' in name and 'swap' in name:
                    origin = 'AIRSS/Swap'
                elif 'swap' in name:
                    origin = 'Swap'
                else:
                    origin = 'AIRSS'

                records.append({
                    'file_name': file_path.name,
                    'origin_of_structure': origin,
                    'energy_per_atom': data['energy_per_atom'],
                    'density': data['density'],
                    'formula_units': data['formula_units'],
                    'stoichiometry': data['stoichiometry'],
                    **flags,
                    'in_low_energy_folder': (low_energy_dir / file_path.name).exists(),
                })
            except NotImplementedError:
                raise
            except Exception as e:
                errors.append((file_path.name, str(e)))

        with output_path.open('w', newline='', encoding='utf-8') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

        print(f"Wrote {len(records)} rows to {output_path}")
        if errors:
            print(f"{len(errors)} files skipped:")
            for name, message in errors[:10]:
                print(f"  {name}: {message}")
        return output_path
