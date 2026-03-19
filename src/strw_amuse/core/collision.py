"""
General helper functions for AMUSE simulation.
"""

import logging

import numpy as np
from amuse.community.fi.interface import Fi
from amuse.datamodel import Particle, Particles
from amuse.datamodel.particle_attributes import bound_subset

# from amuse.io import write_set_to_file  # , read_set_from_file
from amuse.units import constants, nbody_system, units

# import os


# enable for individual run results inspection
# from ..utils.config import (
#     OUTPUT_DIR_COLLISIONS,
#     OUTPUT_DIR_COLLISIONS_DIAGNOSTICS,
# )

logger = logging.getLogger(__name__)

def create_mesa_sph_star(df, n_particles=10000, u_value=None, pos_unit=units.AU):
    """
    Convert a MESA radius/density profile DataFrame to a set of SPH particles.

    Parameters
    ----------
    df : pandas.DataFrame
        Must have columns 'r' (radius in Rsun) and 'rho' (density in g/cm^3).
    n_particles : int
        Number of SPH particles to generate.
    u_value : float or None
        Internal energy per unit mass (optional, not used in logic here).
    pos_unit : AMUSE unit
        Unit for output positions (optional, not used in logic here).

    Returns
    -------
    sph_particles : amuse.datamodel.Particles
        SPH particles with mass, position, and radius.
    """
    # Convert to AMUSE units
    r_profile = df['r'].values | units.RSun
    rho_profile = df['rho'].values | (units.g / units.cm**3)

    # Compute shell volumes and masses
    shell_edges = np.concatenate(([0], r_profile.value_in(units.RSun)))
    shell_edges = shell_edges | units.RSun
    shell_volumes = (4/3) * np.pi * (shell_edges[1:]**3 - shell_edges[:-1]**3)
    shell_masses = (rho_profile * shell_volumes).as_quantity_in(units.MSun)

    # Assign SPH particles to shells proportional to shell mass
    n_shells = len(shell_masses)
    shell_probs = shell_masses.value_in(units.MSun) / shell_masses.sum().value_in(units.MSun)
    n_particles_per_shell = np.random.multinomial(n_particles, shell_probs)

    # Generate SPH particles
    sph_particles = Particles()
    for i in range(n_shells):
        n_part = n_particles_per_shell[i]
        if n_part == 0:
            continue
        # Random radii within shell
        r_inner = shell_edges[i].value_in(units.RSun)
        r_outer = shell_edges[i+1].value_in(units.RSun)
        rand_radii = ((np.random.uniform(r_inner**3, r_outer**3, n_part))**(1/3)) | units.RSun

        # Random directions
        phi = np.random.uniform(0, 2*np.pi, n_part)
        costheta = np.random.uniform(-1, 1, n_part)
        theta = np.arccos(costheta)

        x = rand_radii * np.sin(theta) * np.cos(phi)
        y = rand_radii * np.sin(theta) * np.sin(phi)
        z = rand_radii * np.cos(theta)

        # Assign mass per particle in this shell
        mass_per_particle = shell_masses[i] / float(n_part)  # ensure scalar Quantity

        part = Particles(n_part)
        part.x = x
        part.y = y
        part.z = z
        part.mass = mass_per_particle  # AMUSE will broadcast scalar Quantity
        sph_particles.add_particles(part)

    # Ensure velocity attributes exist
    sph_particles.vx = 0.0 | units.kms
    sph_particles.vy = 0.0 | units.kms
    sph_particles.vz = 0.0 | units.kms
    # Ensure internal energy attribute exists (required by Fi)
    if u_value is None:
        # virial-ish estimate: u ~ 0.2 * G M / R  (units J/kg)
        # Estimate total mass and radius from the profile
        total_mass = sph_particles.total_mass()
        max_radius = sph_particles.position.lengths().max()
        u_est = 0.2 * (constants.G * total_mass / max_radius)
        sph_particles.u = u_est
    else:
        sph_particles.u = u_value
    return sph_particles

def create_sph_star(mass, radius, n_particles=10000, u_value=None, pos_unit=units.AU):
    """
    Create a uniform-density SPH star with safer defaults.
    mass, radius: AMUSE quantities
    pos_unit: coordinate unit for output positions
    """
    sph = Particles(n_particles)

    # set per-particle mass (AMUSE broadcasts quantity)
    sph.mass = mass / n_particles

    # sample radius uniformly in volume (keep units)
    # convert radius to meters for numpy sampling then reattach unit
    rng = np.random.default_rng(seed=42)
    r_vals = (radius.value_in(units.m) * rng.random(n_particles) ** (1 / 3)) | units.m
    theta = np.arccos(2.0 * rng.random(n_particles) - 1.0)
    phi = 2.0 * np.pi * rng.random(n_particles)

    x = r_vals * np.sin(theta) * np.cos(phi)
    y = r_vals * np.sin(theta) * np.sin(phi)
    z = r_vals * np.cos(theta)

    # attach coordinates in requested unit
    sph.x = x.in_(pos_unit)
    sph.y = y.in_(pos_unit)
    sph.z = z.in_(pos_unit)

    # velocities zero in star frame
    sph.vx = 0.0 | units.kms
    sph.vy = 0.0 | units.kms
    sph.vz = 0.0 | units.kms

    # internal energy estimate
    if u_value is None:
        # virial-ish estimate: u ~ 0.2 * G M / R  (units J/kg)
        u_est = 0.2 * (constants.G * mass / radius)
        sph.u = u_est
    else:
        sph.u = u_value

    # compute a mean inter-particle spacing in meters and set h_smooth to a safe fraction
    mean_sep = ((4 / 3.0) * np.pi * (radius.value_in(units.m) ** 3) / n_particles) ** (
        1 / 3
    ) | units.m
    # choose smoothing length ~ 1.2 * mean_sep (safe number of neighbors)
    sph.h_smooth = (1.2 * mean_sep).in_(pos_unit)

    return sph


def make_sph_from_two_stars(df1,df2, s1, s2, n_sph_per_star=100, u_value=None, pos_unit=units.AU):
    # df1, df2: MESA structure DataFrames for each star
    # s1, s2: AMUSE Particles with .position and .velocity

    sph1 = create_mesa_sph_star(
        df1,
        n_particles=n_sph_per_star,
        u_value=u_value,
        pos_unit=pos_unit,
    )
    sph2 = create_mesa_sph_star(
        df2,
        n_particles=n_sph_per_star,
        u_value=u_value,
        pos_unit=pos_unit,
    )

    # Shift to absolute positions
    sph1.x += s1.x.in_(pos_unit)
    sph1.y += s1.y.in_(pos_unit)
    sph1.z += s1.z.in_(pos_unit)
    sph2.x += s2.x.in_(pos_unit)
    sph2.y += s2.y.in_(pos_unit)
    sph2.z += s2.z.in_(pos_unit)

    # Shift velocities
    sph1.vx += s1.vx
    sph1.vy += s1.vy
    sph1.vz += s1.vz
    sph2.vx += s2.vx
    sph2.vy += s2.vy
    sph2.vz += s2.vz

    gas = Particles()
    gas.add_particles(sph1)
    gas.add_particles(sph2)
    return gas


def run_fi_collision(gas, t_end=0.1 | units.yr, min_mass=1e-6 | units.MSun, run_label="default"):
    """
    Run a Fi SPH collision for a set of particles.
    Writes diagnostics to OUTPUT_DIR_COLLISIONS_DIAGNOSTICS as an AMUSE file.
    Returns: (gas_out, diag_summary_dict)
    """

    # Filter low-mass particles
    gas = gas[gas.mass > min_mass]
    if len(gas) == 0:
        raise ValueError("All SPH particles filtered out due to low mass.")

    # Center SPH set at COM
    com_pos = gas.center_of_mass()
    com_vel = gas.center_of_mass_velocity()
    gas.position -= com_pos
    gas.velocity -= com_vel

    # Length scale for N-body conversion
    lengths = gas.position.lengths()
    length_scale = lengths.max()
    if length_scale < 1e-3 | units.AU:
        length_scale = 1e-3 | units.AU

    total_mass = gas.total_mass()
    converter = nbody_system.nbody_to_si(total_mass, length_scale)

    # --- Run Fi ---
    hydro = Fi(converter)
    hydro.gas_particles.add_particles(gas)
    hydro.parameters.timestep = 0.001 | units.yr
    hydro.parameters.verbosity = 2

    try:
        hydro.evolve_model(t_end)
    finally:
        gas_out = hydro.gas_particles.copy()
        hydro.stop()

    # Restore COM frame
    gas_out.position += com_pos
    gas_out.velocity += com_vel

    # --- Energies ---
    KE = gas_out.kinetic_energy()
    PE = gas_out.potential_energy()
    TE = KE + PE

    # --- Bound particles ---
    core = max(gas_out, key=lambda p: p.mass)
    bound_particles = bound_subset(
        gas_out,
        core=core,
        density_weighting_power=2,
        smoothing_length_squared=gas_out.h_smooth**2,
    )
    bound_fraction = len(bound_particles) / len(gas_out)

    # Angular momentum of bound remnant
    m = bound_particles.mass.value_in(units.kg)
    r = bound_particles.position.value_in(units.m)
    v = bound_particles.velocity.value_in(units.m / units.s)

    L_vec = np.sum(m[:, None] * np.cross(r, v), axis=0) | (units.kg * units.m**2 / units.s)

    r_rel = bound_particles.position - bound_particles.center_of_mass()
    I_cm = (bound_particles.mass * r_rel.lengths() ** 2).sum()
    omega = (L_vec.length() / I_cm).in_(1 / units.s)

    v_com = bound_particles.center_of_mass_velocity()
    v_mag = v_com.length()
    M_out = gas_out.total_mass()

    # --- Write diagnostics ---
    diag_particle = Particle()

    diag_particle.initial_mass = total_mass
    diag_particle.R_scale = length_scale
    diag_particle.N_sph = len(gas)
    diag_particle.final_mass = M_out
    diag_particle.KE = KE
    diag_particle.PE = PE
    diag_particle.TE = TE
    diag_particle.v_mag = v_mag
    diag_particle.bound_fraction = bound_fraction
    diag_particle.N_bound = len(bound_particles)
    diag_particle.Lx = L_vec[0]
    diag_particle.Ly = L_vec[1]
    diag_particle.Lz = L_vec[2]
    diag_particle.spin = omega

    diag_particles = Particles()
    diag_particles.add_particle(diag_particle)

    # file name
    # diag_filename = os.path.join(
    #     OUTPUT_DIR_COLLISIONS_DIAGNOSTICS, f"collision_diag_{run_label}.amuse"
    # )
    # write_set_to_file(diag_particles, diag_filename, "amuse", overwrite_file=True)

    return gas_out, omega, v_mag


def collision(df, key_i, key_j, n_collision, gravity, mesa, key_map, t, age, run_label=""):
    """
    Handle a single stellar collision using Fi SPH and produce a bound remnant.
    The remnant **replaces one of the colliding particles** in gravity.particles
    to preserve pre/post collision continuity.
    """
    # Ensure recent_pairs is initialized as a set
    if not hasattr(collision, "recent_pairs"):
        collision.recent_pairs = set()
    try:
        # --- fetch particles by key ---
        p_i = next((p for p in gravity.particles if p.key == key_i), None)
        p_j = next((p for p in gravity.particles if p.key == key_j), None)

        if p_i is None or p_j is None:
            return False, None, None, None

        # Prevent repeated collisions between the same pair
        pair = tuple(sorted((key_i, key_j)))
        if pair in collision.recent_pairs:
            print(f"Skipping repeated collision between {key_i} and {key_j}")
            return False, None, None, None
        if len(collision.recent_pairs) > 100:
            collision.recent_pairs.pop()
        collision.recent_pairs.add(pair)

        # Build SPH initial conditions
        colliders = Particles()
        colliders.add_particle(p_i.copy())
        colliders.add_particle(p_j.copy())
        print(f"Creating SPH initial conditions from colliders: {key_i}, {key_j}")
        # Map key to df index via mesa.particles
        try:
            idx_i = list(mesa.particles).index(key_map[key_i])
            idx_j = list(mesa.particles).index(key_map[key_j])
        except Exception as e:
            print(f"Could not map key to df index: {e}")
            return False, None, None, None
        df1 = df[idx_i]
        df2 = df[idx_j]

        sph = make_sph_from_two_stars(df1, df2, p_i, p_j, n_sph_per_star=500)

        pre_com_pos = (p_i.mass * p_i.position + p_j.mass * p_j.position) / (p_i.mass + p_j.mass)
        pre_com_vel = (p_i.mass * p_i.velocity + p_j.mass * p_j.velocity) / (p_i.mass + p_j.mass)

        sph.position -= sph.center_of_mass()
        sph.velocity -= sph.center_of_mass_velocity()

        print("Running Fi collision simulation...")
        gas_out, spin, v_mag = run_fi_collision(
            sph, t_end=0.1 | units.yr, run_label=f"{run_label}_collision{n_collision}"
        )
        print("Fi collision simulation completed.")

        r = gas_out.position - gas_out.center_of_mass()
        v = gas_out.velocity - gas_out.center_of_mass_velocity()
        r_mag = r.lengths()
        m_total = gas_out.total_mass()
        phi_pot = -(constants.G * m_total) / (r_mag + (1 | units.RSun))
        e_spec = 0.5 * v.lengths() ** 2 + phi_pot
        bound_mask = e_spec.value_in(units.m**2 / units.s**2) < 0.0

        if not np.any(bound_mask):
            # Destructive: remove both colliders
            remove_colliders(gravity, mesa, key_map, [key_i, key_j])
            return False, None, None, None

        bound_particles = gas_out[bound_mask]
        if len(bound_particles) == 0:
            print("No bound particles after collision: destructive event.")
            remove_colliders(gravity, mesa, key_map, [key_i, key_j])
            return False, None, None, None
        m_bound = bound_particles.total_mass()

        r_rel = bound_particles.position - bound_particles.center_of_mass()
        r_mag = r_rel.lengths()
        sorted_indices = np.argsort(r_mag.value_in(units.RSun))
        sorted_r = r_mag[sorted_indices]
        sorted_masses = bound_particles.mass[sorted_indices]
        cum_mass = np.cumsum(sorted_masses.value_in(units.MSun))
        target_mass = 0.5 * m_bound.value_in(units.MSun)
        idx_radius = np.searchsorted(cum_mass, target_mass)
        if idx_radius >= len(sorted_r):
            idx_radius = len(sorted_r) - 1
        remnant_radius = sorted_r[idx_radius]

        if m_bound <= (5 | units.MSun):
            print(f"Remnant mass {float(m_bound.in_(units.MSun)):.2f} Msun below threshold: destructive event.")
            # Destructive: remove both colliders
            remove_colliders(gravity, mesa, key_map, [key_i, key_j])
            return False, None, None, None

        # Bound remnant: update p_i, remove p_j only
        sph_com_vel_before_shift = gas_out.center_of_mass_velocity()
        remnant_vel = pre_com_vel + (
            bound_particles.center_of_mass_velocity() - sph_com_vel_before_shift
        )

        remnant_mass = m_bound
        remnant_pos = pre_com_pos
        remnant_vel = pre_com_vel + (
            bound_particles.center_of_mass_velocity() - gas_out.center_of_mass_velocity()
        )

        p_i.mass = remnant_mass
        p_i.radius = remnant_radius
        p_i.position = remnant_pos
        p_i.velocity = remnant_vel

        gravity.particles.remove_particle(p_j)
        gravity.recommit_particles()

        remnant_seba = Particle()
        remnant_seba.mass = remnant_mass
        remnant_seba.radius = remnant_radius
        remnant_seba.age = age + t
        mesa.particles.add_particle(remnant_seba)
        mesa.recommit_particles()
        key_map[p_i.key] = remnant_seba

        return True, p_i, spin, v_mag
    except Exception as e:
        import traceback
        print(f"Exception in collision: {e}")
        traceback.print_exc()
        return False, None, None, None


def remove_colliders(gravity, mesa, key_map, keys):
    """
    Remove colliders from gravity and SEBA by particle keys.
    Only removes particles if they exist.
    Returns: (True, removed_keys)
    """
    removed_keys = []

    # --- Gravity ---
    to_remove_grav = Particles()
    for k in keys:
        p = next((p for p in gravity.particles if p.key == k), None)
        if p is not None:
            to_remove_grav.add_particle(p)
            removed_keys.append(k)
            key_map.pop(k, None)
    if len(to_remove_grav) > 0:
        gravity.particles.remove_particles(to_remove_grav)
        gravity.recommit_particles()

    # --- SEBA ---
    to_remove_seba = Particles()
    for k in keys:
        s = key_map.get(k, None)
        if s is not None and s in mesa.particles:
            to_remove_seba.add_particle(s)
            key_map.pop(k, None)
        else:
            # fallback
            s = next((s for s in mesa.particles if getattr(s, "key", None) == k), None)
            if s is not None:
                to_remove_seba.add_particle(s)
                key_map.pop(k, None)
    if len(to_remove_seba) > 0:
        mesa.particles.remove_particles(to_remove_seba)
        mesa.recommit_particles()

    return True, removed_keys
