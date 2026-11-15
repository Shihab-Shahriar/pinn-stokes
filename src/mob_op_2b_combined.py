"""
Grand Mobility operator (M) using self and two body neural networks.


+ Only for sphere for now
+ O(N^2) complexity. 
+ Uses M_ij=RPY when distance(M_ij) > 6 for two body.
"""

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Rotation

from src.analysis_utils import quaternion_to_6d_batch
from src.model_archs import (
    SelfInteraction,
    TwoBodyCombined,
    TwoBodyProlate,
    TwoBodySphere,
    load_two_body_state,
)
from src.mfs_utils import min_distance_two_ellipsoids

import sys
import os

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(_REPO_ROOT, "utils"))

from benchmarks.cluster import reference_data_generation


# NOTE orientation[i] is always the rotation needed to convert z-axis to the 
# major axis of the particle. That is,
#   - from body->lab: orientation[i]
#   - from lab->body: orientation[i].inv()

# chatgpt
def compute_stokeslet_mobility(r_vec, viscosity):
    """
    Far-field Stokeslet (Oseen) tensor for a point-force approximation.
    Returns a 6×6 block with only the 3×3 force→velocity sub-block filled.
    """
    r = np.linalg.norm(r_vec)
    if r == 0:
        raise ValueError("Distance between particles must be non-zero.")
    r_hat = r_vec / r
    I3 = np.eye(3)
    M_tt = (I3 + np.outer(r_hat, r_hat)) / (8 * np.pi * viscosity * r)

    K = np.zeros((6, 6))
    K[:3, :3] = M_tt                # force → translational velocity
    # all other couplings are O(r⁻³) or higher → neglected here
    return K

def compute_rot_batch(rot_partial_flat):
    # from 6d to Rotation object
    N = rot_partial_flat.shape[0]
    R_partial = rot_partial_flat.reshape(N, 3, 2)
    R3 = np.cross(R_partial[:, :, 0], R_partial[:, :, 1])
    R_full = np.concatenate((R_partial, R3[:, :, np.newaxis]), axis=2)  # shape (N,3,3)
    #rotvecs = Rotation.from_matrix(R_full).as_rotvec()  # shape (N,3)
    return Rotation.from_matrix(R_full)

def rotate_forces_torques(forces_lab, torques_lab, rot, lab_to_body=True):
    """
    Rotate forces & torques.
    
    forces_lab, torques_lab, rotvec all have shape (N,3).
    """
    # Create a batch of Rotation objects from each rotvec
    #rot = Rotation.from_rotvec(rotvec)   # shape: (N,) - a stack of N rotations
    
    # 'inverse=True' rotates vectors *into* the body frame
    forces_body = rot.apply(forces_lab, inverse=lab_to_body)
    torques_body = rot.apply(torques_lab, inverse=lab_to_body)

    # rotate back for testing
    forces_back = rot.inv().apply(forces_body, inverse=not lab_to_body)
    torques_back = rot.inv().apply(torques_body, inverse=not lab_to_body)
    assert np.allclose(forces_back, forces_lab)
    assert np.allclose(torques_back, torques_lab)
    
    return forces_body, torques_body


class NNMob:
    """
    Forces and torque has to be converted to particle's body (i.e. local) frame
    for self interaction. For two body interaction, we need to rotate the forces
    """
    store_M = True  # keep the dense 6Nx6N diagnostics matrix on apply(); disable for large N

    def __init__(self, shape, self_nn_path, two_nn_path,
                 nn_only: bool = False,          
                 rpy_only: bool = False,         
                 switch_dist: float = 6.0):      # distance threshold
        assert not (nn_only and rpy_only), "`nn_only` and `rpy_only` are mutually exclusive."

        self.shape = shape
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        axes = {
            'sphere': [1.0, 1.0, 1.0],
            'prolateSpheroid': [1.0, 1.0, 3.0],
            'oblateSpheroid': [2.0, 2.0, 1.0],
        }
        self.abc = np.array(axes[shape], dtype=np.float64) 

        self.self_nn = self._load_self_model(self_nn_path)
        self.two_nn = self._load_two_body_model(two_nn_path)
        
        self.nn_only   = nn_only
        self.rpy_only  = rpy_only
        self.switch_dist = switch_dist  # distance at which we fall back to RPY


        # Sphere-only diagnostics simplifying assumptions
        if shape != 'sphere':
            print("Warning: current SPD diagnostics assume sphere-only; results may be invalid for non-spherical shapes.")

        self.M = None

    def _load_self_model(self, model_path):
        if model_path.endswith(".pt"):
            return torch.jit.load(model_path, map_location=self.device).eval()

        if model_path.endswith(".wt"):
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            model = SelfInteraction(input_dim=9).to(self.device)
            model.load_state_dict(state_dict)
            return model.eval()

        raise ValueError(
            f"Unsupported self model format for '{model_path}'. Expected '.pt' or '.wt'."
        )

    def _load_two_body_model(self, model_path):
        if model_path.endswith(".pt"):
            return torch.jit.load(model_path, map_location=self.device).eval()

        if model_path.endswith(".wt"):
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            if any(key.startswith("trunk.") for key in state_dict):
                return load_two_body_state(state_dict).to(self.device).eval()   # TwoBodyMLP
            if any(key.startswith("FtModel.") or key.startswith("FsModel.") for key in state_dict):
                model = TwoBodyCombined(input_dim=4).to(self.device)
            elif self.shape == "sphere":
                model = TwoBodySphere(input_dim=4).to(self.device)
            else:
                model = TwoBodyProlate(input_dim=4).to(self.device)
            model.load_state_dict(state_dict)
            return model.eval()

        raise ValueError(
            f"Unsupported two-body model format for '{model_path}'. Expected '.pt' or '.wt'."
        )

    def get_self_vel_analytical(self, orientations, force, mu):
        """
        force:  (B,6) = [Fx,Fy,Fz, Tx,Ty,Tz]
        returns (B,6) = [Ux,Uy,Uz, Ox,Oy,Oz]

        This only works for radius =1.0 sphere (llok at inv_8pi_mu_a3)
        """
        F = force[:, :3]
        T = force[:, 3:]
        inv_6pi_mu_a  = (1.0 / (6.0 * torch.pi * mu))
        inv_8pi_mu_a3 = (1.0 / (8.0 * torch.pi * mu))
        U = inv_6pi_mu_a  * F
        Omega = inv_8pi_mu_a3 * T
        return np.concatenate([U, Omega], axis=1)

    def _self_block_matrix(self, viscosity):
        """
        Build the 6x6 self-interaction mobility block M_ii for a unit-radius sphere.
        M_ii = diag((1/6πμ) I3, (1/8πμ) I3) when a = 1.
        Returns a numpy array of shape (6,6).
        """
        inv_6pi_mu_a = (1.0 / (6.0 * np.pi * viscosity))
        inv_8pi_mu_a3 = (1.0 / (8.0 * np.pi * viscosity))
        K = np.zeros((6, 6), dtype=float)
        K[:3, :3] = inv_6pi_mu_a * np.eye(3)
        K[3:, 3:] = inv_8pi_mu_a3 * np.eye(3)
        return K

    def get_self_vel(self, orientations, force, viscosity):
        N = len(orientations)
        assert force.shape == (len(orientations), 6)
        
        # source of a previous bug
        orient6d = quaternion_to_6d_batch(orientations)
        
        abc = np.repeat(self.abc[None, :], N, axis=0)
        input_self = np.concatenate((abc, orient6d), axis=1) # shape (N, 9)

        # Rotate forces and torques from lab to body frame
        f, t = rotate_forces_torques(force[:, :3], force[:, 3:], 
                                                        orientations, lab_to_body=True)
        force_body = np.concatenate((f, t), axis=1) # shape (N, 6)

        # Convert to tensors
        X_self = torch.tensor(input_self, dtype=torch.float32, device=self.device)
        force_tensor = torch.tensor(force_body, dtype=torch.float32, device=self.device)

        print("Sums of tensors going to NN:", X_self.sum(), force_tensor.sum())

        viscosity_tensor = torch.tensor(viscosity, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            v_self = self.self_nn.predict_velocity(X_self, force_tensor, viscosity_tensor).cpu().numpy()
        
        # Rotate the velocities back to the lab frame
        v_self[:, :3], v_self[:, 3:] = rotate_forces_torques(
                                        v_self[:, :3], v_self[:, 3:], 
                                        orientations, lab_to_body=False) #body to lab

        return v_self
    
    
    def compute_rpy_mobility(self, c2):
        from grpy_tensors import mu 
    
        c = np.array([[0.0, 0.0, 0.0], list(c2)])
        radii = np.array([1.0, 1.0])  # Example radii of the particles
        
        M = mu(c, radii,blockmatrix=True)
        res = M[:,:,0,1,:,:] #M_ji, not M_ij. (RT,TR components vary)
        K = np.zeros((6,6))
        K[:3,:3] = res[0,0]
        K[:3,3:] = res[0,1]
        K[3:,:3] = res[1,0]
        K[3:,3:] = res[1,1]

        return K

    def get_two_vel_rpy(self, pos, orientations, force):
        """
        Compute pairwise RPY velocity from all other particles (ignoring self-interaction).

        Parameters
        ----------
        pos : (N, 3) array
            Positions of N particles.
        orientations : (N, 3) array (or (N, 6) if including rotation)
            Unused here, but provided for future extension.
        force : (N, 6) array
            Force (F_x, F_y, F_z, torque_x, torque_y, torque_z) on each particle.

        Returns
        -------
        velocities : (N, 6) array
            The resulting velocity (v_x, v_y, v_z, ω_x, ω_y, ω_z) for each particle,
            summing contributions from all other particles only.
        """
        N = len(pos)
        velocities = np.zeros((N, 6), dtype=float)

        for i in range(N):
            for j in range(N):
                if i == j:
                    continue  # skip self-interaction

                c2 = pos[j] - pos[i]

                # Compute the 2-body mobility block: a 6x6 array
                # describing how j's force contributes to i's velocity
                K_ij = self.compute_rpy_mobility(c2)

                # Accumulate contribution from particle j's force
                velocities[i] += K_ij @ force[j]

        return velocities
                    

    def get_two_vel(self, pos, orientations, force, viscosity):
        """
        Assumptions: Particles don't already overlap.

        Features for NN are:
        ['center_x', 'center_y', 'center_z', 'dist', 'min_dist', 'quat_6d_1', 
        'quat_6d_2', 'quat_6d_3', 'quat_6d_4', 'quat_6d_5', 'quat_6d_6']
        """
        N = len(orientations)

        #print("for N=", N)
        assert pos.shape == (len(orientations), 3)
        assert force.shape == (len(orientations), 6)

        velocities = np.zeros((N, 6))
        # For SPD diagnostic:
        # - sum of spectral norms of off-diagonal two-body blocks M_ij per target t
        # - sum of diagonal corrections from NN per neighbor: M_s^(t,neighbor) added to M_tt
        # offdiag_spectral_sum = np.zeros(N, dtype=float)
        # diag_ms_sum = np.zeros((N, 6, 6), dtype=float)

        rpy_freq = []
        rpy_dists_all = []

        for t in range(N):
            features = []
            forces_t = []
            forces_s = []
            min_dist_all = np.inf
            nn_neighbors_indices = []
            
            rpy_count = 0
            rpy_dists = 9999999999
            for s in range(N):
                if s == t:
                    continue

                # NOTE src-target here, we're just translating so p_i is at the origin
                # predict_velocity() reverses the direction 
                center2 = pos[s] - pos[t]
                dist = np.linalg.norm(center2)
                
                use_rpy = (
                    self.shape == 'sphere'
                    and (self.rpy_only or (not self.nn_only and dist > self.switch_dist))
                )

                # RPY path ------------------------------------------------------
                if use_rpy:
                    K_ij = self.compute_rpy_mobility(center2)
                    if self.M is not None:
                        self.M[t*6:(t+1)*6, s*6:(s+1)*6] = K_ij
                    velocities[t] += K_ij @ force[s]
                    # accumulate spectral norm (largest singular value)
                    #offdiag_spectral_sum[t] += np.max(np.linalg.eigvals(K_ij))
                    rpy_count += 1
                    rpy_dists = min(rpy_dists, dist)
                    continue  # next neighbour

                # sphere-only minimum distance
                min_dist = dist - 2.0
                min_dist_all = min(min_dist_all, min_dist)

                # Build sphere-only features
                median = 5.01  # Constant based on dataset
                r2 = (dist - median) ** 2
                r4 = r2 * r2
                inp_feat = np.concatenate((center2, [dist, r2, r4, min_dist]))
                assert inp_feat.shape == (7,)

                force_torque_s = force[t, :]
                force_torque_t = force[s, :]

                features.append(inp_feat)
                forces_s.append(force_torque_s)
                forces_t.append(force_torque_t)
                nn_neighbors_indices.append(s)

                assert force_torque_s.shape == (6,) == force_torque_t.shape

            rpy_freq.append(rpy_count)
            rpy_dists_all.append(rpy_dists)
            if features:  # could be empty for N=1
                X   = torch.tensor(np.array(features), dtype=torch.float32, device=self.device)
                Fs  = torch.tensor(np.array(forces_s), dtype=torch.float32, device=self.device)
                Ft  = torch.tensor(np.array(forces_t), dtype=torch.float32, device=self.device)
                mu  = torch.tensor(viscosity, dtype=torch.float32, device=self.device)
                
                with torch.no_grad():
                    # For diagnostics: retrieve per-neighbor mobility blocks (M_s, M_t)
                    M_s, M_t = self.two_nn.predict_mobility(X)
                    # Scale by viscosity to match physical units of the analytical self block
                    M_s = M_s / mu
                    M_t = M_t / mu
                    # accumulate spectral norms of off-diagonal blocks (mapping neighbor's force -> target's velocity)
                    Mt_np = M_t.detach().cpu().numpy()
                    Ms_np = M_s.detach().cpu().numpy()
                    for k in range(Mt_np.shape[0]):
                        s_idx = nn_neighbors_indices[k]
                        if self.M is not None:
                            self.M[t*6:(t+1)*6, s_idx*6:(s_idx+1)*6] = Mt_np[k]
                        #offdiag_spectral_sum[t] += np.max(np.linalg.eigvals(Mt_np[k]))
                        #diag_ms_sum[t] += Ms_np[k]

                    v_two = self.two_nn.predict_velocity(X, Fs, Ft, mu).cpu().numpy()
                    assert v_two.shape == (len(features), 6)

                # rotate back to lab frame & accumulate
                v_two = v_two.astype(np.float64)
                v_two[:, :3] = orientations[t].apply(v_two[:, :3])
                v_two[:, 3:] = orientations[t].apply(v_two[:, 3:])
                v_two = v_two.astype(np.float64)
                velocities[t] += v_two.sum(axis=0)
        
        #print("RPY count per particle:", rpy_freq)
        #print("RPY distances per particle:", rpy_dists_all)
        return velocities #, offdiag_spectral_sum, diag_ms_sum

        
    def apply(self, config, force, viscosity, spd_diagnostics: bool = False):
        """
        For a given particle configuration, apply forces on the particles
        and return the velocity.

        Parameters
        ----------
        config : (N, 7) ndarray
            Positions and orientations (quaternion, scalar-last) of the particles.
        force : (N, 6) ndarray
            Force and torque vector to apply.
        
        Returns
        -------
        velocity : (N, 6) ndarray
            Translational and angular velocity of the rigid particle.
        """

        # Extract the positions and orientations
        N = config.shape[0]

        assert config.shape == (N, 7)

        # Full mobility matrix, kept for spd_diagnostics only. 1.15 GB at N=2000 -- set
        # store_M=False (class attribute) to skip it for large-N accuracy runs.
        self.M = np.zeros((6*N, 6*N), dtype=np.float64) if self.store_M else None

        orientations = Rotation.from_quat(config[:, 3:], scalar_first=False) # (x, y, z, w) 
        pos = config[:, :3]

        #v_self = self.get_self_vel(orientations, force, viscosity)
        v_self = self.get_self_vel_analytical(orientations, force, viscosity)
        
        #v_two, offdiag_spectral_sum, diag_ms_sum = self.get_two_vel(pos, orientations, force, viscosity)
        v_two = self.get_two_vel(pos, orientations, force, viscosity)

        # SPD diagnostics: compare min eig of M_ii vs sum_j ||M_ij||_2
        # Build per-particle diagonal blocks: M_ii = M_self + sum_j M_s^(i,j)
        # M_self = self._self_block_matrix(viscosity)
        # min_self_eigs = np.empty(N, dtype=float)
        # for t in range(N):
        #     M_ii = M_self + diag_ms_sum[t]
        #     self.M[t*6:(t+1)*6, t*6:(t+1)*6] = M_ii
        #     min_self_eigs[t] = float(np.min(np.linalg.eigvalsh(M_ii)))

        # margins = min_self_eigs - offdiag_spectral_sum
        # violations = np.where(margins <= 0)[0].tolist()

        if spd_diagnostics:
            print("\nSPD diagnostic per particle (sufficient condition check):")
            for t in range(N):
                print(f"  i={t}: lambda_min(M_ii)={min_self_eigs[t]:.4e}, sum_j||M_ij||_2={offdiag_spectral_sum[t]:.4e}, margin={margins[t]:+.4e}")
            if violations:
                print("Violation(s) detected at indices:", violations)
            else:
                print("No violations: sufficient SPD condition holds for all particles.")

            # Store last report
            # self.last_spd_report = {
            #     'min_self_eigs': min_self_eigs,
            #     'sum_offdiag_norms': offdiag_spectral_sum,
            #     'margins': margins,
            #     'violations': violations,
            # }

        output = v_self + v_two

        # self.M = self.M / viscosity
        # output2 = self.M @ force.flatten()
        # output2 = output2.reshape(N, 6)

        # for t in range(N):
        #     # reduce atol from default 1e-8 to 1e-6
        #     assert np.allclose(output[t], output2[t], atol=1e-6), f"Inconsistent velocity results between direct and matrix methods at particle {t}: {output[t]} vs {output2[t]}"

        if spd_diagnostics:
            is_sym = np.allclose(self.M, self.M.T, atol=1e-5)
            print(f"Mobility matrix symmetry check: is_symmetric={is_sym}")
            eigenvalues = np.linalg.eigvalsh(self.M)
            is_spd = np.all(eigenvalues > 0)
            print(f"Mobility matrix SPD check: is_spd={is_spd}")
            print("5 smallest eigenvalues of M:", eigenvalues[:5])

            if not is_spd:
                print("How many eigenvalues <= 0?:", np.sum(eigenvalues <= 0))
                eigvals, eigvecs = np.linalg.eigh(self.M)
                eigvals_clipped = np.maximum(eigvals, 1e-9)
                M_spd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T

                # # assert M_spd is SPD
                # eig_spd = np.linalg.eigvalsh(M_spd)
                # assert np.all(eig_spd > 0)

                output_spd = M_spd @ force.flatten()
                output_spd = output_spd.reshape(N, 6)

                print("Replacing velocity with SPD-corrected version.")
                err_spd = np.linalg.norm(output - output_spd, axis=1).mean()
                print(f"Mean change in velocity after SPD correction: {err_spd:.6e}")
                #output = output_spd

        return output

# --------------------------------------------------------
# BASIC TESTING CODE BELOW

def check_against_ref(mob, path, print_stuff=False):
    # Load the reference data
    viscosity = 1.0
    df = pd.read_csv(path, float_precision="high",
                        header=0, index_col=False)
    #print(df.head())

    numParticles = df.shape[0]    
    config = df[["x","y","z","q_x","q_y","q_z","q_w"]].values
    forces = df[["f_x","f_y","f_z","t_x","t_y","t_z"]].values
    velocity = df[["v_x","v_y","v_z","w_x","w_y","w_z"]].values
    
    v = mob.apply(config, forces, viscosity)
    
    np.set_printoptions(precision=5, suppress=True)

    lin_avg_rmse = 0
    ang_avg_rmse = 0
    for i in range(numParticles):
        lin_rmse = np.sqrt(np.mean((v[i, :3] - velocity[i, :3])**2))
        ang_rmse = np.sqrt(np.mean((v[i, 3:] - velocity[i, 3:])**2))
        if print_stuff:
            print(i)
            print(f"linear: {v[i, :3]} {velocity[i, :3]} {lin_rmse:.4f}")
            print(f"angular: {v[i, 3:]} {velocity[i, 3:]} {ang_rmse:.4f}")

        lin_avg_rmse += lin_rmse
        ang_avg_rmse += ang_rmse

    lin_avg_rmse /= numParticles
    ang_avg_rmse /= numParticles
    print(f"Avg linear RMSE: {lin_avg_rmse:.5f}")
    print(f"Avg angular RMSE: {ang_avg_rmse:.5f}")

    err_2b = np.linalg.norm(velocity - v, axis=1).mean()
    print(f"Avg 2-norm error: {err_2b:.5f}")
    return config

def helens_3body_sphere():
    R = 1.0  
    S = 1.0   # separation between sphere centers equals R
    
    mob = NNMob("experiments/self_interaction.wt", 
                "experiments/sphere_2body.wt")
    
    D = 2*R + S

    # Centers. Notice the plane they are on and force direction
    # x0_1 = np.array([0.0,    0.0,     0.0], dtype=np.float64)
    # x0_2 = np.array([D,      0.0,     0.0], dtype=np.float64)
    # x0_3 = np.array([D/2.0,  0.0, (np.sqrt(3)/2.0)*D], dtype=np.float64)
    centers = np.array([
        [0.0,    0.0,     0.0],
        [D,      0.0,     0.0],
        [D/2.0,  0.0, (np.sqrt(3)/2.0)*D]
    ], dtype=np.float64)

    F = 1.0 * 6* np.pi  # choose some magnitude
    F_ext_list = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], 
        [0.0, 0.0, -F]
    ], dtype=np.float64)

    # No external torque
    T_ext_list = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0]
    ], dtype=np.float64)

    r = Rotation.identity().as_quat(scalar_first=False)
    orientations = np.array([r, r, r], dtype=np.float64)
    C = np.concatenate((centers, orientations), axis=1)
    forces = np.concatenate((F_ext_list, T_ext_list), axis=1)

    v = mob.apply(C, forces, True)

    np.set_printoptions(precision=5, suppress=True)
    print()
    print(v)

def check_against_cluster(mob, delta, numParticles):

    df = reference_data_generation(shape, delta, numParticles)
    # uniform_df = uniform_data_generation(shape, delta, numParticles)

    config = df[["x","y","z","q_x","q_y","q_z","q_w"]].values
    forces = df[["f_x","f_y","f_z","t_x","t_y","t_z"]].values
    velocity = df[["v_x","v_y","v_z","w_x","w_y","w_z"]].values

    v = mob.apply(config, forces, viscosity=1.0)
    np.set_printoptions(precision=5, suppress=True)

    lin_avg_rmse = 0
    ang_avg_rmse = 0
    for i in range(numParticles):
        print(i)
        lin_rmse = np.sqrt(np.mean((v[i, :3] - velocity[i, :3])**2))
        ang_rmse = np.sqrt(np.mean((v[i, 3:] - velocity[i, 3:])**2))
        print(f"linear: {v[i, :3]} {velocity[i, :3]} {lin_rmse:.4f}")
        print(f"angular: {v[i, 3:]} {velocity[i, 3:]} {ang_rmse:.4f}")

        lin_avg_rmse += lin_rmse
        ang_avg_rmse += ang_rmse

    lin_avg_rmse /= numParticles
    ang_avg_rmse /= numParticles
    print(f"Avg linear RMSE: {lin_avg_rmse:.4f}")
    print(f"Avg angular RMSE: {ang_avg_rmse:.4f}")

    err_2b = np.linalg.norm(velocity - v, axis=1).mean()
    print(f"Avg 2-norm error: {err_2b:.4f}")


if __name__ == "__main__":
    shape = "sphere"
    self_path = "data/models/self_interaction_model.pt"
    two_body = "data/models/two_body_combined_model.pt"
    mob = NNMob(shape, self_path, two_body, 
                nn_only=False, rpy_only=False)

    # max dist between spheres in the following is 12.78, something 
    # the model not trained to handle on nn_only mode
    path = "tmp/reference_sphere_0.2.csv"
    
    config = check_against_ref(mob, path)
    
    #check_against_cluster(mob, delta=0.4, numParticles=20)



