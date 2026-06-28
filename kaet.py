import numpy as np

class KAET_UnifiedNode:
    """
    K-AET Framework: Kalman-Assisted Event-Triggered ADMM
    With Physics-Informed Kalman Filtering (PI-KF) and heterogeneous AC line compensation.
    """
    def __init__(self, node_id, p_nominal, q_nominal, v_target=1.0):
        self.node_id = node_id
        self.P_nominal = p_nominal
        self.Q_nominal = q_nominal
        
        self.P_optim = p_nominal
        self.Q_optim = q_nominal
        self.neighbors = {}
        
        # State Estimation (Kalman)
        self.V_kalman = v_target
        self.covariance = 1.0
        self.R_sensor = 0.05
        self.Q_process = 0.01
        
        # Inertial AC Feedback Damping
        self.accumulated_ac_error = 0.0
        self.damping_alpha = 0.3 
        self.V_measured = v_target
        
        # Event-Triggered Communication
        self.last_P_sent = p_nominal
        self.last_Q_sent = q_nominal
        self.event_threshold = 0.02 

    def register_neighbor(self, neighbor_id, r, x):
        self.neighbors[neighbor_id] = {
            'R': r, 'X': x, 
            'z_P': 0.0, 'u_P': 0.0, 'z_Q': 0.0, 'u_Q': 0.0,
            'history_P': [self.P_nominal, self.P_nominal],
            'history_Q': [self.Q_nominal, self.Q_nominal]
        }

    def stage_1_kalman_filter(self, raw_sensor_v, parent_node_v, branch_p, branch_q, line_r, line_x):
        """
        Physics-Informed Kalman Filter (PI-KF).
        If raw sensor data is missing (None), uses the non-linear DistFlow prediction
        model to update the internal state, preserving physical tracking.
        """
        # DistFlow-based State Transition Prediction
        parent_v_sq = parent_node_v**2
        quadratic_loss = (line_r**2 + line_x**2) * (branch_p**2 + branch_q**2) / (parent_v_sq + 1e-9)
        predicted_v_sq = parent_v_sq - 2 * (line_r * branch_p + line_x * branch_q) + quadratic_loss
        pred_V = np.sqrt(max(0.4, predicted_v_sq))
        
        pred_cov = self.covariance + self.Q_process
        
        if raw_sensor_v is not None:
            # Fuse sensor telemetry and physical prediction
            k_gain = pred_cov / (pred_cov + self.R_sensor)
            self.V_kalman = pred_V + k_gain * (raw_sensor_v - pred_V)
            self.covariance = (1 - k_gain) * pred_cov
        else:
            # Fall back entirely to the physics-informed model prediction
            self.V_kalman = pred_V
            self.covariance = pred_cov

    def simulate_sensor_reading_with_feedback(self, parent_node_v, line_p, line_q, line_r, line_x):
        """
        Simulates the actual non-linear AC voltage drop from parent node to this node.
        """
        branch_p = -line_p
        branch_q = -line_q
        parent_v_sq = parent_node_v**2
        quadratic_loss = (line_r**2 + line_x**2) * (branch_p**2 + branch_q**2) / (parent_v_sq + 1e-9)
        real_v_sq = parent_v_sq - 2 * (line_r * branch_p + line_x * branch_q) + quadratic_loss
        
        self.V_measured = np.sqrt(max(0.4, real_v_sq))
        return self.V_measured

    def stage_2_and_3_optimize(self, parent_node_v, parent_id, branch_p, branch_q, rho=1.2):
        """ Solves localized ADMM primal step using dampened AC loss feedback. """
        d_parent = self.neighbors[parent_id]
        
        # Linearized approximation of voltage drop
        v_linearized = parent_node_v**2 - 2 * (d_parent['R'] * branch_p + d_parent['X'] * branch_q)
        
        # Feedback error evaluation
        raw_error = (self.V_kalman ** 2) - v_linearized
        
        # Low-pass filtering of the feedback error
        self.accumulated_ac_error = (self.damping_alpha * raw_error) + \
                                    ((1 - self.damping_alpha) * self.accumulated_ac_error)
        compensation_factor = 1.0 + self.accumulated_ac_error
        
        # Consensus terms
        consensus_sum_P = sum((d['z_P'] - d['u_P']) for d in self.neighbors.values())
        consensus_sum_Q = sum((d['z_Q'] - d['u_Q']) for d in self.neighbors.values())
        num_neighbors = len(self.neighbors)
        
        # Dispatch update
        self.P_optim = (self.P_nominal * compensation_factor + rho * consensus_sum_P) / (1.0 + rho * num_neighbors)
        self.Q_optim = (self.Q_nominal * compensation_factor + rho * consensus_sum_Q) / (1.0 + rho * num_neighbors)

    def stage_4_network_communicate(self):
        delta_p = abs(self.P_optim - self.last_P_sent)
        if delta_p > (abs(self.P_nominal) * self.event_threshold):
            self.last_P_sent = self.P_optim
            self.last_Q_sent = self.Q_optim
            return self.P_optim, self.Q_optim
        return None, None

    def process_neighbor_packet(self, neighbor_id, pkt_P, pkt_Q):
        d = self.neighbors[neighbor_id]
        
        if pkt_P is not None:
            p_val = pkt_P
        else:
            p_val = d['history_P'][1] + 0.5 * (d['history_P'][1] - d['history_P'][0])
            
        if pkt_Q is not None:
            q_val = pkt_Q
        else:
            q_val = d['history_Q'][1] + 0.5 * (d['history_Q'][1] - d['history_Q'][0])

        d['history_P'].pop(0); d['history_P'].append(p_val)
        d['history_Q'].pop(0); d['history_Q'].append(q_val)
            
        new_z_P = 0.5 * (self.P_optim + p_val + d['u_P'])
        new_z_Q = 0.5 * (self.Q_optim + q_val + d['u_Q'])
        
        d['u_P'] += (self.P_optim - new_z_P)
        d['u_Q'] += (self.Q_optim - new_z_Q)
        d['z_P'] = new_z_P
        d['z_Q'] = new_z_Q
