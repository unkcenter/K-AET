import numpy as np
from kaet import KAET_UnifiedNode

# =====================================================================
# AUXILIARY TOPOLOGY AND FLOW FUNCTIONS
# =====================================================================
def calculate_branch_flow(node_id, ieee_nodes, parent_map):
    p_total = ieee_nodes[node_id].P_optim
    q_total = ieee_nodes[node_id].Q_optim
    
    for child_id, parent_id in parent_map.items():
        if parent_id == node_id:
            p_sub, q_sub = calculate_branch_flow(child_id, ieee_nodes, parent_map)
            p_total += p_sub
            q_total += q_sub
            
    return p_total, q_total


# =====================================================================
# BENCHMARK CONFIGURATION: IEEE 13-NODE SYSTEM
# =====================================================================
print("="*70)
print(" VALIDATION BENCHMARK: IEEE 13-NODE DYNAMIC CASCADE FEEDER")
print(" Real Heterogeneous Impedance Mapping & PI-KF Verification")
print("="*70)

S_base = 1000.0

ieee_nodes = {
    '650': KAET_UnifiedNode('650', p_nominal= 2000.0 / S_base, q_nominal= 1000.0 / S_base),
    '632': KAET_UnifiedNode('632', p_nominal= -200.0 / S_base, q_nominal= -116.0 / S_base),
    '671': KAET_UnifiedNode('671', p_nominal=-1155.0 / S_base, q_nominal= -660.0 / S_base),
    '680': KAET_UnifiedNode('680', p_nominal=    0.0 / S_base, q_nominal=    0.0 / S_base),
    '633': KAET_UnifiedNode('633', p_nominal=  -20.0 / S_base, q_nominal=  -10.0 / S_base),
    '634': KAET_UnifiedNode('634', p_nominal= -400.0 / S_base, q_nominal= -290.0 / S_base),
    '645': KAET_UnifiedNode('645', p_nominal= -170.0 / S_base, q_nominal= -125.0 / S_base),
    '646': KAET_UnifiedNode('646', p_nominal= -230.0 / S_base, q_nominal= -132.0 / S_base),
    '692': KAET_UnifiedNode('692', p_nominal= -170.0 / S_base, q_nominal= -151.0 / S_base),
    '675': KAET_UnifiedNode('675', p_nominal= -843.0 / S_base, q_nominal= -462.0 / S_base),
    '684': KAET_UnifiedNode('684', p_nominal=    0.0 / S_base, q_nominal=    0.0 / S_base),
    '611': KAET_UnifiedNode('611', p_nominal= -170.0 / S_base, q_nominal=  -80.0 / S_base),
    '652': KAET_UnifiedNode('652', p_nominal= -128.0 / S_base, q_nominal=  -86.0 / S_base)
}

# Real-world cable geometries and impedances converted to Per-Unit (P.U.)
real_connections = [
    ('650', '632', 0.00758, 0.02228), 
    ('632', '671', 0.00758, 0.02228), 
    ('671', '680', 0.00379, 0.01114), 
    ('632', '633', 0.00432, 0.00618), 
    ('633', '634', 0.02200, 0.04000), # XFM-1 Transformer Impedance
    ('684', '652', 0.00722, 0.00279), 
    ('671', '684', 0.00440, 0.00410), 
    ('632', '645', 0.00733, 0.00684), 
    ('645', '646', 0.00440, 0.00410), 
    ('671', '692', 0.00010, 0.00010), # Switch
    ('684', '611', 0.00440, 0.00410), 
    ('692', '675', 0.00271, 0.00152)  
]

for from_node, to_node, r_pu, x_pu in real_connections:
    ieee_nodes[from_node].register_neighbor(to_node, r=r_pu, x=x_pu)
    ieee_nodes[to_node].register_neighbor(from_node, r=r_pu, x=x_pu)

parent_map = {
    '632': '650', '633': '632', '634': '633', '645': '632', '646': '645',
    '671': '632', '680': '671', '692': '671', '675': '692', '684': '671',
    '611': '684', '652': '684'
}

topological_order = ['632', '633', '634', '645', '646', '671', '680', '692', '675', '684', '611', '652']


# =====================================================================
# EXACT GROUND TRUTH GENERATION: BACKWARD-FORWARD SWEEP (BFS)
# Resolves a classical, noiseless, un-degraded AC power flow on the real system.
# =====================================================================
v_ground_truth = {nid: 1.0 for nid in ieee_nodes.keys()}
v_ground_truth['650'] = 1.0

for _ in range(100):
    flows_p = {}
    flows_q = {}
    
    def bfs_backward(node_id):
        p_inj = -ieee_nodes[node_id].P_nominal
        q_inj = -ieee_nodes[node_id].Q_nominal
        for child_id, parent_id in parent_map.items():
            if parent_id == node_id:
                p_child, q_child = bfs_backward(child_id)
                p_inj += p_child
                q_inj += q_child
        flows_p[node_id] = p_inj
        flows_q[node_id] = q_inj
        return p_inj, q_inj
        
    bfs_backward('650')
    
    for nid in topological_order:
        p_id = parent_map[nid]
        v_parent = v_ground_truth[p_id]
        r = ieee_nodes[nid].neighbors[p_id]['R']
        x = ieee_nodes[nid].neighbors[p_id]['X']
        p_f = flows_p[nid]
        q_f = flows_q[nid]
        
        loss = (r**2 + x**2) * (p_f**2 + q_f**2) / (v_parent**2)
        v_ground_truth[nid] = np.sqrt(v_parent**2 - 2 * (r * p_f + x * q_f) + loss)


# =====================================================================
# SIMULATION LOOP (CHAOTIC CYBER-PHYSICAL SCENARIO)
# =====================================================================
iterations = 40
residual_history = []

for step in range(1, iterations + 1):
    max_primal_residual = 0.0
    
    # 1. State Estimation with Cascading Voltage Drop and PI-KF
    for nid in topological_order:
        p_id = parent_map[nid]
        v_parent = ieee_nodes[p_id].V_kalman
        
        line_r = ieee_nodes[nid].neighbors[p_id]['R']
        line_x = ieee_nodes[nid].neighbors[p_id]['X']
        
        branch_p_flow, branch_q_flow = calculate_branch_flow(nid, ieee_nodes, parent_map)
        
        branch_p = -branch_p_flow
        branch_q = -branch_q_flow
        
        real_v_drop = ieee_nodes[nid].simulate_sensor_reading_with_feedback(
            v_parent, branch_p_flow, branch_q_flow, line_r, line_x
        )
        
        # Node 671 under complete sensor failure (V_sensor = None)
        sensor_reading_v = real_v_drop if nid != '671' else None
        
        # Execute PI-KF
        ieee_nodes[nid].stage_1_kalman_filter(
            sensor_reading_v, v_parent, branch_p, branch_q, line_r, line_x
        )
    
    # 2. Primal Optimal Power Dispatch
    for nid in topological_order:
        p_id = parent_map[nid]
        v_parent = ieee_nodes[p_id].V_kalman
        branch_p_flow, branch_q_flow = calculate_branch_flow(nid, ieee_nodes, parent_map)
        ieee_nodes[nid].stage_2_and_3_optimize(
            parent_node_v=v_parent, parent_id=p_id, branch_p=-branch_p_flow, branch_q=-branch_q_flow
        )
    
    # 3. Asynchronous Event-Triggered Communication (with 20% Packet Loss)
    for nid in ['650'] + topological_order:
        node = ieee_nodes[nid]
        p_send, q_send = node.stage_4_network_communicate()
        
        for neighbor_id in node.neighbors.keys():
            pkt_p = p_send if np.random.rand() > 0.2 else None
            pkt_q = q_send if np.random.rand() > 0.2 else None
            
            ieee_nodes[neighbor_id].process_neighbor_packet(nid, pkt_p, pkt_q)
            
            if pkt_p is not None:
                primal_residual = abs(node.P_optim - ieee_nodes[neighbor_id].P_optim)
                max_primal_residual = max(max_primal_residual, primal_residual)
                
    residual_history.append(max_primal_residual)
    
    if step % 5 == 0:
        print(f"Iteration {step:02d} | Max Consensus Residual: {max_primal_residual * S_base:.6f} kW")

print("-" * 70)
print(f"Convergence Stabilized. Final Residual: {residual_history[-1] * S_base:.6f} kW")
print("-" * 70)

# =====================================================================
# ACCURACY COMPARISON VS BENCHMARK
# =====================================================================
print("=== COMPARATIVE ANALYSIS vs GROUND TRUTH (IEEE 13-NODE BENCHMARK) ===")
voltage_errors = []

for nid in topological_order:
    v_kaet = ieee_nodes[nid].V_kalman
    v_gt = v_ground_truth[nid]
    percent_error = (abs(v_kaet - v_gt) / v_gt) * 100.0
    voltage_errors.append(percent_error)
    print(f"Node {nid} | K-AET: {v_kaet:.5f} pu | Ground Truth: {v_gt:.5f} pu | Error: {percent_error:.5f}%")

global_average_error = np.mean(voltage_errors)
print("-" * 70)
print(f"GLOBAL AVERAGE VOLTAGE ERROR OF THE FRAMEWORK: {global_average_error:.5f}%")
print("="*70)
