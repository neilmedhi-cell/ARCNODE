# mock_model.py
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from typing import List, Dict, Tuple
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

# =============================================================================
# CIRCUIT ENCODER - Vector Embeddings
# =============================================================================

class CircuitEncoder:
    """Convert circuits to vectors for ML"""
    
    @staticmethod
    def encode(R: float, V_led: float, I_mA: float, circuit_type: str = 'led') -> np.ndarray:
        """Circuit → Vector"""
        if circuit_type == 'led':
            vector = np.array([
                np.log10(max(R, 1)),           # Log resistance
                V_led,                          # Voltage
                I_mA / 10,                      # Scaled current
                R * I_mA / 1000,                # Power term
                V_led / (I_mA + 0.1) * 1000     # Efficiency proxy
            ])
        elif circuit_type == 'regulator':
            vector = np.array([
                np.log10(max(R, 1)),
                V_led,  # V_out
                I_mA / 10,
                R * I_mA / 1000,
                5.0  # Fixed for LM7805
            ])
        else:  # buck
            vector = np.array([
                R / 100,  # duty cycle
                V_led / 10,  # V_out
                I_mA / 100,  # L_uH scaled
                R * I_mA / 10000,
                V_led / (I_mA + 1)
            ])
        return vector

# =============================================================================
# PHYSICS ENGINE - All Circuit Types + History Tracking
# =============================================================================

class CircuitPhysics:
    """Real physics for all circuit types with evaluation history"""
    
    def __init__(self):
        self.evaluation_count = 0
        self.evaluation_history = []  # For ML training
    
    def evaluate(self, V_supply: float, params: Dict, circuit_type: str) -> Dict:
        """Universal evaluator with history logging"""
        self.evaluation_count += 1
        
        result = {}
        if circuit_type == 'led':
            result = self.evaluate_led(V_supply, params['R'], params['V_led'], params['I_mA'])
        elif circuit_type == 'regulator':
            result = self.evaluate_regulator(V_supply, params['R_load'], params.get('V_out', 5.0))
        else:
            result = self.evaluate_buck(V_supply, params['duty'], params['L_uH'], params['R_load'])
        
        # Log for ML surrogate
        self.evaluation_history.append({
            'circuit_type': circuit_type,
            'V_supply': V_supply,
            'params': params.copy(),
            'result': result.copy()
        })
        
        return result
    
    def evaluate_led(self, V_supply: float, R: float, V_led: float, I_mA: float) -> Dict:
        try:
            R = np.clip(R, 10, 10000)
            V_led = np.clip(V_led, 1.8, 3.5)
            I_mA = np.clip(I_mA, 1, 50)
            
            I_A = I_mA / 1000
            V_resistor = max(0, V_supply - V_led)
            I_actual = V_resistor / R if R > 0 else 0
            
            P_resistor = I_actual ** 2 * R
            P_led = V_led * I_actual
            P_total = V_supply * I_actual
            
            efficiency = (P_led / P_total * 100) if P_total > 0 else 0
            
            is_safe = (
                P_resistor < 0.25 and
                I_actual < 0.030 and
                V_led < 3.5 and
                V_resistor >= 0 and
                R >= 10 and
                efficiency > 20
            )
            
            return {
                'efficiency': max(0, efficiency),
                'power_mW': P_resistor * 1000,
                'current_actual': I_actual * 1000,
                'is_safe': is_safe,
                'type': 'LED Circuit',
                'R': R,
                'V_led': V_led,
                'I_mA': I_actual * 1000,
                'V_supply': V_supply
            }
        except:
            return self._error_result('LED Circuit')
    
    def evaluate_regulator(self, V_supply: float, R_load: float, V_out: float = 5.0) -> Dict:
        try:
            R_load = np.clip(R_load, 5, 1000)
            
            I_load = V_out / R_load if R_load > 0 else 0
            P_dissipation = (V_supply - V_out) * I_load
            efficiency = (V_out / V_supply * 100) if V_supply > V_out else 0
            
            is_safe = (
                P_dissipation < 1.0 and
                I_load < 1.0 and
                V_supply >= V_out + 2.0 and
                V_supply <= 35
            )
            
            return {
                'efficiency': max(0, efficiency),
                'power_mW': P_dissipation * 1000,
                'current_actual': I_load * 1000,
                'is_safe': is_safe,
                'type': 'Voltage Regulator',
                'R_load': R_load,
                'V_out': V_out,
                'I_mA': I_load * 1000,
                'V_supply': V_supply
            }
        except:
            return self._error_result('Voltage Regulator')
    
    def evaluate_buck(self, V_supply: float, duty: float, L_uH: float, R_load: float) -> Dict:
        try:
            duty = np.clip(duty, 0.1, 0.9)
            L_uH = np.clip(L_uH, 10, 1000)
            R_load = np.clip(R_load, 5, 200)
            
            V_out = V_supply * duty
            I_out = V_out / R_load if R_load > 0 else 0
            
            switching_loss = 0.02
            conduction_loss = I_out * 0.1
            efficiency = max(0, min(98, (1 - switching_loss - conduction_loss) * 100))
            
            P_out = V_out * I_out
            P_in = P_out / (efficiency / 100 + 0.01) if efficiency > 0 else P_out
            P_loss = P_in - P_out
            
            is_safe = (
                V_out < 20 and
                I_out < 2.0 and
                P_loss < 2.0 and
                duty >= 0.1 and
                duty <= 0.9
            )
            
            return {
                'efficiency': efficiency,
                'power_mW': P_loss * 1000,
                'current_actual': I_out * 1000,
                'is_safe': is_safe,
                'type': 'Buck Converter',
                'duty_cycle': duty * 100,
                'V_out': V_out,
                'L_uH': L_uH,
                'R_load': R_load,
                'I_mA': I_out * 1000,
                'V_supply': V_supply
            }
        except:
            return self._error_result('Buck Converter')
    
    def _error_result(self, circuit_type: str) -> Dict:
        return {
            'efficiency': 0,
            'power_mW': 9999,
            'current_actual': 0,
            'is_safe': False,
            'type': circuit_type,
            'error': True
        }

# =============================================================================
# SMART GRADIENT OPTIMIZER
# =============================================================================

class SmartGradientOptimizer:
    def __init__(self, physics: CircuitPhysics):
        self.physics = physics
    
    def optimize(self, V_supply: float, circuit_type: str, goal: str,
                 learning_rate: float, max_iter: int = 150) -> Dict:
        params, param_names = self._initialize(circuit_type, V_supply, goal)
        
        path = []
        gradients = []
        unsafe_count = 0
        lr = learning_rate
        best_efficiency = 0
        no_improvement_count = 0
        
        for i in range(max_iter):
            current = self.physics.evaluate(V_supply, params, circuit_type)
            
            path.append({
                'iteration': i,
                **params,
                'efficiency': current['efficiency'],
                'power': current['power_mW'],
                'is_safe': current['is_safe']
            })
            
            if not current['is_safe']:
                unsafe_count += 1
                if unsafe_count > 5:
                    params, _ = self._initialize(circuit_type, V_supply, goal)
                    unsafe_count = 0
                    lr = learning_rate * 0.5
                continue
            
            unsafe_count = 0
            
            grad = self._compute_gradient(V_supply, params, circuit_type, goal)
            
            grad_norm = np.sqrt(sum(g**2 for g in grad.values()))
            gradients.append({
                'iteration': i,
                **{f'grad_{k}': v for k, v in grad.items()},
                'grad_norm': grad_norm
            })
            
            if current['efficiency'] > best_efficiency:
                best_efficiency = current['efficiency']
                no_improvement_count = 0
            else:
                no_improvement_count += 1
                if no_improvement_count > 10:
                    lr *= 0.8
                    no_improvement_count = 0
            
            for key in params.keys():
                params[key] += lr * grad.get(key, 0)
            
            params = self._clamp_params(params, circuit_type)
            
            if grad_norm < 0.005:
                break
        
        final = self.physics.evaluate(V_supply, params, circuit_type)
        
        return {
            **final,
            **params,
            'optimization_path': path,
            'gradients': gradients,
            'iterations_used': len(path)
        }
    
    def _initialize(self, circuit_type: str, V_supply: float, goal: str) -> Tuple[Dict, List]:
        if circuit_type == 'led':
            params = {
                'R': np.random.uniform(100, 1500),
                'V_led': np.random.uniform(1.8, 3.3),
                'I_mA': np.random.uniform(8, 28)
            }
            names = ['R', 'V_led', 'I_mA']
        elif circuit_type == 'regulator':
            params = {
                'R_load': np.random.uniform(20, 400),
                'V_out': 5.0
            }
            names = ['R_load', 'V_out']
        else:
            params = {
                'duty': np.random.uniform(0.2, 0.8),
                'L_uH': np.random.uniform(20, 500),
                'R_load': np.random.uniform(10, 150)
            }
            names = ['duty', 'L_uH', 'R_load']
        return params, names
    
    def _compute_gradient(self, V_supply: float, params: Dict, circuit_type: str, goal: str) -> Dict:
        base = self.physics.evaluate(V_supply, params, circuit_type)
        base_score = self._score(base, goal)
        
        gradients = {}
        delta = 0.1
        
        for key in params.keys():
            if key == 'V_out' and circuit_type == 'regulator':
                continue
            
            params_plus = params.copy()
            params_plus[key] = params[key] + delta
            
            result_plus = self.physics.evaluate(V_supply, params_plus, circuit_type)
            score_plus = self._score(result_plus, goal)
            
            gradients[key] = (score_plus - base_score) / delta
        
        return gradients
    
    def _score(self, result: Dict, goal: str) -> float:
        if not result['is_safe']:
            return -1000
        if goal == 'efficiency':
            return result['efficiency']
        elif goal == 'power':
            return -result['power_mW']
        elif goal == 'cost':
            return result['efficiency'] - result['current_actual'] * 0.1
        else:
            return result['efficiency'] - result['power_mW'] * 0.05
    
    def _clamp_params(self, params: Dict, circuit_type: str) -> Dict:
        if circuit_type == 'led':
            params['R'] = np.clip(params['R'], 10, 2000)
            params['V_led'] = np.clip(params['V_led'], 1.8, 3.3)
            params['I_mA'] = np.clip(params['I_mA'], 5, 30)
        elif circuit_type == 'regulator':
            params['R_load'] = np.clip(params['R_load'], 5, 1000)
        else:
            params['duty'] = np.clip(params['duty'], 0.15, 0.85)
            params['L_uH'] = np.clip(params['L_uH'], 10, 1000)
            params['R_load'] = np.clip(params['R_load'], 5, 200)
        return params

# =============================================================================
# ML SURROGATE MODEL
# =============================================================================

class MLSurrogate:
    def __init__(self, circuit_type: str):
        self.circuit_type = circuit_type
        self.xgb_model = None
        self.gp_model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_trained = False
        self.training_size = 0
   
    def train(self, evaluation_history: list):
        relevant = [e for e in evaluation_history if e.get('circuit_type') == self.circuit_type]
        if len(relevant) < 20:
            return False
       
        X_data = []
        y_data = []
       
        for entry in relevant:
            params = entry['params']
            result = entry['result']
           
            if self.circuit_type == 'led':
                features = [
                    params['R'], params['V_led'], params['I_mA'],
                    entry['V_supply'],
                    params['R'] * params['I_mA'],
                    params['V_led'] / (params['I_mA'] + 0.1)
                ]
            elif self.circuit_type == 'regulator':
                features = [
                    params['R_load'], params.get('V_out', 5.0),
                    entry['V_supply'],
                    entry['V_supply'] - params.get('V_out', 5.0)
                ]
            else:
                features = [
                    params['duty'], params['L_uH'], params['R_load'],
                    entry['V_supply'],
                    params['duty'] * entry['V_supply']
                ]
           
            X_data.append(features)
            y_data.append(result['efficiency'])
       
        X_array = np.array(X_data)
        y_array = np.array(y_data).reshape(-1, 1)
       
        X_scaled = self.scaler_X.fit_transform(X_array)
        y_scaled = self.scaler_y.fit_transform(y_array).ravel()
       
        self.xgb_model = GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            subsample=0.8, random_state=42
        )
        self.xgb_model.fit(X_scaled, y_scaled)
       
        kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))
        self.gp_model = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=10, alpha=0.1, random_state=42
        )
       
        if len(X_scaled) > 200:
            indices = np.random.choice(len(X_scaled), 200, replace=False)
            self.gp_model.fit(X_scaled[indices], y_scaled[indices])
        else:
            self.gp_model.fit(X_scaled, y_scaled)
       
        self.is_trained = True
        self.training_size = len(X_data)
        return True
   
    def predict(self, params: dict, V_supply: float):
        if not self.is_trained:
            return 0.0, 100.0
       
        if self.circuit_type == 'led':
            features = [params['R'], params['V_led'], params['I_mA'], V_supply,
                       params['R'] * params['I_mA'], params['V_led'] / (params['I_mA'] + 0.1)]
        elif self.circuit_type == 'regulator':
            features = [params['R_load'], params.get('V_out', 5.0), V_supply,
                       V_supply - params.get('V_out', 5.0)]
        else:
            features = [params['duty'], params['L_uH'], params['R_load'], V_supply,
                       params['duty'] * V_supply]
       
        X = np.array([features])
        X_scaled = self.scaler_X.transform(X)
       
        y_pred_scaled = self.xgb_model.predict(X_scaled)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))[0, 0]
       
        _, std = self.gp_model.predict(X_scaled, return_std=True)
        uncertainty = std[0] * self.scaler_y.scale_[0]
       
        return float(y_pred), float(uncertainty)
   
    def get_feature_importance(self):
        if not self.is_trained:
            return {}
       
        importance = self.xgb_model.feature_importances_
        if self.circuit_type == 'led':
            features = ['R', 'V_led', 'I_mA', 'V_supply', 'Power', 'Eff_proxy']
        elif self.circuit_type == 'regulator':
            features = ['R_load', 'V_out', 'V_supply', 'Dropout']
        else:
            features = ['Duty', 'L_uH', 'R_load', 'V_supply', 'V_out_est']
        return dict(zip(features, importance))

# =============================================================================
# VISUALIZATION FUNCTIONS (unchanged + new ML ones)
# =============================================================================

# [All your existing visualization functions: create_efficiency_landscape, plot_realtime_optimization,
#  plot_3d_embeddings_animated, create_parameter_heatmap, plot_ml_vs_physics,
#  plot_gp_uncertainty_bands, plot_feature_importance]

# ... (keeping them exactly as in your second code block for brevity)

# =============================================================================
# STREAMLIT APP
# =============================================================================

def main():
    st.set_page_config(page_title="Circuit Optimizer", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")
    
    if 'optimization_complete' not in st.session_state:
        st.session_state.optimization_complete = False
        st.session_state.designs = []
        st.session_state.physics = CircuitPhysics()
        st.session_state.ml_surrogate = None
    
    st.title("⚡ AI Circuit Optimizer - Full Featured + ML Surrogate")
    st.markdown("**Hybrid Gradient Descent + XGBoost/GP Surrogate Learning**")
    st.markdown("---")
    
    with st.sidebar:
        st.header("⚙️ Configuration")
        circuit_type = st.selectbox("Circuit Type", ["LED Circuit", "Voltage Regulator (LM7805)", "Buck Converter"])
        circuit_map = {"LED Circuit": "led", "Voltage Regulator (LM7805)": "regulator", "Buck Converter": "buck"}
        circuit_key = circuit_map[circuit_type]
        
        V_supply = st.slider("Supply Voltage (V)", 3.0, 24.0, 5.0, 0.5)
        optimization_goal = st.selectbox("Optimization Goal", ["efficiency", "power", "cost", "balanced"],
                                        format_func=lambda x: {"efficiency": "Maximum Efficiency", "power": "Minimum Power Loss",
                                                              "cost": "Minimum Cost", "balanced": "Balanced"}[x])
        num_designs = st.number_input("Number of Designs", 1, 50, 5)
        learning_rate = st.slider("Learning Rate", 0.05, 1.0, 0.3, 0.05)
        max_iterations = st.slider("Max Iterations", 50, 300, 150, 50)
        
        if st.button("🚀 Run Optimization", type="primary", use_container_width=True):
            with st.spinner("Optimizing..."):
                run_optimization(V_supply, circuit_key, optimization_goal, num_designs, learning_rate, max_iterations)
        
        if st.session_state.optimization_complete:
            st.markdown("---")
            st.metric("Total Physics Evaluations", st.session_state.physics.evaluation_count)
            safe_count = sum(1 for d in st.session_state.designs if d.get('is_safe', False))
            st.metric("Safe Designs", f"{safe_count}/{len(st.session_state.designs)}")
            if st.session_state.ml_surrogate:
                st.metric("ML Training Samples", st.session_state.ml_surrogate.training_size)
    
    if st.session_state.optimization_complete:
        display_results(st.session_state.designs, circuit_key, V_supply, st.session_state.physics)
    else:
        st.info("Configure and run optimization to begin")

def run_optimization(V_supply, circuit_type, goal, num_designs, learning_rate, max_iterations):
    st.session_state.physics = CircuitPhysics()
    optimizer = SmartGradientOptimizer(st.session_state.physics)
    
    designs = []
    progress_bar = st.progress(0)
    status = st.empty()
    
    for i in range(num_designs):
        status.info(f"Optimizing design {i+1}/{num_designs}...")
        result = optimizer.optimize(V_supply, circuit_type, goal, learning_rate, max_iterations)
        designs.append(result)
        progress_bar.progress((i + 1) / num_designs)
    
    designs.sort(key=lambda x: x.get('efficiency', 0), reverse=True)
    st.session_state.designs = designs
    st.session_state.optimization_complete = True
    
    # Train ML surrogate
    ml_surrogate = MLSurrogate(circuit_type)
    if ml_surrogate.train(st.session_state.physics.evaluation_history):
        st.session_state.ml_surrogate = ml_surrogate
    
    status.success("Optimization complete!")
    time.sleep(0.5)
    st.rerun()

def display_results(designs, circuit_type, V_supply, physics):
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "Results", "Convergence", "Landscape", "3D Embeddings", "Analysis",
        "ML Surrogate", "Correlations", "Feature Importance"
    ])
    
    with tab1:
        display_top_designs(designs, circuit_type)
    with tab2:
        st.plotly_chart(plot_realtime_optimization(designs, circuit_type), use_container_width=True)
    with tab3:
        with st.spinner("Generating landscape..."):
            st.plotly_chart(create_efficiency_landscape(V_supply, circuit_type, physics, designs), use_container_width=True)
    with tab4:
        st.plotly_chart(plot_3d_embeddings_animated(designs, circuit_type), use_container_width=True)
    with tab5:
        display_analysis(designs)
    with tab6:
        if st.session_state.ml_surrogate:
            st.plotly_chart(plot_ml_vs_physics(st.session_state.ml_surrogate, physics, circuit_type, V_supply), use_container_width=True)
            st.plotly_chart(plot_gp_uncertainty_bands(st.session_state.ml_surrogate, physics, circuit_type, V_supply), use_container_width=True)
        else:
            st.info("Not enough data to train ML surrogate yet")
    with tab7:
        st.plotly_chart(create_parameter_heatmap(designs, circuit_type), use_container_width=True)
    with tab8:
        if st.session_state.ml_surrogate:
            st.plotly_chart(plot_feature_importance(st.session_state.ml_surrogate), use_container_width=True)

# [Include all visualization functions here exactly as provided in your second code block]

if __name__ == "__main__":
    main()