# Save this as: circuit_optimizer.py
# Run with: streamlit run circuit_optimizer.py

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import logging
from typing import List, Dict, Tuple, Optional
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

# =============================================================================
# LOGGING
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('circuit_optimizer.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# =============================================================================
# ML SURROGATE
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
    
    def train(self, designs: List[Dict], V_supply: float):
        logger.info(f"MLSurrogate.train() called with {len(designs)} designs")
        
        if len(designs) < 20:
            logger.warning(f"Not enough designs: {len(designs)} < 20")
            return False
        
        X_data = []
        y_data = []
        
        for d in designs:
            if self.circuit_type == 'led':
                features = [d.get('R', 0), d.get('V_led', 0), d.get('I_mA', 0), 
                           V_supply, d.get('R', 0) * d.get('I_mA', 0), 
                           d.get('V_led', 0) / (d.get('I_mA', 0) + 0.1)]
            elif self.circuit_type == 'regulator':
                features = [d.get('R_load', 0), d.get('V_out', 5.0), V_supply, V_supply - d.get('V_out', 5.0)]
            else:
                features = [d.get('duty_cycle', 0) / 100, d.get('L_uH', 0), d.get('R_load', 0), 
                           V_supply, d.get('duty_cycle', 0) / 100 * V_supply]
            
            X_data.append(features)
            y_data.append(d.get('efficiency', 0))
        
        logger.info(f"Training data prepared: {len(X_data)} samples")
        
        X_array = np.array(X_data)
        y_array = np.array(y_data).reshape(-1, 1)
        
        X_scaled = self.scaler_X.fit_transform(X_array)
        y_scaled = self.scaler_y.fit_transform(y_array).ravel()
        
        self.xgb_model = GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, subsample=0.8, random_state=42)
        self.xgb_model.fit(X_scaled, y_scaled)
        logger.info("XGBoost trained")
        
        kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))
        self.gp_model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, alpha=0.1, random_state=42)
        
        if len(X_scaled) > 200:
            indices = np.random.choice(len(X_scaled), 200, replace=False)
            self.gp_model.fit(X_scaled[indices], y_scaled[indices])
        else:
            self.gp_model.fit(X_scaled, y_scaled)
        
        logger.info("GP trained")
        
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
            features = [params['R_load'], params.get('V_out', 5.0), V_supply, V_supply - params.get('V_out', 5.0)]
        else:
            features = [params['duty'], params['L_uH'], params['R_load'], V_supply, params['duty'] * V_supply]
        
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
# CIRCUIT ENCODER
# =============================================================================
class CircuitEncoder:
    @staticmethod
    def encode(R: float, V_led: float, I_mA: float, circuit_type: str = 'led') -> np.ndarray:
        if circuit_type == 'led':
            vector = np.array([np.log10(max(R, 1)), V_led, I_mA / 10, R * I_mA / 1000, V_led / (I_mA + 0.1) * 1000])
        elif circuit_type == 'regulator':
            vector = np.array([np.log10(max(R, 1)), V_led, I_mA / 10, R * I_mA / 1000, 5.0])
        else:
            vector = np.array([R / 100, V_led / 10, I_mA / 100, R * I_mA / 10000, V_led / (I_mA + 1)])
        return vector

# =============================================================================
# PHYSICS ENGINE
# =============================================================================
class CircuitPhysics:
    def __init__(self):
        self.evaluation_count = 0
    
    def evaluate(self, V_supply: float, params: Dict, circuit_type: str) -> Dict:
        self.evaluation_count += 1
        
        if circuit_type == 'led':
            return self.evaluate_led(V_supply, params['R'], params['V_led'], params['I_mA'])
        elif circuit_type == 'regulator':
            return self.evaluate_regulator(V_supply, params['R_load'], params.get('V_out', 5.0))
        else:
            return self.evaluate_buck(V_supply, params['duty'], params['L_uH'], params['R_load'])
    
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
            
            is_safe = (P_resistor < 0.25 and I_actual < 0.030 and V_led < 3.5 and 
                      V_resistor >= 0 and R >= 10 and efficiency > 20)
            
            return {
                'efficiency': max(0, efficiency), 'power_mW': P_resistor * 1000,
                'current_actual': I_actual * 1000, 'is_safe': is_safe,
                'type': 'LED Circuit', 'R': R, 'V_led': V_led, 
                'I_mA': I_actual * 1000, 'V_supply': V_supply
            }
        except:
            return self._error_result('LED Circuit')
    
    def evaluate_regulator(self, V_supply: float, R_load: float, V_out: float = 5.0) -> Dict:
        try:
            R_load = np.clip(R_load, 5, 1000)
            I_load = V_out / R_load if R_load > 0 else 0
            P_dissipation = (V_supply - V_out) * I_load
            efficiency = (V_out / V_supply * 100) if V_supply > V_out else 0
            
            is_safe = (P_dissipation < 1.0 and I_load < 1.0 and 
                      V_supply >= V_out + 2.0 and V_supply <= 35)
            
            return {
                'efficiency': max(0, efficiency), 'power_mW': P_dissipation * 1000,
                'current_actual': I_load * 1000, 'is_safe': is_safe,
                'type': 'Voltage Regulator', 'R_load': R_load, 'V_out': V_out,
                'I_mA': I_load * 1000, 'V_supply': V_supply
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
            
            efficiency = max(0, min(98, (1 - 0.02 - I_out * 0.1) * 100))
            
            P_out = V_out * I_out
            P_in = P_out / (efficiency / 100 + 0.01)
            P_loss = P_in - P_out
            
            is_safe = (V_out < 20 and I_out < 2.0 and P_loss < 2.0 and duty >= 0.1 and duty <= 0.9)
            
            return {
                'efficiency': efficiency, 'power_mW': P_loss * 1000,
                'current_actual': I_out * 1000, 'is_safe': is_safe,
                'type': 'Buck Converter', 'duty_cycle': duty * 100,
                'V_out': V_out, 'L_uH': L_uH, 'R_load': R_load,
                'I_mA': I_out * 1000, 'V_supply': V_supply
            }
        except:
            return self._error_result('Buck Converter')
    
    def _error_result(self, circuit_type: str) -> Dict:
        return {'efficiency': 0, 'power_mW': 9999, 'current_actual': 0, 
                'is_safe': False, 'type': circuit_type, 'error': True}

# =============================================================================
# OPTIMIZER
# =============================================================================
class SmartGradientOptimizer:
    def __init__(self, physics: CircuitPhysics):
        self.physics = physics
    
    def optimize(self, V_supply: float, circuit_type: str, goal: str,
                 learning_rate: float, max_iter: int = 150, design_id: int = 0,
                 target_current: Optional[float] = None) -> Dict:
        
        params, _ = self._initialize_diverse(circuit_type, V_supply, design_id, target_current)
        
        path = []
        gradients = []
        unsafe_count = 0
        
        # DIVERSITY INJECTION
        actual_lr = learning_rate * np.random.uniform(0.7, 1.3)
        exploration_noise = 0.05 + np.random.uniform(0, 0.1)
        momentum = np.random.uniform(0.5, 0.9)
        velocity = {k: 0 for k in params.keys()}
        
        best_score = -999999
        no_improvement_count = 0
        
        for i in range(max_iter):
            current = self.physics.evaluate(V_supply, params, circuit_type)
            
            path.append({
                'iteration': i, **params,
                'efficiency': current['efficiency'],
                'power': current['power_mW'],
                'is_safe': current['is_safe']
            })
            
            if not current['is_safe']:
                unsafe_count += 1
                if unsafe_count > 5:
                    params, _ = self._initialize_diverse(circuit_type, V_supply, design_id, target_current)
                    unsafe_count = 0
                    actual_lr *= 0.5
                    velocity = {k: 0 for k in params.keys()}
                continue
            
            unsafe_count = 0
            
            grad = self._compute_gradient(V_supply, params, circuit_type, goal, target_current)
            grad_norm = np.sqrt(sum(g**2 for g in grad.values()))
            gradients.append({'iteration': i, **{f'grad_{k}': v for k, v in grad.items()}, 'grad_norm': grad_norm})
            
            current_score = self._score(current, goal, target_current)
            
            if current_score > best_score:
                best_score = current_score
                no_improvement_count = 0
                actual_lr *= 1.05
            else:
                no_improvement_count += 1
                if no_improvement_count > 10:
                    actual_lr *= 0.9
                    no_improvement_count = 0
            
            for key in params.keys():
                grad_val = grad.get(key, 0)
                noise = np.random.randn() * exploration_noise * abs(grad_val)
                velocity[key] = momentum * velocity[key] + actual_lr * (grad_val + noise)
                params[key] += velocity[key]
            
            params = self._clamp_params(params, circuit_type)
            
            if grad_norm < 0.005 and i > 30:
                break
        
        final = self.physics.evaluate(V_supply, params, circuit_type)
        
        return {
            **final, **params,
            'optimization_path': path,
            'gradients': gradients,
            'iterations_used': len(path),
            'target_current': target_current
        }
    
    def _initialize_diverse(self, circuit_type: str, V_supply: float, 
                           design_id: int, target_current: Optional[float] = None) -> Tuple[Dict, List]:
        np.random.seed(design_id)
        
        if circuit_type == 'led':
            region = design_id % 4
            
            if target_current is not None:
                V_led_estimate = 2.0 + np.random.uniform(-0.3, 0.3)
                R_ideal = (V_supply - V_led_estimate) / (target_current / 1000)
                R_ideal = np.clip(R_ideal, 100, 1500)
                
                if region == 0:
                    R_base = R_ideal * np.random.uniform(0.7, 0.9)
                    I_base = target_current * np.random.uniform(0.9, 1.1)
                elif region == 1:
                    R_base = R_ideal * np.random.uniform(0.9, 1.1)
                    I_base = target_current * np.random.uniform(0.95, 1.05)
                elif region == 2:
                    R_base = R_ideal * np.random.uniform(1.1, 1.3)
                    I_base = target_current * np.random.uniform(0.85, 0.95)
                else:
                    R_base = R_ideal * np.random.uniform(0.8, 1.2)
                    I_base = target_current * np.random.uniform(0.9, 1.1)
                
                params = {'R': np.clip(R_base, 100, 1500), 'V_led': V_led_estimate, 'I_mA': np.clip(I_base, 8, 28)}
            else:
                if region == 0:
                    params = {'R': np.random.uniform(100, 400), 'V_led': np.random.uniform(1.8, 2.5), 'I_mA': np.random.uniform(20, 28)}
                elif region == 1:
                    params = {'R': np.random.uniform(400, 800), 'V_led': np.random.uniform(2.0, 2.8), 'I_mA': np.random.uniform(15, 22)}
                elif region == 2:
                    params = {'R': np.random.uniform(800, 1300), 'V_led': np.random.uniform(2.2, 3.0), 'I_mA': np.random.uniform(8, 15)}
                else:
                    params = {'R': np.random.uniform(100, 1500), 'V_led': np.random.uniform(1.8, 3.3), 'I_mA': np.random.uniform(8, 28)}
            
            names = ['R', 'V_led', 'I_mA']
            
        elif circuit_type == 'regulator':
            region = design_id % 3
            if region == 0:
                params = {'R_load': np.random.uniform(20, 100), 'V_out': 5.0}
            elif region == 1:
                params = {'R_load': np.random.uniform(100, 250), 'V_out': 5.0}
            else:
                params = {'R_load': np.random.uniform(250, 400), 'V_out': 5.0}
            names = ['R_load', 'V_out']
            
        else:
            region = design_id % 3
            if region == 0:
                params = {'duty': np.random.uniform(0.2, 0.4), 'L_uH': np.random.uniform(20, 150), 'R_load': np.random.uniform(10, 60)}
            elif region == 1:
                params = {'duty': np.random.uniform(0.4, 0.6), 'L_uH': np.random.uniform(150, 350), 'R_load': np.random.uniform(60, 110)}
            else:
                params = {'duty': np.random.uniform(0.6, 0.8), 'L_uH': np.random.uniform(350, 500), 'R_load': np.random.uniform(110, 150)}
            names = ['duty', 'L_uH', 'R_load']
        
        np.random.seed(None)
        return params, names
    
    def _compute_gradient(self, V_supply: float, params: Dict, circuit_type: str, 
                          goal: str, target_current: Optional[float] = None) -> Dict:
        base = self.physics.evaluate(V_supply, params, circuit_type)
        base_score = self._score(base, goal, target_current)
        
        gradients = {}
        delta = 0.1
        
        for key in params.keys():
            if key == 'V_out' and circuit_type == 'regulator':
                continue
            
            params_plus = params.copy()
            params_plus[key] = params[key] + delta
            
            result_plus = self.physics.evaluate(V_supply, params_plus, circuit_type)
            score_plus = self._score(result_plus, goal, target_current)
            
            gradients[key] = (score_plus - base_score) / delta
        
        return gradients
    
    def _score(self, result: Dict, goal: str, target_current: Optional[float] = None) -> float:
        if not result['is_safe']:
            return -1000
        
        base_score = 0
        
        if goal == 'efficiency':
            base_score = result['efficiency']
        elif goal == 'power':
            base_score = -result['power_mW']
        elif goal == 'cost':
            base_score = result['efficiency'] - result['current_actual'] * 0.1
        else:
            base_score = result['efficiency'] - result['power_mW'] * 0.05
        
        if target_current is not None:
            actual_current = result.get('current_actual', 0)
            current_error = abs(actual_current - target_current)
            
            if current_error < 2:
                penalty = 0
            elif current_error < 5:
                penalty = current_error * 2
            else:
                penalty = 10 + current_error * 5
            
            base_score -= penalty
        
        return base_score
    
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
# STREAMLIT - SIMPLIFIED VISUALIZATION (rest of code follows same pattern)
# =============================================================================

def main():
    st.set_page_config(page_title="Circuit Optimizer", page_icon="⚡", layout="wide")
    
    if 'optimization_complete' not in st.session_state:
        st.session_state.optimization_complete = False
        st.session_state.designs = []
        st.session_state.physics = CircuitPhysics()
        st.session_state.ml_surrogate = None
    
    st.title("⚡ AI Circuit Optimizer")
    st.markdown("---")
    
    with st.sidebar:
        st.header("⚙️ Config")
        
        circuit_type = st.selectbox("Circuit", ["LED Circuit", "Voltage Regulator (LM7805)", "Buck Converter"])
        circuit_map = {"LED Circuit": "led", "Voltage Regulator (LM7805)": "regulator", "Buck Converter": "buck"}
        circuit_key = circuit_map[circuit_type]
        
        V_supply = st.slider("Supply Voltage (V)", 3.0, 24.0, 5.0, 0.5)
        
        target_current = None
        if circuit_key == 'led':
            target_current = st.slider("Target Current (mA)", 5, 50, 20)
        
        goal = st.selectbox("Goal", ["efficiency", "power", "cost", "balanced"])
        num_designs = st.number_input("Designs", 1, 50, 25, 1)
        learning_rate = st.slider("Learning Rate", 0.05, 1.0, 0.15, 0.05)
        max_iter = st.slider("Max Iterations", 50, 300, 150, 50)
        
        if st.button("🚀 Run", type="primary"):
            run_optimization(V_supply, circuit_key, goal, num_designs, learning_rate, max_iter, target_current)
    
    if st.session_state.optimization_complete:
        st.success(f"✅ {len(st.session_state.designs)} designs generated")
        
        # Show ML status
        if st.session_state.ml_surrogate and st.session_state.ml_surrogate.is_trained:
            st.info(f"🧠 ML Surrogate: Trained on {st.session_state.ml_surrogate.training_size} designs")
        else:
            st.warning("ML Surrogate: Not trained (need 20+ designs)")

def run_optimization(V_supply, circuit_type, goal, num_designs, learning_rate, max_iter, target_current):
    logger.info("="*80)
    logger.info(f"OPTIMIZATION START: {num_designs} designs")
    
    st.session_state.physics = CircuitPhysics()
    optimizer = SmartGradientOptimizer(st.session_state.physics)
    
    designs = []
    progress = st.progress(0)
    
    for i in range(num_designs):
        result = optimizer.optimize(V_supply, circuit_type, goal, learning_rate, max_iter, i, target_current)
        designs.append(result)
        logger.info(f"Design {i+1}: {result.get('efficiency', 0):.1f}% eff, {result.get('I_mA', 0):.1f}mA")
        progress.progress((i+1)/num_designs)
    
    designs.sort(key=lambda x: x.get('efficiency', 0), reverse=True)
    
    # TRAIN ML SURROGATE
    if len(designs) >= 20:
        try:
            logger.info("Training ML surrogate...")
            surrogate = MLSurrogate(circuit_type)
            if surrogate.train(designs, V_supply):
                st.session_state.ml_surrogate = surrogate
                logger.info(f"✅ ML trained: {surrogate.training_size} designs")
            else:
                logger.warning("ML training returned False")
        except Exception as e:
            logger.error(f"ML training error: {e}")
            import traceback
            logger.error(traceback.format_exc())
    else:
        logger.warning(f"Not enough designs for ML: {len(designs)}/20")
    
    st.session_state.designs = designs
    st.session_state.optimization_complete = True
    
    logger.info("="*80)
    st.rerun()

if __name__ == "__main__":
    main()