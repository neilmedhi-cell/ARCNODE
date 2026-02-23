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
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from datetime import datetime
from scipy.stats import norm

# Try to import XGBoost, fall back to sklearn if not available
try:
    import xgboost as xgb
    HAS_XGBOOST = True
    logger_init = logging.getLogger(__name__)
    logger_init.info("XGBoost loaded successfully")
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    HAS_XGBOOST = False
    logger_init = logging.getLogger(__name__)
    logger_init.warning("XGBoost not available, using sklearn GradientBoostingRegressor")

# =============================================================================
# LOGGING SETUP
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
# ML SURROGATE MODEL - XGBoost + Gaussian Process
# =============================================================================

class MLSurrogate:
    """Machine learning surrogate with REAL XGBoost + Gaussian Process for active learning"""
    
    def __init__(self, circuit_type: str):
        self.circuit_type = circuit_type
        self.xgb_model = None
        self.gp_model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_trained = False
        self.training_size = 0
        self.best_efficiency = 0.0  # Track best seen for acquisition
        self.X_observed = None
        self.y_observed = None
    
    def _extract_features(self, d: Dict, V_supply: float) -> List[float]:
        """Extract features from design dict"""
        if self.circuit_type == 'led':
            R = d.get('R', 0)
            V_led = d.get('V_led', 0)
            I_mA = d.get('I_mA', 0)
            return [
                np.log10(max(R, 1)),  # Log scale for better learning
                V_led,
                np.log10(max(I_mA, 0.1)),
                V_supply,
                R * I_mA / 1000,  # Power term
                V_led / (I_mA + 0.1) * 100,  # Efficiency proxy
                (V_supply - V_led) / (R + 1) * 1000  # Ohm's law current
            ]
        elif self.circuit_type == 'regulator':
            R_load = d.get('R_load', 0)
            V_out = d.get('V_out', 5.0)
            return [
                np.log10(max(R_load, 1)),
                V_out,
                V_supply,
                V_supply - V_out,  # Dropout
                V_out / R_load if R_load > 0 else 0  # Current
            ]
        else:  # buck
            duty = d.get('duty_cycle', d.get('duty', 0))
            if duty > 1:
                duty = duty / 100  # Normalize if percentage
            L_uH = d.get('L_uH', 0)
            R_load = d.get('R_load', 0)
            return [
                duty,
                np.log10(max(L_uH, 1)),
                np.log10(max(R_load, 1)),
                V_supply,
                duty * V_supply  # Output voltage estimate
            ]
    
    def train(self, designs: List[Dict], V_supply: float) -> bool:
        """Train on design evaluations with real XGBoost"""
        
        # Filter to safe designs only
        safe_designs = [d for d in designs if d.get('is_safe', False)]
        if len(safe_designs) < 10:
            logger.warning(f"Not enough safe designs to train: {len(safe_designs)}")
            return False
        
        X_data = []
        y_data = []
        
        for d in safe_designs:
            features = self._extract_features(d, V_supply)
            X_data.append(features)
            eff = d.get('efficiency', 0)
            y_data.append(eff)
            self.best_efficiency = max(self.best_efficiency, eff)
        
        X_array = np.array(X_data)
        y_array = np.array(y_data).reshape(-1, 1)
        
        # Store for acquisition function
        self.X_observed = X_array
        self.y_observed = y_array.ravel()
        
        X_scaled = self.scaler_X.fit_transform(X_array)
        y_scaled = self.scaler_y.fit_transform(y_array).ravel()
        
        # Train with REAL XGBoost or fallback
        try:
            if HAS_XGBOOST:
                self.xgb_model = xgb.XGBRegressor(
                    n_estimators=150,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    verbosity=0
                )
                logger.info("Training with XGBoost")
            else:
                self.xgb_model = GradientBoostingRegressor(
                    n_estimators=150,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    random_state=42
                )
                logger.info("Training with sklearn GradientBoostingRegressor")
            
            self.xgb_model.fit(X_scaled, y_scaled)
        except Exception as e:
            logger.error(f"XGBoost training failed: {e}")
            return False
        
        # Train Gaussian Process for uncertainty
        kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))
        self.gp_model = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=5,
            alpha=0.1,
            random_state=42
        )
        
        try:
            if len(X_scaled) > 200:
                indices = np.random.choice(len(X_scaled), 200, replace=False)
                self.gp_model.fit(X_scaled[indices], y_scaled[indices])
            else:
                self.gp_model.fit(X_scaled, y_scaled)
        except Exception as e:
            logger.warning(f"GP training failed, will use XGBoost only: {e}")
            self.gp_model = None
        
        self.is_trained = True
        self.training_size = len(X_data)
        logger.info(f"ML Surrogate trained on {self.training_size} designs, best_eff={self.best_efficiency:.1f}%")
        return True
    
    def predict(self, params: dict, V_supply: float) -> Tuple[float, float]:
        """Predict efficiency and uncertainty"""
        if not self.is_trained:
            return 0.0, 100.0
        
        features = self._extract_features(params, V_supply)
        X = np.array([features])
        
        try:
            X_scaled = self.scaler_X.transform(X)
            y_pred_scaled = self.xgb_model.predict(X_scaled)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))[0, 0]
            
            if self.gp_model is not None:
                _, std = self.gp_model.predict(X_scaled, return_std=True)
                uncertainty = std[0] * self.scaler_y.scale_[0]
            else:
                uncertainty = 5.0  # Default uncertainty
            
            return float(y_pred), float(max(uncertainty, 0.1))
        except Exception as e:
            logger.warning(f"Prediction failed: {e}")
            return 0.0, 100.0
    
    def acquisition_ei(self, params: dict, V_supply: float, xi: float = 0.01) -> float:
        """Expected Improvement acquisition function for Bayesian optimization"""
        if not self.is_trained:
            return float('inf')  # High value = should explore
        
        mu, sigma = self.predict(params, V_supply)
        
        if sigma <= 0:
            return 0.0
        
        # Expected Improvement
        with np.errstate(divide='ignore', invalid='ignore'):
            improvement = mu - self.best_efficiency - xi
            Z = improvement / sigma
            ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
            ei = np.where(sigma > 0, ei, 0.0)
        
        return float(ei)
    
    def acquisition_ucb(self, params: dict, V_supply: float, kappa: float = 2.0) -> float:
        """Upper Confidence Bound acquisition function"""
        if not self.is_trained:
            return float('inf')
        
        mu, sigma = self.predict(params, V_supply)
        return float(mu + kappa * sigma)  # Optimistic estimate
    
    def suggest_next_point(self, V_supply: float, n_candidates: int = 100) -> Dict:
        """Suggest next point to evaluate using acquisition function"""
        if not self.is_trained:
            return {}
        
        best_ei = -float('inf')
        best_params = None
        
        for _ in range(n_candidates):
            # Generate random candidate
            if self.circuit_type == 'led':
                params = {
                    'R': 10 ** np.random.uniform(1, 5),  # 10 to 100k
                    'V_led': np.random.uniform(0.5, 12),
                    'I_mA': 10 ** np.random.uniform(-1, 3)  # 0.1 to 1000
                }
            elif self.circuit_type == 'regulator':
                params = {
                    'R_load': 10 ** np.random.uniform(0, 3),
                    'V_out': 5.0
                }
            else:
                params = {
                    'duty': np.random.uniform(0.05, 0.95),
                    'L_uH': 10 ** np.random.uniform(0, 3),
                    'R_load': 10 ** np.random.uniform(0, 3)
                }
            
            ei = self.acquisition_ei(params, V_supply)
            if ei > best_ei:
                best_ei = ei
                best_params = params
        
        return best_params if best_params else {}
    
    def get_feature_importance(self) -> Dict:
        """Get feature importance from XGBoost"""
        if not self.is_trained or self.xgb_model is None:
            return {}
        
        try:
            importance = self.xgb_model.feature_importances_
            
            if self.circuit_type == 'led':
                features = ['log(R)', 'V_led', 'log(I)', 'V_supply', 'Power', 'Eff_proxy', 'I_ohm']
            elif self.circuit_type == 'regulator':
                features = ['log(R_load)', 'V_out', 'V_supply', 'Dropout', 'Current']
            else:
                features = ['Duty', 'log(L)', 'log(R)', 'V_supply', 'V_out_est']
            
            # Handle mismatch
            if len(importance) != len(features):
                features = [f'Feature_{i}' for i in range(len(importance))]
            
            return dict(zip(features, importance))
        except Exception as e:
            logger.warning(f"Could not get feature importance: {e}")
            return {}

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
# PHYSICS ENGINE - All Circuit Types
# =============================================================================

class CircuitPhysics:
    """Real physics for all circuit types"""
    
    def __init__(self):
        self.evaluation_count = 0
    
    def evaluate(self, V_supply: float, params: Dict, circuit_type: str) -> Dict:
        """Universal evaluator"""
        self.evaluation_count += 1
        
        if circuit_type == 'led':
            return self.evaluate_led(V_supply, params['R'], params['V_led'], params['I_mA'])
        elif circuit_type == 'regulator':
            return self.evaluate_regulator(V_supply, params['R_load'], params.get('V_out', 5.0))
        else:
            return self.evaluate_buck(V_supply, params['duty'], params['L_uH'], params['R_load'])
    
    def evaluate_led(self, V_supply: float, R: float, V_led: float, I_mA: float) -> Dict:
        """LED circuit with robust safety"""
        try:
            # Clamp inputs to physical limits FIRST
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
            
            # Multi-level safety checks
            is_safe = (
                P_resistor < 0.25 and      # 1/4W limit
                I_actual < 0.030 and        # 30mA LED max
                V_led < 3.5 and             # LED breakdown
                V_resistor >= 0 and         # Valid voltage drop
                R >= 10 and                 # Minimum resistance
                efficiency > 20             # Minimum reasonable efficiency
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
        """LM7805 regulator"""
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
        """Buck converter"""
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
            P_in = P_out / (efficiency / 100 + 0.01)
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
    """Gradient descent with adaptive learning and safety recovery"""
    
    def __init__(self, physics: CircuitPhysics):
        self.physics = physics
    
    def optimize(self, V_supply: float, circuit_type: str, goal: str,
                 learning_rate: float, max_iter: int = 150, design_id: int = 0,
                 target_current: Optional[float] = None) -> Dict:
        """Smart optimization with DIVERSITY injection and current targeting"""
        
        # Initialize with DIFFERENT regions based on design_id
        params, param_names = self._initialize_diverse(circuit_type, V_supply, goal, design_id, target_current)
        
        path = []
        gradients = []
        unsafe_count = 0
        
        # INJECT RANDOMNESS
        actual_lr = learning_rate * np.random.uniform(0.7, 1.3)
        exploration_noise = 0.05 + np.random.uniform(0, 0.1)
        momentum = np.random.uniform(0.5, 0.9)
        velocity = {k: 0 for k in params.keys()}
        
        best_score = -999999
        no_improvement_count = 0
        
        for i in range(max_iter):
            # Evaluate
            current = self.physics.evaluate(V_supply, params, circuit_type)
            
            path.append({
                'iteration': i,
                **params,
                'efficiency': current['efficiency'],
                'power': current['power_mW'],
                'is_safe': current['is_safe']
            })
            
            # Safety recovery
            if not current['is_safe']:
                unsafe_count += 1
                if unsafe_count > 5:
                    params, _ = self._initialize_diverse(circuit_type, V_supply, goal, design_id, target_current)
                    unsafe_count = 0
                    actual_lr *= 0.5
                    velocity = {k: 0 for k in params.keys()}
                continue
            
            unsafe_count = 0
            
            # Compute gradient WITH current penalty
            grad = self._compute_gradient(V_supply, params, circuit_type, goal, target_current)
            
            grad_norm = np.sqrt(sum(g**2 for g in grad.values()))
            gradients.append({
                'iteration': i,
                **{f'grad_{k}': v for k, v in grad.items()},
                'grad_norm': grad_norm
            })
            
            # Adaptive LR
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
            
            # Update with MOMENTUM
            for key in params.keys():
                grad_val = grad.get(key, 0)
                noise = np.random.randn() * exploration_noise * abs(grad_val)
                velocity[key] = momentum * velocity[key] + actual_lr * (grad_val + noise)
                params[key] += velocity[key]
            
            # Clamp
            params = self._clamp_params(params, circuit_type)
            
            # Convergence check
            if grad_norm < 0.005 and i > 30:
                break
        
        final = self.physics.evaluate(V_supply, params, circuit_type)
        
        return {
            **final,
            **params,
            'optimization_path': path,
            'gradients': gradients,
            'iterations_used': len(path),
            'target_current': target_current
        }
    
    def _initialize_diverse(self, circuit_type: str, V_supply: float, goal: str, 
                           design_id: int, target_current: Optional[float] = None) -> Tuple[Dict, List]:
        """Initialize in DIFFERENT regions with current targeting"""
        
        np.random.seed(design_id)
        
        if circuit_type == 'led':
            region = design_id % 4
            
            # If target current specified, calculate ideal R first
            if target_current is not None:
                # Start near ideal resistance for target current
                V_led_estimate = 2.0 + np.random.uniform(-0.3, 0.3)
                R_ideal = (V_supply - V_led_estimate) / (target_current / 1000)
                R_ideal = np.clip(R_ideal, 100, 1500)
                
                # Add region-based variation around ideal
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
                
                params = {
                    'R': np.clip(R_base, 100, 1500),
                    'V_led': V_led_estimate,
                    'I_mA': np.clip(I_base, 8, 28)
                }
            else:
                # Original region-based initialization
                if region == 0:
                    params = {
                        'R': np.random.uniform(100, 400),
                        'V_led': np.random.uniform(1.8, 2.5),
                        'I_mA': np.random.uniform(20, 28)
                    }
                elif region == 1:
                    params = {
                        'R': np.random.uniform(400, 800),
                        'V_led': np.random.uniform(2.0, 2.8),
                        'I_mA': np.random.uniform(15, 22)
                    }
                elif region == 2:
                    params = {
                        'R': np.random.uniform(800, 1300),
                        'V_led': np.random.uniform(2.2, 3.0),
                        'I_mA': np.random.uniform(8, 15)
                    }
                else:
                    params = {
                        'R': np.random.uniform(100, 1500),
                        'V_led': np.random.uniform(1.8, 3.3),
                        'I_mA': np.random.uniform(8, 28)
                    }
            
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
            
        else:  # buck
            region = design_id % 3
            if region == 0:
                params = {
                    'duty': np.random.uniform(0.2, 0.4),
                    'L_uH': np.random.uniform(20, 150),
                    'R_load': np.random.uniform(10, 60)
                }
            elif region == 1:
                params = {
                    'duty': np.random.uniform(0.4, 0.6),
                    'L_uH': np.random.uniform(150, 350),
                    'R_load': np.random.uniform(60, 110)
                }
            else:
                params = {
                    'duty': np.random.uniform(0.6, 0.8),
                    'L_uH': np.random.uniform(350, 500),
                    'R_load': np.random.uniform(110, 150)
                }
            names = ['duty', 'L_uH', 'R_load']
        
        # Reset seed
        np.random.seed(None)
        
        return params, names
    
    def _compute_gradient(self, V_supply: float, params: Dict, 
                          circuit_type: str, goal: str, target_current: Optional[float] = None) -> Dict:
        """Compute gradient for all parameters WITH current penalty"""
        
        base = self.physics.evaluate(V_supply, params, circuit_type)
        base_score = self._score(base, goal, target_current)
        
        gradients = {}
        delta = 0.1
        
        for key in params.keys():
            if key == 'V_out' and circuit_type == 'regulator':
                continue  # Fixed parameter
            
            # Compute derivative
            params_plus = params.copy()
            params_plus[key] = params[key] + delta
            
            result_plus = self.physics.evaluate(V_supply, params_plus, circuit_type)
            score_plus = self._score(result_plus, goal, target_current)
            
            gradients[key] = (score_plus - base_score) / delta
        
        return gradients
    
    def _score(self, result: Dict, goal: str, target_current: Optional[float] = None) -> float:
        """Score based on optimization goal WITH current target penalty"""
        if not result['is_safe']:
            return -1000  # Heavy penalty
        
        base_score = 0
        
        if goal == 'efficiency':
            base_score = result['efficiency']
        elif goal == 'power':
            base_score = -result['power_mW']
        elif goal == 'cost':
            base_score = result['efficiency'] - result['current_actual'] * 0.1
        else:  # balanced
            base_score = result['efficiency'] - result['power_mW'] * 0.05
        
        # CURRENT TARGET PENALTY (if specified)
        if target_current is not None:
            actual_current = result.get('current_actual', 0)
            current_error = abs(actual_current - target_current)
            
            # Penalty scales with deviation
            if current_error < 2:  # Within 2mA tolerance
                penalty = 0
            elif current_error < 5:  # 2-5mA off
                penalty = current_error * 2
            else:  # >5mA off - heavy penalty
                penalty = 10 + current_error * 5
            
            base_score -= penalty
            
            logger.debug(f"Current: target={target_current:.1f}mA, actual={actual_current:.1f}mA, error={current_error:.1f}mA, penalty={penalty:.1f}")
        
        return base_score
    
    def _clamp_params(self, params: Dict, circuit_type: str) -> Dict:
        """Clamp to valid ranges"""
        if circuit_type == 'led':
            params['R'] = np.clip(params['R'], 1, 100000)  # Wide exploration range
            params['V_led'] = np.clip(params['V_led'], 0.5, 12.0)  # Wide LED types (IR to UV)
            params['I_mA'] = np.clip(params['I_mA'], 0.01, 1000)  # µLEDs to power LEDs
        elif circuit_type == 'regulator':
            params['R_load'] = np.clip(params['R_load'], 0.5, 10000)  # Very wide load range
        else:
            params['duty'] = np.clip(params['duty'], 0.01, 0.99)  # Nearly full range
            params['L_uH'] = np.clip(params['L_uH'], 0.1, 10000)  # Tiny to large inductors
            params['R_load'] = np.clip(params['R_load'], 0.5, 10000)  # Wide range
        
        return params

# =============================================================================
# CIRCUIT MUTATOR - NAS-Style Architecture Exploration
# =============================================================================

class CircuitMutator:
    """Mutates circuit designs to explore novel architectures - inspired by NEAT/NVIDIA"""
    
    def __init__(self, circuit_type: str):
        self.circuit_type = circuit_type
    
    def mutate(self, design: Dict, mutation_strength: float = 0.15) -> Dict:
        """Apply random mutations - Gaussian perturbation with adaptive step"""
        mutated = design.copy()
        
        for key in mutated:
            if key in ['efficiency', 'power_mW', 'is_safe', 'type', 'current_actual', 
                       'optimization_path', 'gradients', 'iterations_used', 'V_supply',
                       'error', 'target_current']:
                continue  # Skip non-parameter fields
            
            if isinstance(mutated[key], (int, float)):
                # Log-scale mutation for large-range parameters
                if key in ['R', 'R_load', 'L_uH'] and mutated[key] > 0:
                    log_val = np.log10(max(mutated[key], 0.1))
                    log_val += np.random.randn() * mutation_strength
                    mutated[key] = 10 ** log_val
                else:
                    # Linear mutation for bounded parameters
                    mutated[key] *= (1 + np.random.randn() * mutation_strength)
        
        return mutated
    
    def crossover(self, parent1: Dict, parent2: Dict) -> Dict:
        """Combine two designs - genetic algorithm style"""
        child = {}
        
        param_keys = ['R', 'V_led', 'I_mA', 'R_load', 'V_out', 'duty', 'duty_cycle', 'L_uH']
        
        for key in param_keys:
            if key in parent1 and key in parent2:
                alpha = np.random.uniform(0.3, 0.7)
                child[key] = alpha * parent1[key] + (1 - alpha) * parent2[key]
            elif key in parent1:
                child[key] = parent1[key]
            elif key in parent2:
                child[key] = parent2[key]
        
        return child
    
    def latin_hypercube_init(self, n_samples: int, V_supply: float) -> List[Dict]:
        """Generate diverse initial designs using Latin Hypercube Sampling"""
        designs = []
        
        if self.circuit_type == 'led':
            R_samples = np.linspace(1, 5, n_samples)  # log10 scale
            V_samples = np.linspace(0.5, 12, n_samples)
            I_samples = np.linspace(-1, 3, n_samples)  # log10 scale
            
            np.random.shuffle(R_samples)
            np.random.shuffle(V_samples)
            np.random.shuffle(I_samples)
            
            for i in range(n_samples):
                designs.append({
                    'R': 10 ** R_samples[i],
                    'V_led': V_samples[i],
                    'I_mA': 10 ** I_samples[i]
                })
        
        elif self.circuit_type == 'regulator':
            R_samples = np.linspace(0, 4, n_samples)
            np.random.shuffle(R_samples)
            
            for i in range(n_samples):
                designs.append({'R_load': 10 ** R_samples[i], 'V_out': 5.0})
        
        else:  # buck
            duty_samples = np.linspace(0.05, 0.95, n_samples)
            L_samples = np.linspace(0, 4, n_samples)
            R_samples = np.linspace(0, 4, n_samples)
            
            np.random.shuffle(duty_samples)
            np.random.shuffle(L_samples)
            np.random.shuffle(R_samples)
            
            for i in range(n_samples):
                designs.append({
                    'duty': duty_samples[i],
                    'L_uH': 10 ** L_samples[i],
                    'R_load': 10 ** R_samples[i]
                })
        
        return designs


class ProgressiveOptimizer:
    """Ensures each generation improves on previous best - inspired by Noyron/NVIDIA"""
    
    def __init__(self, physics: CircuitPhysics, surrogate: MLSurrogate = None):
        self.physics = physics
        self.surrogate = surrogate
        self.mutator = None
        self.best_design = None
        self.best_efficiency = 0.0
        self.generation_history = []
        self.novelty_archive = []
    
    def set_circuit_type(self, circuit_type: str):
        self.mutator = CircuitMutator(circuit_type)
    
    def optimize_next(self, V_supply: float, circuit_type: str, goal: str,
                      n_mutations: int = 5, use_surrogate: bool = True) -> Dict:
        """Generate new design that attempts to beat previous best"""
        
        if self.mutator is None:
            self.set_circuit_type(circuit_type)
        
        candidates = []
        
        if self.best_design is not None:
            for _ in range(n_mutations):
                mutated = self.mutator.mutate(self.best_design, mutation_strength=0.2)
                candidates.append(mutated)
            
            if use_surrogate and self.surrogate and self.surrogate.is_trained:
                for _ in range(n_mutations):
                    suggested = self.surrogate.suggest_next_point(V_supply, n_candidates=50)
                    if suggested:
                        candidates.append(suggested)
            
            if len(self.novelty_archive) >= 2:
                for _ in range(2):
                    parent2 = np.random.choice(self.novelty_archive)
                    child = self.mutator.crossover(self.best_design, parent2)
                    candidates.append(child)
        else:
            candidates = self.mutator.latin_hypercube_init(n_mutations * 2, V_supply)
        
        best_candidate = None
        best_score = self.best_efficiency
        
        for candidate in candidates:
            result = self.physics.evaluate(V_supply, candidate, circuit_type)
            
            if result.get('is_safe', False) and result.get('efficiency', 0) > best_score:
                best_score = result['efficiency']
                best_candidate = {**result, **candidate}
        
        if best_candidate is not None:
            self.best_design = best_candidate
            self.best_efficiency = best_score
            self.generation_history.append({
                'generation': len(self.generation_history),
                'efficiency': best_score
            })
            
            if self._is_novel(best_candidate):
                self.novelty_archive.append(best_candidate)
                if len(self.novelty_archive) > 50:
                    self.novelty_archive.pop(0)
            
            logger.info(f"Progressive: New best efficiency = {best_score:.1f}%")
            return best_candidate
        
        return self._explore_novel_space(V_supply, circuit_type)
    
    def _is_novel(self, design: Dict, threshold: float = 0.1) -> bool:
        """Check if design is sufficiently different from archive"""
        if not self.novelty_archive:
            return True
        
        for archived in self.novelty_archive:
            distance = 0
            count = 0
            for key in ['R', 'V_led', 'I_mA', 'R_load', 'duty', 'L_uH']:
                if key in design and key in archived:
                    rel_diff = abs(design[key] - archived[key]) / (abs(archived[key]) + 1e-6)
                    distance += rel_diff
                    count += 1
            
            if count > 0 and distance / count < threshold:
                return False
        
        return True
    
    def _explore_novel_space(self, V_supply: float, circuit_type: str) -> Dict:
        """Aggressive exploration when no improvement found"""
        logger.info("Progressive: Exploring novel space...")
        
        candidates = self.mutator.latin_hypercube_init(20, V_supply)
        
        best_result = None
        best_eff = 0
        
        for candidate in candidates:
            result = self.physics.evaluate(V_supply, candidate, circuit_type)
            
            if result.get('is_safe', False):
                novelty_score = 1.0 if self._is_novel(candidate) else 0.5
                adjusted_eff = result['efficiency'] * novelty_score
                
                if adjusted_eff > best_eff:
                    best_eff = adjusted_eff
                    best_result = {**result, **candidate}
        
        if best_result:
            logger.info(f"Progressive: Novel design found with efficiency = {best_result.get('efficiency', 0):.1f}%")
            return best_result
        
        return {}

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def create_efficiency_landscape(V_supply: float, circuit_type: str, 
                                 physics: CircuitPhysics, designs: List[Dict]) -> go.Figure:
    """3D efficiency landscape heatmap - ALL CIRCUIT TYPES"""
    
    if circuit_type == 'led':
        # Create meshgrid for 2 parameters
        R_range = np.linspace(100, 1500, 40)
        V_led_range = np.linspace(1.8, 3.3, 40)
        R_grid, V_grid = np.meshgrid(R_range, V_led_range)
        
        # Fixed current for landscape
        I_fixed = 20
        
        # Compute efficiency at each point
        efficiency_grid = np.zeros_like(R_grid)
        
        for i in range(R_grid.shape[0]):
            for j in range(R_grid.shape[1]):
                result = physics.evaluate_led(V_supply, R_grid[i,j], V_grid[i,j], I_fixed)
                efficiency_grid[i,j] = result['efficiency'] if result['is_safe'] else 0
        
        # Create surface
        fig = go.Figure(data=[go.Surface(
            x=R_range,
            y=V_led_range,
            z=efficiency_grid,
            colorscale='Viridis',
            colorbar=dict(title="Efficiency (%)"),
            contours=dict(
                z=dict(show=True, usecolormap=True, highlightcolor="white", project=dict(z=True))
            )
        )])
        
        # Overlay design points on landscape
        for i, design in enumerate(designs[:10]):
            if design.get('is_safe', False):
                fig.add_trace(go.Scatter3d(
                    x=[design.get('R', 0)],
                    y=[design.get('V_led', 0)],
                    z=[design.get('efficiency', 0)],
                    mode='markers+text',
                    marker=dict(size=8, color='red', symbol='diamond'),
                    text=[f"#{i+1}"],
                    textposition="top center",
                    name=f'Design #{i+1}',
                    showlegend=False
                ))
        
        fig.update_layout(
            title=f"Efficiency Landscape: R vs V_led (I={I_fixed}mA fixed)",
            scene=dict(
                xaxis_title="Resistance (Ω)",
                yaxis_title="LED Voltage (V)",
                zaxis_title="Efficiency (%)",
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.3))
            ),
            height=700
        )
        
    elif circuit_type == 'regulator':
        # Regulator landscape: R_load vs V_supply
        R_range = np.linspace(20, 400, 40)
        V_range = np.linspace(max(7, V_supply-3), min(20, V_supply+3), 40)
        R_grid, V_grid = np.meshgrid(R_range, V_range)
        
        efficiency_grid = np.zeros_like(R_grid)
        
        for i in range(R_grid.shape[0]):
            for j in range(R_grid.shape[1]):
                result = physics.evaluate_regulator(V_grid[i,j], R_grid[i,j], 5.0)
                efficiency_grid[i,j] = result['efficiency'] if result['is_safe'] else 0
        
        fig = go.Figure(data=[go.Surface(
            x=R_range,
            y=V_range,
            z=efficiency_grid,
            colorscale='Viridis',
            colorbar=dict(title="Efficiency (%)"),
            contours=dict(
                z=dict(show=True, usecolormap=True, highlightcolor="white", project=dict(z=True))
            )
        )])
        
        # Overlay designs
        for i, design in enumerate(designs[:10]):
            if design.get('is_safe', False):
                fig.add_trace(go.Scatter3d(
                    x=[design.get('R_load', 0)],
                    y=[V_supply],
                    z=[design.get('efficiency', 0)],
                    mode='markers',
                    marker=dict(size=8, color='red', symbol='diamond'),
                    name=f'Design #{i+1}',
                    showlegend=False
                ))
        
        fig.update_layout(
            title="Efficiency Landscape: Load Resistance vs Supply Voltage",
            scene=dict(
                xaxis_title="Load Resistance (Ω)",
                yaxis_title="Supply Voltage (V)",
                zaxis_title="Efficiency (%)"
            ),
            height=700
        )
        
    else:  # buck
        # Buck landscape: duty cycle vs load resistance
        duty_range = np.linspace(0.2, 0.8, 40)
        R_range = np.linspace(10, 150, 40)
        D_grid, R_grid = np.meshgrid(duty_range, R_range)
        
        L_fixed = 100  # Fixed inductance
        
        efficiency_grid = np.zeros_like(D_grid)
        
        for i in range(D_grid.shape[0]):
            for j in range(D_grid.shape[1]):
                result = physics.evaluate_buck(V_supply, D_grid[i,j], L_fixed, R_grid[i,j])
                efficiency_grid[i,j] = result['efficiency'] if result['is_safe'] else 0
        
        fig = go.Figure(data=[go.Surface(
            x=duty_range * 100,  # Convert to percentage
            y=R_range,
            z=efficiency_grid,
            colorscale='Viridis',
            colorbar=dict(title="Efficiency (%)"),
            contours=dict(
                z=dict(show=True, usecolormap=True, highlightcolor="white", project=dict(z=True))
            )
        )])
        
        # Overlay designs
        for i, design in enumerate(designs[:10]):
            if design.get('is_safe', False):
                fig.add_trace(go.Scatter3d(
                    x=[design.get('duty_cycle', 0)],
                    y=[design.get('R_load', 0)],
                    z=[design.get('efficiency', 0)],
                    mode='markers',
                    marker=dict(size=8, color='red', symbol='diamond'),
                    name=f'Design #{i+1}',
                    showlegend=False
                ))
        
        fig.update_layout(
            title=f"Efficiency Landscape: Duty Cycle vs Load (L={L_fixed}μH fixed)",
            scene=dict(
                xaxis_title="Duty Cycle (%)",
                yaxis_title="Load Resistance (Ω)",
                zaxis_title="Efficiency (%)"
            ),
            height=700
        )
    
    return fig

def plot_realtime_optimization(designs: List[Dict], circuit_type: str) -> go.Figure:
    """Animated optimization paths"""
    
    fig = go.Figure()
    
    # Add path for each design
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow']
    
    for i, design in enumerate(designs[:8]):  # Show up to 8
        if 'optimization_path' in design:
            path = design['optimization_path']
            
            fig.add_trace(go.Scatter(
                x=[p['iteration'] for p in path],
                y=[p['efficiency'] for p in path],
                mode='lines+markers',
                name=f'Design #{i+1}',
                line=dict(width=2, color=colors[i % len(colors)]),
                marker=dict(size=4),
                hovertemplate='<b>Design #' + str(i+1) + '</b><br>' +
                              'Iteration: %{x}<br>' +
                              'Efficiency: %{y:.2f}%<br>' +
                              '<extra></extra>'
            ))
    
    fig.update_layout(
        title="Real-Time Optimization Convergence",
        xaxis_title="Iteration",
        yaxis_title="Efficiency (%)",
        hovermode='closest',
        height=500
    )
    
    return fig

def plot_3d_embeddings_animated(designs: List[Dict], circuit_type: str) -> go.Figure:
    """3D embeddings with animation frames"""
    
    encoder = CircuitEncoder()
    
    # Collect all intermediate states
    all_states = []
    design_ids = []
    iterations = []
    
    for design_id, design in enumerate(designs):
        if 'optimization_path' in design:
            for state in design['optimization_path']:
                if circuit_type == 'led':
                    vec = encoder.encode(state['R'], state.get('V_led', 2.0), 
                                       state.get('I_mA', 20), circuit_type)
                elif circuit_type == 'regulator':
                    vec = encoder.encode(state.get('R_load', 100), 5.0, 
                                       state.get('I_mA', 50), circuit_type)
                else:
                    vec = encoder.encode(state.get('duty', 0.5), state.get('V_out', 12),
                                       state.get('L_uH', 100), circuit_type)
                
                all_states.append(vec)
                design_ids.append(design_id)
                iterations.append(state['iteration'])
    
    if len(all_states) < 3:
        return go.Figure()
    
    # PCA to 3D
    states_array = np.array(all_states)
    pca = PCA(n_components=3)
    states_3d = pca.fit_transform(states_array)
    
    # Create animated scatter
    fig = go.Figure()
    
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow']
    
    for design_id in range(len(designs)):
        mask = np.array(design_ids) == design_id
        fig.add_trace(go.Scatter3d(
            x=states_3d[mask, 0],
            y=states_3d[mask, 1],
            z=states_3d[mask, 2],
            mode='markers+lines',
            name=f'Design #{design_id+1}',
            marker=dict(size=4, color=colors[design_id % len(colors)]),
            line=dict(width=2, color=colors[design_id % len(colors)])
        ))
    
    fig.update_layout(
        title="Design Space Exploration (3D Embeddings)",
        scene=dict(
            xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)",
            yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)",
            zaxis_title=f"PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)"
        ),
        height=600
    )
    
    return fig

# =============================================================================
# STREAMLIT APP
# =============================================================================

def main():
    st.set_page_config(
        page_title="Circuit Optimizer",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    if 'optimization_complete' not in st.session_state:
        st.session_state.optimization_complete = False
        st.session_state.designs = []
        st.session_state.physics = CircuitPhysics()
        st.session_state.ml_surrogate = None
    
    # Header
    st.title("⚡ AI Circuit Optimizer - Full Featured")
    st.markdown("**Hybrid Evolution + Gradient Descent + Real-Time Visualization**")
    st.markdown("---")
    
    # Sidebar controls - ALL OF THEM
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        circuit_type = st.selectbox(
            "Circuit Type",
            ["LED Circuit", "Voltage Regulator (LM7805)", "Buck Converter"],
            help="Select the type of circuit to optimize"
        )
        
        circuit_map = {
            "LED Circuit": "led",
            "Voltage Regulator (LM7805)": "regulator",
            "Buck Converter": "buck"
        }
        circuit_key = circuit_map[circuit_type]
        
        V_supply = st.slider(
            "Supply Voltage (V)",
            min_value=3.0,
            max_value=24.0,
            value=5.0,
            step=0.5,
            help="Input voltage to the circuit"
        )
        
        if circuit_key == 'led':
            target_current = st.slider(
                "Target Current (mA)",
                min_value=5,
                max_value=50,
                value=20,
                help="Desired LED current"
            )
        
        optimization_goal = st.selectbox(
            "Optimization Goal",
            ["efficiency", "power", "cost", "balanced"],
            format_func=lambda x: {
                "efficiency": "Maximum Efficiency",
                "power": "Minimum Power Loss",
                "cost": "Minimum Cost",
                "balanced": "Balanced"
            }[x],
            help="What to optimize for"
        )
        
        num_designs = st.number_input(
            "Number of Designs",
            min_value=1,
            max_value=50,
            value=5,
            step=1,
            help="How many designs to generate (more = slower)"
        )
        
        if num_designs > 20:
            st.warning("⚠️ >20 designs may take a while")
        
        learning_rate = st.slider(
            "Learning Rate (Lower = More Diversity)",
            min_value=0.05,
            max_value=1.0,
            value=0.15,
            step=0.05,
            help="⚠️ HIGH values = fast but designs collapse to same solution. LOW values = slower but diverse designs"
        )
        
        if learning_rate > 0.5:
            st.error("🔴 High learning rate will cause CUBE COLLAPSE - all designs will be identical!")
        
        max_iterations = st.slider(
            "Max Iterations",
            min_value=50,
            max_value=300,
            value=150,
            step=50,
            help="Maximum optimization steps per design"
        )
        
        st.markdown("---")
        
        if st.button("🚀 Run Optimization", type="primary", use_container_width=True):
            with st.spinner("Running optimization..."):
                run_optimization(
                    V_supply=V_supply,
                    circuit_type=circuit_key,
                    goal=optimization_goal,
                    num_designs=num_designs,
                    learning_rate=learning_rate,
                    max_iterations=max_iterations
                )
        
        if st.session_state.optimization_complete:
            st.markdown("---")
            st.metric("Total Evaluations", st.session_state.physics.evaluation_count)
            
            safe_count = sum(1 for d in st.session_state.designs if d.get('is_safe', False))
            st.metric("Safe Designs", f"{safe_count}/{len(st.session_state.designs)}")
    
    # Main display
    if st.session_state.optimization_complete:
        display_results(
            st.session_state.designs,
            circuit_key,
            V_supply,
            st.session_state.physics
        )
    else:
        st.info("👈 Configure parameters and click 'Run Optimization' to begin")
        
        # Show example
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Example: LED @ 5V", "R = 150Ω")
        with col2:
            st.metric("Predicted Efficiency", "~65%")
        with col3:
            st.metric("Power Loss", "~50mW")

def run_optimization(V_supply: float, circuit_type: str, goal: str,
                     num_designs: int, learning_rate: float, max_iterations: int):
    """Run the optimization with ML surrogate + Progressive improvement"""
    
    # Reset
    st.session_state.physics = CircuitPhysics()
    
    # Initialize ML Surrogate for this circuit type
    st.session_state.ml_surrogate = MLSurrogate(circuit_type)
    
    # Initialize Progressive Optimizer
    progressive = ProgressiveOptimizer(st.session_state.physics, st.session_state.ml_surrogate)
    progressive.set_circuit_type(circuit_type)
    
    # Also keep gradient optimizer for comparison
    gradient_optimizer = SmartGradientOptimizer(st.session_state.physics)
    
    designs = []
    
    progress_bar = st.progress(0)
    status = st.empty()
    
    for i in range(num_designs):
        # Alternate between gradient descent and progressive optimization
        use_progressive = (i % 3 == 0) and i > 0 and progressive.best_design is not None
        
        if use_progressive:
            status.info(f"🧠 Progressive exploration: design {i+1}/{num_designs}...")
            result = progressive.optimize_next(
                V_supply=V_supply,
                circuit_type=circuit_type,
                goal=goal,
                n_mutations=5,
                use_surrogate=True
            )
            if not result:  # Fallback to gradient if progressive fails
                result = gradient_optimizer.optimize(
                    V_supply=V_supply,
                    circuit_type=circuit_type,
                    goal=goal,
                    learning_rate=learning_rate,
                    max_iter=max_iterations,
                    design_id=i
                )
        else:
            status.info(f"🔄 Gradient optimization: design {i+1}/{num_designs}...")
            result = gradient_optimizer.optimize(
                V_supply=V_supply,
                circuit_type=circuit_type,
                goal=goal,
                learning_rate=learning_rate,
                max_iter=max_iterations,
                design_id=i
            )
        
        designs.append(result)
        
        # Update progressive optimizer with new result
        if result.get('is_safe', False):
            if result.get('efficiency', 0) > progressive.best_efficiency:
                progressive.best_design = result
                progressive.best_efficiency = result['efficiency']
        
        # Train surrogate incrementally (every 5 designs)
        if len(designs) >= 10 and len(designs) % 5 == 0:
            status.info(f"🧠 Training ML surrogate on {len(designs)} designs...")
            st.session_state.ml_surrogate.train(designs, V_supply)
        
        progress_bar.progress((i + 1) / num_designs)
    
    # Final surrogate training
    if len(designs) >= 10:
        st.session_state.ml_surrogate.train(designs, V_supply)
    
    # Sort by efficiency
    designs.sort(key=lambda x: x.get('efficiency', 0), reverse=True)
    
    st.session_state.designs = designs
    st.session_state.optimization_complete = True
    
    # Log improvement history
    if progressive.generation_history:
        logger.info(f"Progressive improvement: {len(progressive.generation_history)} generations")
        for gen in progressive.generation_history[-5:]:  # Last 5
            logger.info(f"  Gen {gen['generation']}: {gen['efficiency']:.1f}%")
    
    status.success(f"✅ Generated {len(designs)} designs! ML Surrogate trained: {st.session_state.ml_surrogate.is_trained}")
    time.sleep(0.5)
    st.rerun()

def display_results(designs: List[Dict], circuit_type: str, 
                    V_supply: float, physics: CircuitPhysics):
    """Display all visualizations"""
    
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "🎯 Results",
        "📈 Convergence",
        "🗺️ Landscape",
        "🧭 3D Embeddings",
        "📊 Analysis",
        "🧠 ML Surrogate",
        "📊 Correlations",
        "🎯 Feature Importance"
    ])
    
    with tab1:
        display_top_designs(designs, circuit_type)
    
    with tab2:
        st.subheader("Real-Time Optimization Paths")
        fig = plot_realtime_optimization(designs, circuit_type)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("**What you're seeing:** Each line shows one optimization run climbing toward maximum efficiency")
    
    with tab3:
        st.subheader("Efficiency Landscape")
        
        with st.spinner("Generating 3D landscape... (computing 1600 points)"):
            fig = create_efficiency_landscape(V_supply, circuit_type, physics, designs)
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        **What you're seeing:** 
        - 3D surface showing efficiency across parameter space
        - Red diamonds = Your optimized designs
        - Peaks = High efficiency regions
        - Valleys = Low efficiency or unsafe regions
        - Contour lines = Efficiency levels projected on base
        """)
    
    with tab4:
        st.subheader("Design Space Exploration (Vector Embeddings)")
        fig = plot_3d_embeddings_animated(designs, circuit_type)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        **What you're seeing:** 
        - Each design's path through 5D parameter space (reduced to 3D via PCA)
        - If designs form a CUBE = all converged to same solution (BAD)
        - If designs are SPREAD OUT = diverse solutions found (GOOD)
        - Try LOWER learning rate for more diversity
        """)
        
        # Calculate actual spread
        if len(designs) >= 3:
            encoder = CircuitEncoder()
            vectors = []
            for d in designs:
                if 'R' in d or 'R_load' in d:
                    if circuit_type == 'led':
                        vec = encoder.encode(d.get('R', 0), d.get('V_led', 0), d.get('I_mA', 0), circuit_type)
                    elif circuit_type == 'regulator':
                        vec = encoder.encode(d.get('R_load', 0), d.get('V_out', 5.0), d.get('I_mA', 0), circuit_type)
                    else:
                        vec = encoder.encode(d.get('duty_cycle', 0)/100, d.get('V_out', 0), d.get('L_uH', 0), circuit_type)
                    vectors.append(vec)
            
            if len(vectors) >= 2:
                vectors_array = np.array(vectors)
                pca = PCA(n_components=3)
                vectors_3d = pca.fit_transform(vectors_array)
                
                # Calculate actual spread
                spread_x = np.std(vectors_3d[:, 0])
                spread_y = np.std(vectors_3d[:, 1])
                spread_z = np.std(vectors_3d[:, 2])
                total_spread = np.sqrt(spread_x**2 + spread_y**2 + spread_z**2)
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("X-Spread", f"{spread_x:.2f}")
                col2.metric("Y-Spread", f"{spread_y:.2f}")
                col3.metric("Z-Spread", f"{spread_z:.2f}")
                col4.metric("Total Spread", f"{total_spread:.2f}")
                
                if total_spread < 0.5:
                    st.error("🔴 CUBE DETECTED - Designs collapsed to one solution! Lower learning rate.")
                elif total_spread < 1.5:
                    st.warning("🟡 Low diversity - designs are similar")
                else:
                    st.success("🟢 Good diversity - designs are spread out")
    
    with tab5:
        display_analysis(designs)
    
    with tab6:
        st.subheader("🧠 ML Surrogate Model")
        
        # Debug info
        ml_available = st.session_state.ml_surrogate is not None
        ml_trained = ml_available and st.session_state.ml_surrogate.is_trained
        
        logger.info(f"Tab 6 - ML Surrogate check: available={ml_available}, trained={ml_trained}")
        
        if ml_trained:
            surrogate = st.session_state.ml_surrogate
            
            st.success(f"✅ **ML Model Active** - Trained on {surrogate.training_size} designs")
            st.info("**What this does:** Predicts circuit efficiency 100x faster than physics simulation. Used for rapid design exploration.")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### XGBoost Prediction Accuracy")
                
                # Compare ML predictions vs actual physics
                actual_eff = []
                predicted_eff = []
                
                for d in designs[:min(50, len(designs))]:  # Limit to 50 for speed
                    if not d.get('is_safe', False):
                        continue
                    
                    # Get actual efficiency
                    actual_eff.append(d.get('efficiency', 0))
                    
                    # Get ML prediction
                    params = {}
                    if circuit_type == 'led':
                        params = {'R': d.get('R', 0), 'V_led': d.get('V_led', 0), 'I_mA': d.get('I_mA', 0)}
                    elif circuit_type == 'regulator':
                        params = {'R_load': d.get('R_load', 0), 'V_out': d.get('V_out', 5.0)}
                    else:
                        params = {'duty': d.get('duty_cycle', 0)/100, 'L_uH': d.get('L_uH', 0), 'R_load': d.get('R_load', 0)}
                    
                    pred, _ = surrogate.predict(params, V_supply)
                    predicted_eff.append(pred)
                
                if len(actual_eff) >= 2:
                    actual_arr = np.array(actual_eff)
                    pred_arr = np.array(predicted_eff)
                    
                    mae = np.mean(np.abs(actual_arr - pred_arr))
                    rmse = np.sqrt(np.mean((actual_arr - pred_arr)**2))
                    r2 = 1 - np.sum((actual_arr - pred_arr)**2) / np.sum((actual_arr - np.mean(actual_arr))**2)
                    
                    col1a, col1b, col1c = st.columns(3)
                    col1a.metric("MAE", f"{mae:.2f}%")
                    col1b.metric("RMSE", f"{rmse:.2f}%")
                    col1c.metric("R² Score", f"{r2:.3f}")
                    
                    # Scatter plot
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=actual_eff, y=predicted_eff, 
                        mode='markers',
                        marker=dict(size=8, color='blue', opacity=0.6),
                        name='Predictions'
                    ))
                    fig.add_trace(go.Scatter(
                        x=[min(actual_eff), max(actual_eff)], 
                        y=[min(actual_eff), max(actual_eff)],
                        mode='lines',
                        line=dict(dash='dash', color='red', width=2),
                        name='Perfect Prediction'
                    ))
                    fig.update_layout(
                        xaxis_title="Actual Efficiency (%)",
                        yaxis_title="ML Predicted (%)",
                        height=350,
                        showlegend=True
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    if r2 > 0.9:
                        st.success("🟢 Excellent prediction accuracy!")
                    elif r2 > 0.7:
                        st.info("🟡 Good prediction accuracy")
                    else:
                        st.warning("🟠 Moderate accuracy - may need more training data")
            
            with col2:
                st.markdown("#### Gaussian Process Uncertainty")
                st.info("**Confidence bands** - Wider = less certain, Narrower = confident")
                
                # Create uncertainty sweep
                if circuit_type == 'led':
                    param_range = np.linspace(100, 1500, 60)
                    param_name = "Resistance (Ω)"
                    preds = []
                    uncs = []
                    for val in param_range:
                        pred, unc = surrogate.predict({'R': val, 'V_led': 2.0, 'I_mA': 20}, V_supply)
                        preds.append(pred)
                        uncs.append(unc)
                
                elif circuit_type == 'regulator':
                    param_range = np.linspace(20, 400, 60)
                    param_name = "Load Resistance (Ω)"
                    preds = []
                    uncs = []
                    for val in param_range:
                        pred, unc = surrogate.predict({'R_load': val, 'V_out': 5.0}, V_supply)
                        preds.append(pred)
                        uncs.append(unc)
                
                else:
                    param_range = np.linspace(0.2, 0.8, 60)
                    param_name = "Duty Cycle"
                    preds = []
                    uncs = []
                    for val in param_range:
                        pred, unc = surrogate.predict({'duty': val, 'L_uH': 100, 'R_load': 50}, V_supply)
                        preds.append(pred)
                        uncs.append(unc)
                    param_range = param_range * 100  # Convert to percentage
                
                preds = np.array(preds)
                uncs = np.array(uncs)
                
                # Plot uncertainty bands
                fig = go.Figure()
                
                # 95% confidence band (±2σ)
                fig.add_trace(go.Scatter(
                    x=np.concatenate([param_range, param_range[::-1]]),
                    y=np.concatenate([preds + 2*uncs, (preds - 2*uncs)[::-1]]),
                    fill='toself',
                    fillcolor='rgba(0,100,250,0.2)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name='95% Confidence',
                    showlegend=True
                ))
                
                # Mean prediction
                fig.add_trace(go.Scatter(
                    x=param_range,
                    y=preds,
                    mode='lines',
                    line=dict(color='blue', width=3),
                    name='GP Mean'
                ))
                
                # Actual design points
                if circuit_type == 'led':
                    actual_x = [d.get('R', 0) for d in designs if d.get('is_safe', False)]
                elif circuit_type == 'regulator':
                    actual_x = [d.get('R_load', 0) for d in designs if d.get('is_safe', False)]
                else:
                    actual_x = [d.get('duty_cycle', 0) for d in designs if d.get('is_safe', False)]
                
                actual_y = [d.get('efficiency', 0) for d in designs if d.get('is_safe', False)]
                
                fig.add_trace(go.Scatter(
                    x=actual_x[:50],  # Limit for clarity
                    y=actual_y[:50],
                    mode='markers',
                    marker=dict(size=6, color='red', symbol='x', line=dict(width=2)),
                    name='Actual Points'
                ))
                
                fig.update_layout(
                    xaxis_title=param_name,
                    yaxis_title="Efficiency (%)",
                    height=350,
                    hovermode='x'
                )
                st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.warning(f"⚠️ **ML Surrogate not available**")
            
            # Show why
            if len(designs) < 20:
                st.error(f"Need at least 20 designs to train. Currently have: {len(designs)}")
                st.info("💡 Generate more designs (increase 'Number of Designs' slider)")
            else:
                st.error(f"Training failed even though you have {len(designs)} designs")
                st.info("💡 Check the log file `circuit_optimizer.log` for error details")
                
                # Show what we tried to train on
                safe_count = sum(1 for d in designs if d.get('is_safe', False))
                st.metric("Safe Designs Available", f"{safe_count}/{len(designs)}")
                
                if safe_count < 20:
                    st.warning("Not enough SAFE designs (need 20+). Try lowering learning rate or adjusting voltage.")
    
    with tab7:
        st.subheader("📊 Parameter Correlation Matrix")
        
        if len(designs) >= 3:
            data = []
            for d in designs:
                if not d.get('is_safe', False):
                    continue
                
                row = {}
                if circuit_type == 'led':
                    row['R (Ω)'] = d.get('R', 0)
                    row['V_led (V)'] = d.get('V_led', 0)
                    row['I (mA)'] = d.get('I_mA', 0)
                elif circuit_type == 'regulator':
                    row['R_load (Ω)'] = d.get('R_load', 0)
                    row['I (mA)'] = d.get('I_mA', 0)
                else:
                    row['Duty (%)'] = d.get('duty_cycle', 0)
                    row['L (μH)'] = d.get('L_uH', 0)
                    row['R_load (Ω)'] = d.get('R_load', 0)
                
                row['Efficiency (%)'] = d.get('efficiency', 0)
                row['Power (mW)'] = d.get('power_mW', 0)
                data.append(row)
            
            if len(data) >= 2:
                df = pd.DataFrame(data)
                corr = df.corr()
                
                fig = go.Figure(data=go.Heatmap(
                    z=corr.values,
                    x=corr.columns,
                    y=corr.columns,
                    colorscale='RdBu',
                    zmid=0,
                    text=np.round(corr.values, 2),
                    texttemplate='%{text}',
                    colorbar=dict(title="Correlation")
                ))
                fig.update_layout(height=600, title="Which parameters correlate with efficiency?")
                st.plotly_chart(fig, use_container_width=True)
                
                st.info("**Interpretation:** Values near +1/-1 = strong correlation, near 0 = no correlation")
        else:
            st.warning("Need more designs for correlation analysis")
    
    with tab8:
        st.subheader("🎯 XGBoost Feature Importance")
        
        if st.session_state.ml_surrogate and st.session_state.ml_surrogate.is_trained:
            importance = st.session_state.ml_surrogate.get_feature_importance()
            
            if importance:
                sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)
                features = [item[0] for item in sorted_items]
                values = [item[1] for item in sorted_items]
                
                fig = go.Figure(data=[go.Bar(
                    x=values, 
                    y=features, 
                    orientation='h',
                    marker=dict(
                        color=values, 
                        colorscale='Viridis',
                        showscale=True,
                        colorbar=dict(title="Importance")
                    ),
                    text=[f"{v:.3f}" for v in values], 
                    textposition='auto'
                )])
                
                fig.update_layout(
                    title="Which parameters matter most for efficiency?",
                    xaxis_title="Importance Score (higher = more influential)",
                    yaxis_title="Parameter",
                    height=400,
                    margin=dict(l=120)
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Explanation
                st.markdown("**Interpretation:**")
                st.info(f"**Most important:** {features[0]} (score: {values[0]:.3f}) - This parameter has the biggest impact on efficiency")
                st.info(f"**Least important:** {features[-1]} (score: {values[-1]:.3f}) - Changing this has minimal effect")
                
                st.markdown("""
                **What this means for design:**
                - Focus optimization efforts on high-importance parameters
                - Low-importance parameters can use standard/cheap values
                - Helps prioritize which measurements/specs matter most
                """)
        else:
            st.warning("ML Surrogate must be trained first")
            st.info("Generate 20+ designs to enable this feature")

def display_top_designs(designs: List[Dict], circuit_type: str):
    """Display top designs"""
    
    st.subheader("🏆 Top Optimized Designs")
    
    # Show top 3 in cards
    cols = st.columns(3)
    
    for i, design in enumerate(designs[:3]):
        with cols[i]:
            with st.container():
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                            padding: 15px; border-radius: 10px; color: white; margin-bottom: 10px;">
                    <h3 style="margin: 0;">Design #{i+1}</h3>
                </div>
                """, unsafe_allow_html=True)
                
                if circuit_type == 'led':
                    st.metric("Resistor", f"{design.get('R', 0):.1f} Ω")
                    st.metric("LED Voltage", f"{design.get('V_led', 0):.2f} V")
                    st.metric("Current", f"{design.get('I_mA', 0):.1f} mA")
                elif circuit_type == 'regulator':
                    st.metric("Load Resistor", f"{design.get('R_load', 0):.1f} Ω")
                    st.metric("Output Voltage", f"{design.get('V_out', 0):.2f} V")
                    st.metric("Current", f"{design.get('I_mA', 0):.1f} mA")
                else:
                    st.metric("Duty Cycle", f"{design.get('duty_cycle', 0):.1f}%")
                    st.metric("Inductance", f"{design.get('L_uH', 0):.1f} μH")
                    st.metric("Output Voltage", f"{design.get('V_out', 0):.2f} V")
                
                st.metric("Efficiency", f"{design.get('efficiency', 0):.1f}%")
                st.metric("Power Loss", f"{design.get('power_mW', 0):.1f} mW")
                st.metric("Iterations", design.get('iterations_used', 0))
                
                if design.get('is_safe', False):
                    st.success("✓ SAFE")
                else:
                    st.error("✗ UNSAFE")
    
    # Detailed table
    st.markdown("### 📋 All Designs")
    
    table_data = []
    for i, d in enumerate(designs):
        row = {'Design': f'#{i+1}'}
        
        if circuit_type == 'led':
            row['R (Ω)'] = f"{d.get('R', 0):.1f}"
            row['V_led (V)'] = f"{d.get('V_led', 0):.2f}"
        elif circuit_type == 'regulator':
            row['R_load (Ω)'] = f"{d.get('R_load', 0):.1f}"
            row['V_out (V)'] = f"{d.get('V_out', 0):.2f}"
        else:
            row['Duty (%)'] = f"{d.get('duty_cycle', 0):.1f}"
            row['L (μH)'] = f"{d.get('L_uH', 0):.1f}"
        
        row['I (mA)'] = f"{d.get('I_mA', 0):.1f}"
        row['Efficiency (%)'] = f"{d.get('efficiency', 0):.1f}"
        row['Power (mW)'] = f"{d.get('power_mW', 0):.1f}"
        row['Iterations'] = d.get('iterations_used', 0)
        row['Safe'] = '✓' if d.get('is_safe', False) else '✗'
        
        table_data.append(row)
    
    st.dataframe(pd.DataFrame(table_data), use_container_width=True)

def display_analysis(designs: List[Dict]):
    """Display diversity and gradient analysis"""
    
    st.subheader("📊 Statistical Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Diversity Metrics")
        
        # Calculate diversity
        if len(designs) >= 2:
            efficiencies = [d.get('efficiency', 0) for d in designs]
            eff_mean = np.mean(efficiencies)
            eff_std = np.std(efficiencies)
            eff_range = max(efficiencies) - min(efficiencies)
            
            st.metric("Mean Efficiency", f"{eff_mean:.1f}%")
            st.metric("Std Deviation", f"{eff_std:.2f}%")
            st.metric("Range", f"{eff_range:.1f}%")
            
            # Diversity score
            diversity_score = min(1.0, eff_std / 10.0)
            st.metric("Diversity Score", f"{diversity_score*100:.0f}%")
            
            if diversity_score > 0.5:
                st.success("✅ High diversity - multiple unique solutions")
            elif diversity_score > 0.2:
                st.info("ℹ️ Moderate diversity")
            else:
                st.warning("⚠️ Low diversity - designs are similar")
        else:
            st.info("Need at least 2 designs for diversity analysis")
    
    with col2:
        st.markdown("#### Convergence Statistics")
        
        iterations = [d.get('iterations_used', 0) for d in designs]
        avg_iter = np.mean(iterations)
        min_iter = min(iterations) if iterations else 0
        max_iter = max(iterations) if iterations else 0
        
        st.metric("Avg Iterations", f"{avg_iter:.0f}")
        st.metric("Min Iterations", f"{min_iter}")
        st.metric("Max Iterations", f"{max_iter}")
        
        safe_count = sum(1 for d in designs if d.get('is_safe', False))
        safe_pct = (safe_count / len(designs) * 100) if designs else 0
        st.metric("Safety Rate", f"{safe_pct:.0f}%")
    
    # Gradient magnitude plot
    st.markdown("#### Gradient Magnitude Over Time")
    
    fig = go.Figure()
    
    colors = ['red', 'blue', 'green', 'orange', 'purple']
    for i, design in enumerate(designs[:5]):
        if 'gradients' in design and design['gradients']:
            grads = design['gradients']
            fig.add_trace(go.Scatter(
                x=[g['iteration'] for g in grads],
                y=[g.get('grad_norm', 0) for g in grads],
                mode='lines',
                name=f'Design #{i+1}',
                line=dict(color=colors[i % len(colors)])
            ))
    
    fig.update_layout(
        xaxis_title="Iteration",
        yaxis_title="Gradient Magnitude",
        yaxis_type="log",
        height=400,
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("""
    **Interpretation:**
    - Gradient magnitude shows how "steep" the efficiency landscape is
    - Decreasing gradient → converging to optimum
    - Gradient ≈ 0 → found local/global optimum
    - Spikes → stepped into unsafe region, optimizer recovered
    """)

if __name__ == "__main__":
    main()