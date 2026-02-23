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
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    HAS_XGBOOST = False

# =============================================================================
# LOGGING SETUP
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('powergrid_optimizer.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# =============================================================================
# ML SURROGATE MODEL - XGBoost + Gaussian Process for Power Grids
# =============================================================================

class MLSurrogate:
    """Machine learning surrogate for power grid optimization"""
    
    def __init__(self, grid_type: str):
        self.grid_type = grid_type
        self.xgb_model = None
        self.gp_model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_trained = False
        self.training_size = 0
        self.best_efficiency = 0.0
        self.X_observed = None
        self.y_observed = None
    
    def _extract_features(self, d: Dict, base_voltage_kV: float) -> List[float]:
        """Extract features from grid design dict"""
        if self.grid_type == 'transmission':
            # High voltage transmission (138kV - 765kV)
            line_impedance = d.get('line_impedance_ohm', 10)
            load_MW = d.get('load_MW', 100)
            gen_MW = d.get('generation_MW', 100)
            line_length_km = d.get('line_length_km', 100)
            return [
                np.log10(max(line_impedance, 0.1)),
                np.log10(max(load_MW, 1)),
                np.log10(max(gen_MW, 1)),
                line_length_km / 100,
                base_voltage_kV / 100,
                gen_MW / (load_MW + 0.1),  # Generation-load ratio
                line_impedance * load_MW / base_voltage_kV  # Loss proxy
            ]
        elif self.grid_type == 'distribution':
            # Medium voltage distribution (4kV - 35kV)
            feeder_impedance = d.get('feeder_impedance_ohm', 1)
            load_kW = d.get('load_kW', 1000)
            power_factor = d.get('power_factor', 0.95)
            return [
                np.log10(max(feeder_impedance, 0.01)),
                np.log10(max(load_kW, 1)),
                power_factor,
                base_voltage_kV,
                feeder_impedance * load_kW / (base_voltage_kV * 1000)  # Loss proxy
            ]
        else:  # microgrid
            # Low voltage microgrid with DERs
            solar_kW = d.get('solar_kW', 50)
            battery_kWh = d.get('battery_kWh', 100)
            load_kW = d.get('load_kW', 100)
            grid_import_kW = d.get('grid_import_kW', 0)
            return [
                np.log10(max(solar_kW, 0.1)),
                np.log10(max(battery_kWh, 1)),
                np.log10(max(load_kW, 1)),
                grid_import_kW / (load_kW + 0.1),
                solar_kW / (load_kW + 0.1),  # Solar penetration
                battery_kWh / (load_kW + 0.1)  # Storage ratio
            ]
    
    def train(self, designs: List[Dict], base_voltage_kV: float) -> bool:
        """Train on grid design evaluations"""
        safe_designs = [d for d in designs if d.get('is_stable', False)]
        if len(safe_designs) < 10:
            logger.warning(f"Not enough stable designs to train: {len(safe_designs)}")
            return False
        
        X_data = []
        y_data = []
        
        for d in safe_designs:
            features = self._extract_features(d, base_voltage_kV)
            X_data.append(features)
            eff = d.get('efficiency', 0)
            y_data.append(eff)
            self.best_efficiency = max(self.best_efficiency, eff)
        
        X_array = np.array(X_data)
        y_array = np.array(y_data).reshape(-1, 1)
        
        self.X_observed = X_array
        self.y_observed = y_array.ravel()
        
        X_scaled = self.scaler_X.fit_transform(X_array)
        y_scaled = self.scaler_y.fit_transform(y_array).ravel()
        
        try:
            if HAS_XGBOOST:
                self.xgb_model = xgb.XGBRegressor(
                    n_estimators=150, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0
                )
            else:
                self.xgb_model = GradientBoostingRegressor(
                    n_estimators=150, max_depth=6, learning_rate=0.1,
                    subsample=0.8, random_state=42
                )
            self.xgb_model.fit(X_scaled, y_scaled)
        except Exception as e:
            logger.error(f"XGBoost training failed: {e}")
            return False
        
        # Train Gaussian Process for uncertainty
        kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))
        self.gp_model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, alpha=0.1, random_state=42)
        
        try:
            if len(X_scaled) > 200:
                indices = np.random.choice(len(X_scaled), 200, replace=False)
                self.gp_model.fit(X_scaled[indices], y_scaled[indices])
            else:
                self.gp_model.fit(X_scaled, y_scaled)
        except Exception as e:
            logger.warning(f"GP training failed: {e}")
            self.gp_model = None
        
        self.is_trained = True
        self.training_size = len(X_data)
        logger.info(f"ML Surrogate trained on {self.training_size} designs")
        return True
    
    def predict(self, params: dict, base_voltage_kV: float) -> Tuple[float, float]:
        """Predict efficiency and uncertainty"""
        if not self.is_trained:
            return 0.0, 100.0
        
        features = self._extract_features(params, base_voltage_kV)
        X = np.array([features])
        
        try:
            X_scaled = self.scaler_X.transform(X)
            y_pred_scaled = self.xgb_model.predict(X_scaled)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))[0, 0]
            
            if self.gp_model is not None:
                _, std = self.gp_model.predict(X_scaled, return_std=True)
                uncertainty = std[0] * self.scaler_y.scale_[0]
            else:
                uncertainty = 5.0
            
            return float(y_pred), float(max(uncertainty, 0.1))
        except Exception as e:
            logger.warning(f"Prediction failed: {e}")
            return 0.0, 100.0
    
    def get_feature_importance(self) -> Dict:
        """Get feature importance from XGBoost"""
        if not self.is_trained or self.xgb_model is None:
            return {}
        
        try:
            importance = self.xgb_model.feature_importances_
            if self.grid_type == 'transmission':
                features = ['log(Z)', 'log(Load)', 'log(Gen)', 'Length', 'Voltage', 'Gen/Load', 'Loss_proxy']
            elif self.grid_type == 'distribution':
                features = ['log(Z)', 'log(Load)', 'PF', 'Voltage', 'Loss_proxy']
            else:
                features = ['log(Solar)', 'log(Battery)', 'log(Load)', 'Import', 'Solar_pen', 'Storage']
            
            if len(importance) != len(features):
                features = [f'Feature_{i}' for i in range(len(importance))]
            return dict(zip(features, importance))
        except Exception as e:
            logger.warning(f"Could not get feature importance: {e}")
            return {}


# =============================================================================
# GRID ENCODER - Vector Embeddings
# =============================================================================

class GridEncoder:
    """Convert grid configs to vectors for ML"""
    
    @staticmethod
    def encode(params: Dict, grid_type: str = 'transmission') -> np.ndarray:
        if grid_type == 'transmission':
            return np.array([
                np.log10(max(params.get('line_impedance_ohm', 10), 0.1)),
                np.log10(max(params.get('load_MW', 100), 1)),
                params.get('line_length_km', 100) / 100,
                params.get('voltage_kV', 230) / 100
            ])
        elif grid_type == 'distribution':
            return np.array([
                np.log10(max(params.get('feeder_impedance_ohm', 1), 0.01)),
                np.log10(max(params.get('load_kW', 1000), 1)),
                params.get('power_factor', 0.95),
                params.get('voltage_kV', 13.8) / 10
            ])
        else:  # microgrid
            return np.array([
                np.log10(max(params.get('solar_kW', 50), 0.1)),
                np.log10(max(params.get('battery_kWh', 100), 1)),
                np.log10(max(params.get('load_kW', 100), 1))
            ])

# =============================================================================
# PHYSICS ENGINE - Power Flow
# =============================================================================

class GridPhysics:
    """Power grid physics simulations"""
    
    def __init__(self):
        self.evaluation_count = 0
    
    def evaluate(self, base_voltage_kV: float, params: Dict, grid_type: str) -> Dict:
        self.evaluation_count += 1
        if grid_type == 'transmission':
            return self.evaluate_transmission(base_voltage_kV, params)
        elif grid_type == 'distribution':
            return self.evaluate_distribution(base_voltage_kV, params)
        else:
            return self.evaluate_microgrid(base_voltage_kV, params)
    
    def evaluate_transmission(self, voltage_kV: float, params: Dict) -> Dict:
        """High voltage transmission line evaluation with realistic physics"""
        try:
            # Get and clamp parameters
            Z = np.clip(params.get('line_impedance_ohm', 10), 1, 50)
            load_MW = np.clip(params.get('load_MW', 100), 50, 1000)
            gen_MW = np.clip(params.get('generation_MW', load_MW * 1.05), 50, 1200)
            length_km = np.clip(params.get('line_length_km', 100), 20, 300)
            
            # Power flow calculations
            V = voltage_kV * 1000  # Convert to volts
            
            # Per-unit impedance for transmission lines: ~0.01-0.1 ohm/km
            R_per_km = Z * 0.01  # Resistance per km
            X_per_km = Z * 0.03  # Reactance per km
            total_R = R_per_km * length_km
            
            # Current calculation (simplified 3-phase)
            S_MVA = load_MW / 0.9  # Assume 0.9 power factor
            I_kA = S_MVA / (np.sqrt(3) * voltage_kV)
            
            # Losses: I²R
            P_loss_MW = 3 * (I_kA ** 2) * total_R
            
            # Efficiency
            efficiency = ((load_MW) / (load_MW + P_loss_MW) * 100) if load_MW > 0 else 0
            efficiency = np.clip(efficiency, 0, 100)
            
            # Voltage drop (percentage)
            voltage_drop = (I_kA * 1000 * total_R) / (voltage_kV * 1000) * 100
            voltage_drop = np.clip(voltage_drop, 0, 50)
            
            # Relaxed stability checks
            is_stable = (
                efficiency > 50 and              # Reasonable efficiency
                P_loss_MW < load_MW * 0.3 and    # Loss < 30% of load
                voltage_drop < 20 and            # Voltage drop < 20%
                gen_MW >= load_MW * 0.8          # Generation close to load
            )
            
            return {
                'efficiency': efficiency,
                'loss_MW': P_loss_MW,
                'voltage_drop_percent': voltage_drop,
                'current_kA': I_kA,
                'is_stable': is_stable,
                'type': 'Transmission',
                'line_impedance_ohm': Z,
                'load_MW': load_MW,
                'generation_MW': gen_MW,
                'line_length_km': length_km,
                'voltage_kV': voltage_kV
            }
        except Exception as e:
            logger.warning(f"Transmission eval error: {e}")
            return self._error_result('Transmission')
    
    def evaluate_distribution(self, voltage_kV: float, params: Dict) -> Dict:
        """Distribution feeder evaluation with realistic physics"""
        try:
            Z = np.clip(params.get('feeder_impedance_ohm', 1), 0.2, 10)
            load_kW = np.clip(params.get('load_kW', 1000), 100, 20000)
            pf = np.clip(params.get('power_factor', 0.95), 0.8, 1.0)
            
            V = voltage_kV * 1000
            
            # Current calculation
            S_kVA = load_kW / pf
            I_A = S_kVA / (np.sqrt(3) * voltage_kV)
            
            # Losses
            P_loss_kW = 3 * (I_A ** 2) * Z / 1000
            
            # Efficiency
            efficiency = ((load_kW) / (load_kW + P_loss_kW) * 100) if load_kW > 0 else 0
            efficiency = np.clip(efficiency, 0, 100)
            
            # Voltage drop
            voltage_drop = (I_A * Z) / (voltage_kV * 1000 / np.sqrt(3)) * 100
            voltage_drop = np.clip(voltage_drop, 0, 30)
            
            # Relaxed stability checks
            is_stable = (
                efficiency > 70 and              # Reasonable efficiency
                P_loss_kW < load_kW * 0.15 and   # Loss < 15%
                voltage_drop < 12 and            # Voltage drop < 12%
                pf >= 0.8                        # Reasonable PF
            )
            
            return {
                'efficiency': efficiency,
                'loss_kW': P_loss_kW,
                'voltage_drop_percent': voltage_drop,
                'current_A': I_A,
                'is_stable': is_stable,
                'type': 'Distribution',
                'feeder_impedance_ohm': Z,
                'load_kW': load_kW,
                'power_factor': pf,
                'voltage_kV': voltage_kV
            }
        except Exception as e:
            logger.warning(f"Distribution eval error: {e}")
            return self._error_result('Distribution')
    
    def evaluate_microgrid(self, voltage_kV: float, params: Dict) -> Dict:
        """Microgrid with DERs evaluation"""
        try:
            solar_kW = np.clip(params.get('solar_kW', 50), 5, 500)
            battery_kWh = np.clip(params.get('battery_kWh', 100), 20, 2000)
            load_kW = np.clip(params.get('load_kW', 100), 20, 500)
            
            # Solar output (assume 70-90% capacity factor during peak)
            capacity_factor = 0.75 + np.random.uniform(-0.1, 0.1)
            solar_out = solar_kW * capacity_factor
            
            # Battery can discharge at C/4 rate for 4 hours
            battery_out = min(battery_kWh * 0.25, load_kW * 0.6)
            
            # Total local generation
            local_gen = solar_out + battery_out
            
            # Grid import (if needed)
            grid_import = max(0, load_kW - local_gen)
            
            # Self-sufficiency efficiency
            self_consumption = min(local_gen, load_kW)
            efficiency = (self_consumption / load_kW * 100) if load_kW > 0 else 0
            efficiency = np.clip(efficiency, 0, 100)
            
            # Relaxed stability checks
            is_stable = (
                efficiency > 30 and                  # At least 30% self-sufficient
                grid_import <= load_kW * 0.8 and     # Max 80% from grid
                solar_kW >= load_kW * 0.3 and        # Min 30% solar sizing
                battery_kWh >= load_kW * 0.2         # Min 12 min backup at full load
            )
            
            return {
                'efficiency': efficiency,
                'grid_import_kW': grid_import,
                'solar_output_kW': solar_out,
                'battery_output_kW': battery_out,
                'is_stable': is_stable,
                'type': 'Microgrid',
                'solar_kW': solar_kW,
                'battery_kWh': battery_kWh,
                'load_kW': load_kW,
                'voltage_kV': voltage_kV
            }
        except Exception as e:
            logger.warning(f"Microgrid eval error: {e}")
            return self._error_result('Microgrid')
    
    def _error_result(self, grid_type: str) -> Dict:
        return {'efficiency': 0, 'loss_MW': 9999, 'loss_kW': 9999, 'is_stable': False, 
                'type': grid_type, 'error': True, 'voltage_drop_percent': 100}


# =============================================================================
# SMART GRADIENT OPTIMIZER
# =============================================================================

class SmartGradientOptimizer:
    """Gradient descent with adaptive learning for power grids"""
    
    def __init__(self, physics: GridPhysics):
        self.physics = physics
    
    def optimize(self, base_voltage_kV: float, grid_type: str, goal: str,
                 learning_rate: float, max_iter: int = 150, design_id: int = 0) -> Dict:
        params, _ = self._initialize_diverse(grid_type, base_voltage_kV, design_id)
        path = []
        best_score = -999999
        actual_lr = learning_rate * np.random.uniform(0.7, 1.3)
        
        for i in range(max_iter):
            current = self.physics.evaluate(base_voltage_kV, params, grid_type)
            path.append({'iteration': i, **params, 'efficiency': current['efficiency'],
                        'is_stable': current['is_stable']})
            
            if not current['is_stable']:
                params, _ = self._initialize_diverse(grid_type, base_voltage_kV, design_id + i)
                actual_lr *= 0.8
                continue
            
            grad = self._compute_gradient(base_voltage_kV, params, grid_type, goal)
            score = self._score(current, goal)
            
            if score > best_score:
                best_score = score
                actual_lr *= 1.05
            else:
                actual_lr *= 0.95
            
            for key in params.keys():
                if key in grad:
                    params[key] += actual_lr * grad[key] * np.random.uniform(0.9, 1.1)
            
            params = self._clamp_params(params, grid_type)
        
        final = self.physics.evaluate(base_voltage_kV, params, grid_type)
        return {**final, **params, 'optimization_path': path, 'iterations_used': len(path)}
    
    def _initialize_diverse(self, grid_type: str, voltage_kV: float, design_id: int):
        """Initialize with parameters that are more likely to produce stable designs"""
        np.random.seed(design_id)
        region = design_id % 4
        
        if grid_type == 'transmission':
            # Parameters tuned for stability
            load_MW = np.random.uniform(100, 500) + region * 100
            params = {
                'line_impedance_ohm': np.random.uniform(5, 30),  # Lower impedance = less loss
                'load_MW': load_MW,
                'generation_MW': load_MW * np.random.uniform(1.0, 1.15),  # Gen slightly > load
                'line_length_km': np.random.uniform(50, 200)
            }
        elif grid_type == 'distribution':
            load_kW = np.random.uniform(500, 5000) + region * 1000
            params = {
                'feeder_impedance_ohm': np.random.uniform(0.3, 3),  # Lower impedance
                'load_kW': load_kW,
                'power_factor': np.random.uniform(0.88, 0.98)  # Good power factor
            }
        else:  # microgrid
            load_kW = np.random.uniform(50, 200) + region * 50
            params = {
                'solar_kW': load_kW * np.random.uniform(0.8, 1.5),  # Solar sized to load
                'battery_kWh': load_kW * np.random.uniform(0.5, 2.0),  # Battery sized to load
                'load_kW': load_kW
            }
        
        np.random.seed(None)
        return params, list(params.keys())
    
    def _compute_gradient(self, voltage_kV: float, params: Dict, grid_type: str, goal: str) -> Dict:
        base = self.physics.evaluate(voltage_kV, params, grid_type)
        base_score = self._score(base, goal)
        gradients = {}
        delta = 0.05  # Smaller delta for better gradient estimation
        
        for key in params.keys():
            params_plus = params.copy()
            params_plus[key] = params[key] * (1 + delta)
            result_plus = self.physics.evaluate(voltage_kV, params_plus, grid_type)
            gradients[key] = (self._score(result_plus, goal) - base_score) / (params[key] * delta + 0.01)
        
        return gradients
    
    def _score(self, result: Dict, goal: str) -> float:
        # Don't heavily penalize unstable - let gradient fix it
        penalty = 0 if result.get('is_stable', False) else -50
        
        base_score = result.get('efficiency', 0)
        
        if goal == 'efficiency':
            return base_score + penalty
        elif goal == 'loss':
            loss = result.get('loss_MW', result.get('loss_kW', 0))
            return base_score - loss * 0.5 + penalty
        elif goal == 'cost':
            import_cost = result.get('grid_import_kW', 0) * 0.01
            return base_score - import_cost + penalty
        else:  # balanced
            loss = result.get('loss_MW', result.get('loss_kW', 0))
            return base_score - loss * 0.2 + penalty
    
    def _clamp_params(self, params: Dict, grid_type: str) -> Dict:
        """Clamp to ranges that produce stable designs"""
        if grid_type == 'transmission':
            params['line_impedance_ohm'] = np.clip(params.get('line_impedance_ohm', 10), 1, 50)
            params['load_MW'] = np.clip(params.get('load_MW', 100), 50, 1000)
            # Keep generation close to load
            load = params['load_MW']
            params['generation_MW'] = np.clip(params.get('generation_MW', load * 1.05), load * 0.9, load * 1.3)
            params['line_length_km'] = np.clip(params.get('line_length_km', 100), 20, 300)
        elif grid_type == 'distribution':
            params['feeder_impedance_ohm'] = np.clip(params.get('feeder_impedance_ohm', 1), 0.2, 10)
            params['load_kW'] = np.clip(params.get('load_kW', 1000), 100, 20000)
            params['power_factor'] = np.clip(params.get('power_factor', 0.95), 0.8, 1.0)
        else:  # microgrid
            load = np.clip(params.get('load_kW', 100), 20, 500)
            params['load_kW'] = load
            # Ensure solar and battery are sized relative to load for stability
            params['solar_kW'] = np.clip(params.get('solar_kW', 50), load * 0.4, load * 3)
            params['battery_kWh'] = np.clip(params.get('battery_kWh', 100), load * 0.3, load * 5)
        return params


# =============================================================================
# GRID MUTATOR - NAS-Style Architecture Exploration
# =============================================================================

class GridMutator:
    """Mutates grid designs for genetic algorithm exploration"""
    
    def __init__(self, grid_type: str):
        self.grid_type = grid_type
    
    def mutate(self, design: Dict, mutation_strength: float = 0.15) -> Dict:
        """Apply random mutations with Gaussian perturbation"""
        mutated = design.copy()
        skip_keys = ['efficiency', 'loss_MW', 'loss_kW', 'is_stable', 'type', 
                     'optimization_path', 'iterations_used', 'voltage_kV', 'error',
                     'current_kA', 'current_A', 'voltage_drop_percent', 
                     'grid_import_kW', 'solar_output_kW', 'battery_output_kW']
        
        for key in mutated:
            if key in skip_keys:
                continue
            if isinstance(mutated[key], (int, float)):
                if key in ['line_impedance_ohm', 'feeder_impedance_ohm', 'load_MW', 
                          'load_kW', 'solar_kW', 'battery_kWh'] and mutated[key] > 0:
                    # Log-scale mutation for large-range parameters
                    log_val = np.log10(max(mutated[key], 0.1))
                    log_val += np.random.randn() * mutation_strength
                    mutated[key] = 10 ** log_val
                else:
                    mutated[key] *= (1 + np.random.randn() * mutation_strength)
        return mutated
    
    def crossover(self, parent1: Dict, parent2: Dict) -> Dict:
        """Combine two designs - genetic algorithm style"""
        child = {}
        if self.grid_type == 'transmission':
            keys = ['line_impedance_ohm', 'load_MW', 'generation_MW', 'line_length_km']
        elif self.grid_type == 'distribution':
            keys = ['feeder_impedance_ohm', 'load_kW', 'power_factor']
        else:
            keys = ['solar_kW', 'battery_kWh', 'load_kW']
        
        for key in keys:
            if key in parent1 and key in parent2:
                alpha = np.random.uniform(0.3, 0.7)
                child[key] = alpha * parent1[key] + (1 - alpha) * parent2[key]
            elif key in parent1:
                child[key] = parent1[key]
            elif key in parent2:
                child[key] = parent2[key]
        return child
    
    def latin_hypercube_init(self, n_samples: int, voltage_kV: float) -> List[Dict]:
        """Generate diverse initial designs using Latin Hypercube Sampling"""
        designs = []
        
        if self.grid_type == 'transmission':
            Z_samples = np.linspace(0.5, 2, n_samples)  # log10 scale: 3-100 ohm
            load_samples = np.linspace(1, 3.3, n_samples)  # log10: 10-2000 MW
            gen_samples = np.linspace(1, 3.4, n_samples)
            len_samples = np.linspace(10, 500, n_samples)
            
            np.random.shuffle(Z_samples)
            np.random.shuffle(load_samples)
            np.random.shuffle(gen_samples)
            np.random.shuffle(len_samples)
            
            for i in range(n_samples):
                designs.append({
                    'line_impedance_ohm': 10 ** Z_samples[i],
                    'load_MW': 10 ** load_samples[i],
                    'generation_MW': 10 ** gen_samples[i],
                    'line_length_km': len_samples[i]
                })
        
        elif self.grid_type == 'distribution':
            Z_samples = np.linspace(-1, 1.3, n_samples)  # log10
            load_samples = np.linspace(1.7, 4.7, n_samples)
            pf_samples = np.linspace(0.75, 0.99, n_samples)
            
            np.random.shuffle(Z_samples)
            np.random.shuffle(load_samples)
            np.random.shuffle(pf_samples)
            
            for i in range(n_samples):
                designs.append({
                    'feeder_impedance_ohm': 10 ** Z_samples[i],
                    'load_kW': 10 ** load_samples[i],
                    'power_factor': pf_samples[i]
                })
        
        else:  # microgrid
            solar_samples = np.linspace(0, 3, n_samples)  # log10
            battery_samples = np.linspace(1, 3.7, n_samples)
            load_samples = np.linspace(1, 3.3, n_samples)
            
            np.random.shuffle(solar_samples)
            np.random.shuffle(battery_samples)
            np.random.shuffle(load_samples)
            
            for i in range(n_samples):
                designs.append({
                    'solar_kW': 10 ** solar_samples[i],
                    'battery_kWh': 10 ** battery_samples[i],
                    'load_kW': 10 ** load_samples[i]
                })
        
        return designs

# =============================================================================
# PROGRESSIVE OPTIMIZER - Ensures Continuous Improvement
# =============================================================================

class ProgressiveOptimizer:
    """Ensures each generation improves on previous best"""
    
    def __init__(self, physics: GridPhysics, surrogate: MLSurrogate = None):
        self.physics = physics
        self.surrogate = surrogate
        self.mutator = None
        self.best_design = None
        self.best_efficiency = 0.0
        self.generation_history = []
        self.novelty_archive = []
    
    def set_grid_type(self, grid_type: str):
        self.mutator = GridMutator(grid_type)
    
    def optimize_next(self, voltage_kV: float, grid_type: str, goal: str,
                      n_mutations: int = 5, use_surrogate: bool = True) -> Dict:
        """Generate new design that attempts to beat previous best"""
        
        if self.mutator is None:
            self.set_grid_type(grid_type)
        
        candidates = []
        
        if self.best_design is not None:
            # Mutate best design
            for _ in range(n_mutations):
                mutated = self.mutator.mutate(self.best_design, mutation_strength=0.2)
                candidates.append(mutated)
            
            # Crossover with novelty archive
            if len(self.novelty_archive) >= 2:
                for _ in range(2):
                    parent2 = np.random.choice(self.novelty_archive)
                    child = self.mutator.crossover(self.best_design, parent2)
                    candidates.append(child)
        else:
            # Initial population
            candidates = self.mutator.latin_hypercube_init(n_mutations * 2, voltage_kV)
        
        # Evaluate candidates
        best_candidate = None
        best_score = self.best_efficiency
        
        for candidate in candidates:
            try:
                result = self.physics.evaluate(voltage_kV, candidate, grid_type)
                if result.get('is_stable', False) and result.get('efficiency', 0) > best_score:
                    best_score = result['efficiency']
                    best_candidate = {**result, **candidate}
            except Exception as e:
                logger.warning(f"Candidate evaluation failed: {e}")
                continue
        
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
        
        # Explore novel space if no improvement
        return self._explore_novel_space(voltage_kV, grid_type)
    
    def _is_novel(self, design: Dict, threshold: float = 0.1) -> bool:
        """Check if design is sufficiently different from archive"""
        if not self.novelty_archive:
            return True
        
        param_keys = ['line_impedance_ohm', 'load_MW', 'generation_MW', 'feeder_impedance_ohm',
                     'load_kW', 'power_factor', 'solar_kW', 'battery_kWh']
        
        for archived in self.novelty_archive:
            distance = 0
            count = 0
            for key in param_keys:
                if key in design and key in archived:
                    rel_diff = abs(design[key] - archived[key]) / (abs(archived[key]) + 1e-6)
                    distance += rel_diff
                    count += 1
            
            if count > 0 and distance / count < threshold:
                return False
        return True
    
    def _explore_novel_space(self, voltage_kV: float, grid_type: str) -> Dict:
        """Aggressive exploration when no improvement found"""
        logger.info("Progressive: Exploring novel space...")
        
        if self.mutator is None:
            self.set_grid_type(grid_type)
        
        candidates = self.mutator.latin_hypercube_init(20, voltage_kV)
        
        best_result = None
        best_eff = 0
        
        for candidate in candidates:
            try:
                result = self.physics.evaluate(voltage_kV, candidate, grid_type)
                if result.get('is_stable', False):
                    novelty_score = 1.0 if self._is_novel(candidate) else 0.5
                    adjusted_eff = result['efficiency'] * novelty_score
                    
                    if adjusted_eff > best_eff:
                        best_eff = adjusted_eff
                        best_result = {**result, **candidate}
            except Exception as e:
                logger.warning(f"Novel exploration failed: {e}")
                continue
        
        if best_result:
            logger.info(f"Progressive: Novel design found with efficiency = {best_result.get('efficiency', 0):.1f}%")
            return best_result
        
        return {}

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================


def create_efficiency_landscape(voltage_kV: float, grid_type: str, 
                                 physics: GridPhysics, designs: List[Dict]) -> go.Figure:
    """3D efficiency landscape for power grids"""
    
    if grid_type == 'transmission':
        Z_range = np.linspace(5, 50, 30)
        load_range = np.linspace(100, 800, 30)
        Z_grid, L_grid = np.meshgrid(Z_range, load_range)
        
        eff_grid = np.zeros_like(Z_grid)
        for i in range(Z_grid.shape[0]):
            for j in range(Z_grid.shape[1]):
                result = physics.evaluate_transmission(voltage_kV, {
                    'line_impedance_ohm': Z_grid[i,j], 'load_MW': L_grid[i,j],
                    'generation_MW': L_grid[i,j] * 1.05, 'line_length_km': 100
                })
                eff_grid[i,j] = result['efficiency'] if result['is_stable'] else 0
        
        fig = go.Figure(data=[go.Surface(x=Z_range, y=load_range, z=eff_grid,
            colorscale='Viridis', colorbar=dict(title="Efficiency (%)"))])
        fig.update_layout(title="Transmission Efficiency: Impedance vs Load",
            scene=dict(xaxis_title="Line Impedance (Ω)", yaxis_title="Load (MW)", 
                      zaxis_title="Efficiency (%)"), height=700)
    
    elif grid_type == 'distribution':
        Z_range = np.linspace(0.5, 10, 30)
        load_range = np.linspace(500, 10000, 30)
        Z_grid, L_grid = np.meshgrid(Z_range, load_range)
        
        eff_grid = np.zeros_like(Z_grid)
        for i in range(Z_grid.shape[0]):
            for j in range(Z_grid.shape[1]):
                result = physics.evaluate_distribution(voltage_kV, {
                    'feeder_impedance_ohm': Z_grid[i,j], 'load_kW': L_grid[i,j], 'power_factor': 0.95
                })
                eff_grid[i,j] = result['efficiency'] if result['is_stable'] else 0
        
        fig = go.Figure(data=[go.Surface(x=Z_range, y=load_range, z=eff_grid,
            colorscale='Viridis', colorbar=dict(title="Efficiency (%)"))])
        fig.update_layout(title="Distribution Efficiency: Impedance vs Load",
            scene=dict(xaxis_title="Feeder Impedance (Ω)", yaxis_title="Load (kW)", 
                      zaxis_title="Efficiency (%)"), height=700)
    
    else:  # microgrid
        solar_range = np.linspace(20, 200, 30)
        battery_range = np.linspace(50, 500, 30)
        S_grid, B_grid = np.meshgrid(solar_range, battery_range)
        
        eff_grid = np.zeros_like(S_grid)
        for i in range(S_grid.shape[0]):
            for j in range(S_grid.shape[1]):
                result = physics.evaluate_microgrid(voltage_kV, {
                    'solar_kW': S_grid[i,j], 'battery_kWh': B_grid[i,j], 'load_kW': 100
                })
                eff_grid[i,j] = result['efficiency'] if result['is_stable'] else 0
        
        fig = go.Figure(data=[go.Surface(x=solar_range, y=battery_range, z=eff_grid,
            colorscale='Viridis', colorbar=dict(title="Self-Sufficiency (%)"))])
        fig.update_layout(title="Microgrid Self-Sufficiency: Solar vs Battery",
            scene=dict(xaxis_title="Solar (kW)", yaxis_title="Battery (kWh)", 
                      zaxis_title="Self-Sufficiency (%)"), height=700)
    
    return fig

def plot_optimization_convergence(designs: List[Dict]) -> go.Figure:
    """Plot optimization paths"""
    fig = go.Figure()
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow']
    
    for i, design in enumerate(designs[:8]):
        if 'optimization_path' in design:
            path = design['optimization_path']
            fig.add_trace(go.Scatter(
                x=[p['iteration'] for p in path],
                y=[p['efficiency'] for p in path],
                mode='lines+markers', name=f'Design #{i+1}',
                line=dict(width=2, color=colors[i % len(colors)]), marker=dict(size=4)
            ))
    
    fig.update_layout(title="Optimization Convergence", 
                     xaxis_title="Iteration", yaxis_title="Efficiency (%)", height=500)
    return fig

# =============================================================================
# STREAMLIT APP
# =============================================================================

def main():
    st.set_page_config(page_title="Power Grid Optimizer", page_icon="⚡", layout="wide")
    
    if 'optimization_complete' not in st.session_state:
        st.session_state.optimization_complete = False
        st.session_state.designs = []
        st.session_state.physics = GridPhysics()
        st.session_state.ml_surrogate = None
    
    st.title("⚡ AI Power Grid Optimizer")
    st.markdown("**ML-Powered Optimization for Transmission, Distribution & Microgrids**")
    st.markdown("---")
    
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        grid_type_display = st.selectbox("Grid Type", 
            ["Transmission (HV)", "Distribution (MV)", "Microgrid (DER)"])
        
        grid_map = {"Transmission (HV)": "transmission", 
                   "Distribution (MV)": "distribution", "Microgrid (DER)": "microgrid"}
        grid_type = grid_map[grid_type_display]
        
        if grid_type == 'transmission':
            voltage_kV = st.slider("Voltage (kV)", 138, 765, 230, step=23)
        elif grid_type == 'distribution':
            voltage_kV = st.slider("Voltage (kV)", 4, 35, 13, step=1)
        else:
            voltage_kV = st.slider("Voltage (kV)", 0.4, 4.0, 0.48, step=0.1)
        
        goal = st.selectbox("Optimization Goal", ["efficiency", "loss", "cost", "balanced"],
            format_func=lambda x: {"efficiency": "Max Efficiency", "loss": "Min Losses",
                                  "cost": "Min Cost", "balanced": "Balanced"}[x])
        
        num_designs = st.number_input("Number of Designs", 1, 50, 5)
        learning_rate = st.slider("Learning Rate", 0.05, 1.0, 0.15, 0.05)
        max_iter = st.slider("Max Iterations", 50, 300, 150, 50)
        
        st.markdown("---")
        if st.button("🚀 Run Optimization", type="primary", use_container_width=True):
            run_optimization(voltage_kV, grid_type, goal, num_designs, learning_rate, max_iter)
    
    if st.session_state.optimization_complete:
        display_results(st.session_state.designs, grid_type, voltage_kV, st.session_state.physics)
    else:
        st.info("👈 Configure parameters and click 'Run Optimization' to begin")

def run_optimization(voltage_kV: float, grid_type: str, goal: str,
                     num_designs: int, learning_rate: float, max_iter: int):
    """Run hybrid optimization with gradient descent + progressive improvement"""
    st.session_state.physics = GridPhysics()
    st.session_state.ml_surrogate = MLSurrogate(grid_type)
    
    # Initialize both optimizers
    gradient_optimizer = SmartGradientOptimizer(st.session_state.physics)
    progressive = ProgressiveOptimizer(st.session_state.physics, st.session_state.ml_surrogate)
    progressive.set_grid_type(grid_type)
    
    designs = []
    
    progress = st.progress(0)
    status = st.empty()
    
    for i in range(num_designs):
        try:
            # Alternate between gradient descent and progressive optimization
            use_progressive = (i % 3 == 0) and i > 0 and progressive.best_design is not None
            
            if use_progressive:
                status.info(f"🧬 Progressive exploration: design {i+1}/{num_designs}...")
                result = progressive.optimize_next(voltage_kV, grid_type, goal, n_mutations=5)
                if not result or not result.get('is_stable', False):
                    result = gradient_optimizer.optimize(voltage_kV, grid_type, goal, 
                                                        learning_rate, max_iter, i)
            else:
                status.info(f"📉 Gradient optimization: design {i+1}/{num_designs}...")
                result = gradient_optimizer.optimize(voltage_kV, grid_type, goal, 
                                                    learning_rate, max_iter, i)
            
            designs.append(result)
            
            # Update progressive optimizer with new result
            if result.get('is_stable', False):
                if result.get('efficiency', 0) > progressive.best_efficiency:
                    progressive.best_design = result
                    progressive.best_efficiency = result['efficiency']
            
        except Exception as e:
            logger.error(f"Optimization failed for design {i}: {e}")
            continue
        
        progress.progress((i + 1) / num_designs)
    
    # Train ML surrogate on collected data
    if len(designs) >= 10:
        status.info("🧠 Training ML surrogate model...")
        st.session_state.ml_surrogate.train(designs, voltage_kV)
    
    designs.sort(key=lambda x: x.get('efficiency', 0), reverse=True)
    st.session_state.designs = designs
    st.session_state.progressive = progressive
    st.session_state.optimization_complete = True
    
    safe_count = sum(1 for d in designs if d.get('is_stable', False))
    status.success(f"✅ Generated {len(designs)} designs ({safe_count} stable). ML trained: {st.session_state.ml_surrogate.is_trained}")
    time.sleep(0.5)
    st.rerun()

def display_results(designs: List[Dict], grid_type: str, voltage_kV: float, physics: GridPhysics):
    """Display comprehensive results with multiple analysis tabs"""
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🎯 Results", "📈 Convergence", "🗺️ Landscape", 
        "📊 Analysis", "🧠 ML Surrogate", "📋 Data Table"
    ])
    
    with tab1:
        st.subheader("🏆 Top Optimized Designs")
        cols = st.columns(min(3, len(designs)))
        
        for i, design in enumerate(designs[:3]):
            with cols[i]:
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); 
                            padding: 15px; border-radius: 10px; color: white; margin-bottom: 10px;">
                    <h3 style="margin: 0;">Design #{i+1}</h3>
                </div>
                """, unsafe_allow_html=True)
                
                if grid_type == 'transmission':
                    st.metric("Line Impedance", f"{design.get('line_impedance_ohm', 0):.1f} Ω")
                    st.metric("Load", f"{design.get('load_MW', 0):.1f} MW")
                    st.metric("Generation", f"{design.get('generation_MW', 0):.1f} MW")
                    st.metric("Line Length", f"{design.get('line_length_km', 0):.0f} km")
                    st.metric("Loss", f"{design.get('loss_MW', 0):.2f} MW")
                    st.metric("Voltage Drop", f"{design.get('voltage_drop_percent', 0):.2f}%")
                elif grid_type == 'distribution':
                    st.metric("Feeder Impedance", f"{design.get('feeder_impedance_ohm', 0):.2f} Ω")
                    st.metric("Load", f"{design.get('load_kW', 0):.1f} kW")
                    st.metric("Power Factor", f"{design.get('power_factor', 0):.3f}")
                    st.metric("Loss", f"{design.get('loss_kW', 0):.2f} kW")
                    st.metric("Voltage Drop", f"{design.get('voltage_drop_percent', 0):.2f}%")
                else:
                    st.metric("Solar Capacity", f"{design.get('solar_kW', 0):.1f} kW")
                    st.metric("Battery Storage", f"{design.get('battery_kWh', 0):.1f} kWh")
                    st.metric("Load", f"{design.get('load_kW', 0):.1f} kW")
                    st.metric("Solar Output", f"{design.get('solar_output_kW', 0):.1f} kW")
                    st.metric("Grid Import", f"{design.get('grid_import_kW', 0):.1f} kW")
                
                st.metric("Efficiency", f"{design.get('efficiency', 0):.1f}%")
                st.metric("Iterations", design.get('iterations_used', 'N/A'))
                if design.get('is_stable'):
                    st.success("✓ STABLE")
                else:
                    st.error("✗ UNSTABLE")
    
    with tab2:
        st.subheader("📈 Optimization Convergence")
        fig = plot_optimization_convergence(designs)
        st.plotly_chart(fig, width='stretch')
        
        st.markdown("""
        **What you're seeing:** Each line shows one optimization run climbing toward maximum efficiency.
        - Steep climbs = rapid improvement
        - Plateaus = local optimum reached
        - Drops = recovery from unstable region
        """)
    
    with tab3:
        st.subheader("🗺️ Efficiency Landscape")
        with st.spinner("Generating 3D landscape (computing 900 points)..."):
            fig = create_efficiency_landscape(voltage_kV, grid_type, physics, designs)
            st.plotly_chart(fig, width='stretch')
        
        st.markdown("""
        **What you're seeing:** 
        - 3D surface showing efficiency across parameter space
        - Peaks = High efficiency regions (optimal design space)
        - Valleys = Low efficiency or unstable regions
        """)
    
    with tab4:
        st.subheader("📊 Statistical Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Diversity Metrics")
            if len(designs) >= 2:
                efficiencies = [d.get('efficiency', 0) for d in designs if d.get('is_stable', False)]
                if efficiencies:
                    eff_mean = np.mean(efficiencies)
                    eff_std = np.std(efficiencies)
                    eff_range = max(efficiencies) - min(efficiencies)
                    
                    st.metric("Mean Efficiency", f"{eff_mean:.1f}%")
                    st.metric("Std Deviation", f"{eff_std:.2f}%")
                    st.metric("Range", f"{eff_range:.1f}%")
                    
                    diversity_score = min(1.0, eff_std / 10.0)
                    st.metric("Diversity Score", f"{diversity_score*100:.0f}%")
                    
                    if diversity_score > 0.5:
                        st.success("✅ High diversity - multiple unique solutions")
                    elif diversity_score > 0.2:
                        st.info("ℹ️ Moderate diversity")
                    else:
                        st.warning("⚠️ Low diversity - designs are similar")
        
        with col2:
            st.markdown("#### Convergence Statistics")
            iterations = [d.get('iterations_used', 0) for d in designs]
            st.metric("Avg Iterations", f"{np.mean(iterations):.0f}")
            st.metric("Min Iterations", f"{min(iterations) if iterations else 0}")
            st.metric("Max Iterations", f"{max(iterations) if iterations else 0}")
            
            safe_count = sum(1 for d in designs if d.get('is_stable', False))
            st.metric("Stability Rate", f"{safe_count / len(designs) * 100:.0f}%")
            st.metric("Total Evaluations", physics.evaluation_count)
    
    with tab5:
        st.subheader("🧠 ML Surrogate Model")
        
        if st.session_state.ml_surrogate and st.session_state.ml_surrogate.is_trained:
            surrogate = st.session_state.ml_surrogate
            st.success(f"✅ **ML Model Active** - Trained on {surrogate.training_size} designs")
            
            # Feature importance
            importance = surrogate.get_feature_importance()
            if importance:
                st.markdown("#### Feature Importance")
                sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)
                
                fig = go.Figure(data=[go.Bar(
                    x=[v for _, v in sorted_items],
                    y=[k for k, _ in sorted_items],
                    orientation='h',
                    marker=dict(color=[v for _, v in sorted_items], colorscale='Viridis')
                )])
                fig.update_layout(
                    title="Which parameters matter most?",
                    xaxis_title="Importance Score",
                    height=300
                )
                st.plotly_chart(fig, width='stretch')
                
                st.info(f"**Most important:** {sorted_items[0][0]} - This parameter has the biggest impact")
        else:
            st.warning("⚠️ ML Surrogate not available - need 10+ designs to train")
    
    with tab6:
        st.subheader("📋 All Designs Data")
        
        table_data = []
        for i, d in enumerate(designs):
            row = {'Rank': f'#{i+1}'}
            
            if grid_type == 'transmission':
                row['Z (Ω)'] = f"{d.get('line_impedance_ohm', 0):.1f}"
                row['Load (MW)'] = f"{d.get('load_MW', 0):.1f}"
                row['Gen (MW)'] = f"{d.get('generation_MW', 0):.1f}"
                row['Length (km)'] = f"{d.get('line_length_km', 0):.0f}"
                row['Loss (MW)'] = f"{d.get('loss_MW', 0):.2f}"
            elif grid_type == 'distribution':
                row['Z (Ω)'] = f"{d.get('feeder_impedance_ohm', 0):.2f}"
                row['Load (kW)'] = f"{d.get('load_kW', 0):.1f}"
                row['PF'] = f"{d.get('power_factor', 0):.3f}"
                row['Loss (kW)'] = f"{d.get('loss_kW', 0):.2f}"
            else:
                row['Solar (kW)'] = f"{d.get('solar_kW', 0):.1f}"
                row['Battery (kWh)'] = f"{d.get('battery_kWh', 0):.1f}"
                row['Load (kW)'] = f"{d.get('load_kW', 0):.1f}"
                row['Import (kW)'] = f"{d.get('grid_import_kW', 0):.1f}"
            
            row['Efficiency'] = f"{d.get('efficiency', 0):.1f}%"
            row['Iters'] = d.get('iterations_used', 'N/A')
            row['Stable'] = '✓' if d.get('is_stable', False) else '✗'
            table_data.append(row)
        
        st.dataframe(pd.DataFrame(table_data), width='stretch', height=400)

if __name__ == "__main__":
    main()

