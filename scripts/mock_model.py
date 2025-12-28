import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Dict, Tuple
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# =============================================================================
# PART 1: CIRCUIT REPRESENTATION (Vector Embeddings)
# =============================================================================

class CircuitEncoder:
    """
    Convert circuits to vectors for ML processing
    This lets you do math on circuits!
    """
    
    @staticmethod
    def encode(R: float, V_led: float, I_mA: float) -> np.ndarray:
        """
        Circuit → Vector
        This is your "embedding"
        """
        # Normalize to similar scales
        vector = np.array([
            np.log10(R),           # Log scale for resistance
            V_led,                  # Linear for voltage
            I_mA / 10,              # Scale down current
            R * I_mA / 1000,        # Interaction term
            V_led / I_mA * 1000     # Efficiency proxy
        ])
        return vector
    
    @staticmethod
    def decode(vector: np.ndarray) -> Tuple[float, float, float]:
        """Vector → Circuit"""
        R = 10 ** vector[0]
        V_led = vector[1]
        I_mA = vector[2] * 10
        return R, V_led, I_mA

# =============================================================================
# PART 2: PERFORMANCE PREDICTOR (Linear Regression)
# =============================================================================

class CircuitPerformancePredictor:
    """
    Learn: Circuit Parameters → Performance Metrics
    This lets you predict without simulating!
    """
    
    def __init__(self):
        self.efficiency_model = LinearRegression()
        self.power_model = LinearRegression()
        self.safety_model = LinearRegression()
        self.scaler = StandardScaler()
        self.is_trained = False
    
    def train(self, circuits: List[Dict], performances: List[Dict]):
        """
        Learn from past circuits
        
        Input: Circuit parameters
        Output: Efficiency, Power, Safety score
        """
        # Encode circuits as vectors
        encoder = CircuitEncoder()
        X = []
        y_efficiency = []
        y_power = []
        y_safety = []
        
        for circuit, perf in zip(circuits, performances):
            vec = encoder.encode(circuit['R'], circuit['V_led'], circuit['I_mA'])
            X.append(vec)
            y_efficiency.append(perf['efficiency'])
            y_power.append(perf['power_mW'])
            y_safety.append(1.0 if perf['is_safe'] else 0.0)
        
        X = np.array(X)
        y_efficiency = np.array(y_efficiency)
        y_power = np.array(y_power)
        y_safety = np.array(y_safety)
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train models
        self.efficiency_model.fit(X_scaled, y_efficiency)
        self.power_model.fit(X_scaled, y_power)
        self.safety_model.fit(X_scaled, y_safety)
        
        self.is_trained = True
        
        # Calculate R² scores
        eff_score = self.efficiency_model.score(X_scaled, y_efficiency)
        power_score = self.power_model.score(X_scaled, y_power)
        safety_score = self.safety_model.score(X_scaled, y_safety)
        
        print(f"📊 Predictor trained:")
        print(f"   Efficiency R²: {eff_score:.3f}")
        print(f"   Power R²: {power_score:.3f}")
        print(f"   Safety R²: {safety_score:.3f}")
    
    def predict(self, R: float, V_led: float, I_mA: float) -> Dict:
        """Fast prediction without physics simulation"""
        if not self.is_trained:
            raise Exception("Model not trained yet!")
        
        encoder = CircuitEncoder()
        vec = encoder.encode(R, V_led, I_mA).reshape(1, -1)
        vec_scaled = self.scaler.transform(vec)
        
        return {
            'efficiency': self.efficiency_model.predict(vec_scaled)[0],
            'power_mW': self.power_model.predict(vec_scaled)[0],
            'safety_score': self.safety_model.predict(vec_scaled)[0],
            'is_safe': self.safety_model.predict(vec_scaled)[0] > 0.5
        }

# =============================================================================
# PART 3: GRADIENT-BASED OPTIMIZER (Calculus)
# =============================================================================

class GradientOptimizer:
    """
    Use calculus to find optimal circuit
    This is MUCH faster than evolution for fine-tuning
    """
    
    def __init__(self, physics_model):
        self.physics = physics_model
    
    def compute_gradient(self, R: float, V_led: float, I_mA: float, 
                        V_supply: float, delta: float = 0.01) -> np.ndarray:
        """
        Calculate how changing each parameter affects performance
        This is the "derivative" - direction of improvement
        
        ∂(efficiency)/∂R, ∂(efficiency)/∂V_led, ∂(efficiency)/∂I
        """
        # Current performance
        base_perf = self.physics.evaluate_circuit(V_supply, R, V_led, I_mA)
        base_score = base_perf['efficiency']
        
        # Gradient for R
        perf_R = self.physics.evaluate_circuit(V_supply, R + delta, V_led, I_mA)
        grad_R = (perf_R['efficiency'] - base_score) / delta
        
        # Gradient for V_led
        perf_V = self.physics.evaluate_circuit(V_supply, R, V_led + delta, I_mA)
        grad_V = (perf_V['efficiency'] - base_score) / delta
        
        # Gradient for I
        perf_I = self.physics.evaluate_circuit(V_supply, R, V_led, I_mA + delta)
        grad_I = (perf_I['efficiency'] - base_score) / delta
        
        return np.array([grad_R, grad_V, grad_I])
    
    def optimize(self, R_init: float, V_led_init: float, I_init: float,
                V_supply: float, learning_rate: float = 0.1, 
                max_iter: int = 100) -> Dict:
        """
        Gradient ascent: Move in direction of improvement
        This is what calculus gives you!
        """
        R, V_led, I_mA = R_init, V_led_init, I_init
        
        history = []
        
        for iteration in range(max_iter):
            # Calculate gradient
            grad = self.compute_gradient(R, V_led, I_mA, V_supply)
            
            # Move in direction of improvement
            R += learning_rate * grad[0]
            V_led += learning_rate * grad[1]
            I_mA += learning_rate * grad[2]
            
            # Clip to valid ranges
            R = np.clip(R, 10, 10000)
            V_led = np.clip(V_led, 1.8, 3.5)
            I_mA = np.clip(I_mA, 5, 30)
            
            # Evaluate
            perf = self.physics.evaluate_circuit(V_supply, R, V_led, I_mA)
            
            history.append({
                'iteration': iteration,
                'R': R,
                'V_led': V_led,
                'I_mA': I_mA,
                'efficiency': perf['efficiency'],
                'gradient_norm': np.linalg.norm(grad)
            })
            
            # Stop if gradient is tiny (found local optimum)
            if np.linalg.norm(grad) < 0.01:
                print(f"✅ Converged in {iteration} iterations")
                break
        
        return {
            'R': R,
            'V_led': V_led,
            'I_mA': I_mA,
            'history': history,
            'final_performance': perf
        }

# =============================================================================
# PART 4: DIVERSITY CHECKER
# =============================================================================

class DiversityValidator:
    """
    YOUR INSIGHT: Make sure we're not just finding one solution
    Check if designs are actually different
    """
    
    @staticmethod
    def compute_diversity(designs: List[Dict]) -> float:
        """
        Measure how different the designs are
        Uses cosine distance in embedding space
        """
        encoder = CircuitEncoder()
        vectors = []
        
        for design in designs:
            vec = encoder.encode(design['R'], design['V_led'], design['I_mA'])
            vectors.append(vec)
        
        vectors = np.array(vectors)
        
        # Compute pairwise distances
        distances = []
        n = len(vectors)
        for i in range(n):
            for j in range(i+1, n):
                # Cosine distance
                dot = np.dot(vectors[i], vectors[j])
                norm_i = np.linalg.norm(vectors[i])
                norm_j = np.linalg.norm(vectors[j])
                similarity = dot / (norm_i * norm_j)
                distance = 1 - similarity
                distances.append(distance)
        
        # Average distance = diversity score
        diversity = np.mean(distances) if distances else 0
        return diversity
    
    @staticmethod
    def check_convergence(designs: List[Dict], threshold: float = 0.1) -> bool:
        """
        Warning: All designs too similar?
        """
        diversity = DiversityValidator.compute_diversity(designs)
        
        if diversity < threshold:
            print(f"⚠️  WARNING: Low diversity ({diversity:.3f})")
            print(f"    All designs converging to same solution!")
            return True
        else:
            print(f"✅ Good diversity: {diversity:.3f}")
            return False

# =============================================================================
# PART 5: PHYSICS ENGINE (Ground Truth)
# =============================================================================

class CircuitPhysics:
    """Real physics calculations"""
    
    @staticmethod
    def evaluate_circuit(V_supply: float, R: float, V_led: float, I_mA: float) -> Dict:
        """Calculate actual circuit behavior"""
        I_A = I_mA / 1000
        
        # Ohm's law
        V_resistor = V_supply - V_led
        I_actual = V_resistor / R if R > 0 else 0
        
        # Power
        P_resistor = I_actual ** 2 * R
        P_led = V_led * I_actual
        P_total = V_supply * I_actual
        
        # Efficiency
        efficiency = (P_led / P_total * 100) if P_total > 0 else 0
        
        # Safety
        is_safe = (
            P_resistor < 0.25 and
            I_actual < 0.030 and
            V_led < 3.5
        )
        
        return {
            'efficiency': efficiency,
            'power_mW': P_resistor * 1000,
            'current_actual': I_actual,
            'is_safe': is_safe
        }

# =============================================================================
# PART 6: HYBRID SYSTEM (Everything Together)
# =============================================================================

class HybridCircuitOptimizer:
    """
    YOUR VISION: Combine all approaches
    
    1. Evolution: Explore broadly
    2. Regression: Learn patterns
    3. Gradients: Fine-tune
    4. Diversity: Validate uniqueness
    """
    
    def __init__(self):
        self.physics = CircuitPhysics()
        self.predictor = CircuitPerformancePredictor()
        self.gradient_opt = GradientOptimizer(self.physics)
        self.validator = DiversityValidator()
    
    def phase1_exploration(self, V_supply: float, n_samples: int = 100) -> List[Dict]:
        """Phase 1: Random exploration (like evolution)"""
        print("\n" + "="*70)
        print("PHASE 1: BROAD EXPLORATION")
        print("="*70)
        
        circuits = []
        performances = []
        
        for _ in range(n_samples):
            R = np.random.uniform(100, 1000)
            V_led = np.random.uniform(1.8, 3.3)
            I_mA = np.random.uniform(10, 25)
            
            circuit = {'R': R, 'V_led': V_led, 'I_mA': I_mA}
            perf = self.physics.evaluate_circuit(V_supply, R, V_led, I_mA)
            
            circuits.append(circuit)
            performances.append(perf)
        
        # Keep only safe circuits
        safe_circuits = [(c, p) for c, p in zip(circuits, performances) if p['is_safe']]
        print(f"✅ Generated {len(safe_circuits)} safe designs from {n_samples} attempts")
        
        return safe_circuits
    
    def phase2_learning(self, safe_circuits: List[Tuple]) -> None:
        """Phase 2: Learn patterns (regression)"""
        print("\n" + "="*70)
        print("PHASE 2: PATTERN LEARNING")
        print("="*70)
        
        circuits = [c for c, p in safe_circuits]
        performances = [p for c, p in safe_circuits]
        
        self.predictor.train(circuits, performances)
    
    def phase3_optimization(self, V_supply: float, n_starts: int = 10) -> List[Dict]:
        """Phase 3: Gradient optimization (calculus)"""
        print("\n" + "="*70)
        print("PHASE 3: GRADIENT OPTIMIZATION")
        print("="*70)
        
        optimized_designs = []
        
        for i in range(n_starts):
            # Random starting point
            R_init = np.random.uniform(200, 800)
            V_init = np.random.uniform(2.0, 3.2)
            I_init = np.random.uniform(12, 22)
            
            print(f"\nOptimization run {i+1}/{n_starts}:")
            result = self.gradient_opt.optimize(R_init, V_init, I_init, V_supply)
            
            optimized_designs.append({
                'R': result['R'],
                'V_led': result['V_led'],
                'I_mA': result['I_mA'],
                'efficiency': result['final_performance']['efficiency'],
                'power_mW': result['final_performance']['power_mW']
            })
            
            print(f"  Final: R={result['R']:.1f}Ω, "
                  f"V={result['V_led']:.2f}V, "
                  f"I={result['I_mA']:.1f}mA, "
                  f"η={result['final_performance']['efficiency']:.1f}%")
        
        return optimized_designs
    
    def phase4_validation(self, designs: List[Dict]) -> None:
        """Phase 4: Check diversity (your insight!)"""
        print("\n" + "="*70)
        print("PHASE 4: DIVERSITY VALIDATION")
        print("="*70)
        
        converged = self.validator.check_convergence(designs)
        
        if converged:
            print("\n💡 RECOMMENDATION: Use different starting points or constraints")
        else:
            print("\n✅ Designs are sufficiently diverse")
    
    def run_full_optimization(self, V_supply: float) -> List[Dict]:
        """Run complete hybrid pipeline"""
        print("\n" + "="*70)
        print("HYBRID CIRCUIT OPTIMIZER")
        print("="*70)
        print(f"Target: {V_supply}V LED circuit")
        
        # Phase 1: Explore
        safe_circuits = self.phase1_exploration(V_supply, n_samples=200)
        
        # Phase 2: Learn
        self.phase2_learning(safe_circuits)
        
        # Phase 3: Optimize
        designs = self.phase3_optimization(V_supply, n_starts=5)
        
        # Phase 4: Validate
        self.phase4_validation(designs)
        
        # Return best designs
        designs.sort(key=lambda x: x['efficiency'], reverse=True)
        return designs

# =============================================================================
# DEMO
# =============================================================================

if __name__ == "__main__":
    optimizer = HybridCircuitOptimizer()
    
    # Run full pipeline
    best_designs = optimizer.run_full_optimization(V_supply=5.0)
    
    # Display results
    print("\n" + "="*70)
    print("TOP 3 OPTIMIZED DESIGNS")
    print("="*70)
    
    for i, design in enumerate(best_designs[:3], 1):
        print(f"\n🏆 Design #{i}:")
        print(f"   Resistor: {design['R']:.1f}Ω")
        print(f"   LED: {design['V_led']:.2f}V")
        print(f"   Current: {design['I_mA']:.1f}mA")
        print(f"   Efficiency: {design['efficiency']:.1f}%")
        print(f"   Power: {design['power_mW']:.1f}mW")
    
    # Visualize diversity
    encoder = CircuitEncoder()
    vectors = [encoder.encode(d['R'], d['V_led'], d['I_mA']) for d in best_designs]
    vectors = np.array(vectors)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(vectors[:, 0], vectors[:, 1], c=range(len(vectors)), 
                cmap='viridis', s=100, alpha=0.6)
    plt.xlabel('Resistance (log scale)')
    plt.ylabel('LED Voltage')
    plt.title('Design Space Exploration (Embedding Visualization)')
    plt.colorbar(label='Design Index')
    plt.grid(True, alpha=0.3)
    plt.savefig('design_diversity.png', dpi=150, bbox_inches='tight')
    print("\n📊 Diversity plot saved as 'design_diversity.png'")