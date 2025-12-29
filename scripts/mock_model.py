import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from typing import List, Dict, Tuple
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# =============================================================================
# CIRCUIT ENCODER - Vector Embeddings (THE REAL THING)
# =============================================================================

class CircuitEncoder:
    """Convert circuits to vectors - this is what makes ML possible"""
    
    @staticmethod
    def encode(R: float, V_led: float, I_mA: float) -> np.ndarray:
        """Circuit → Vector (5D embedding space)"""
        vector = np.array([
            np.log10(R) if R > 0 else 0,  # Log scale for resistance
            V_led,                          # Linear for voltage
            I_mA / 10,                      # Scaled current
            R * I_mA / 1000,                # Power interaction term
            V_led / (I_mA + 0.1) * 1000     # Efficiency proxy
        ])
        return vector
    
    @staticmethod
    def visualize_embedding_space(designs: List[Dict]) -> go.Figure:
        """Show where designs live in vector space"""
        # Encode all designs
        vectors = []
        efficiencies = []
        safety_status = []
        labels = []
        
        for i, design in enumerate(designs):
            if 'R' in design:
                vec = CircuitEncoder.encode(design['R'], design['V_led'], design['I_mA'])
                vectors.append(vec)
                efficiencies.append(design['efficiency'])
                safety_status.append(1 if design['is_safe'] else 0)
                labels.append(f"Design #{i+1}")
        
        vectors = np.array(vectors)
        
        # Reduce to 3D for visualization using PCA
        if len(vectors) >= 3:
            pca = PCA(n_components=3)
            vectors_3d = pca.fit_transform(vectors)
            
            # Create 3D scatter plot
            fig = go.Figure(data=[go.Scatter3d(
                x=vectors_3d[:, 0],
                y=vectors_3d[:, 1],
                z=vectors_3d[:, 2],
                mode='markers+text',
                marker=dict(
                    size=10,
                    color=efficiencies,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Efficiency (%)"),
                    line=dict(
                        color=[('green' if s else 'red') for s in safety_status],
                        width=2
                    )
                ),
                text=labels,
                textposition="top center",
                hovertemplate='<b>%{text}</b><br>' +
                              'Efficiency: %{marker.color:.1f}%<br>' +
                              '<extra></extra>'
            )])
            
            fig.update_layout(
                title="Circuit Design Space (Vector Embeddings in 3D)",
                scene=dict(
                    xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)",
                    yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)",
                    zaxis_title=f"PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)"
                ),
                height=600
            )
            
            return fig
        
        return None

# =============================================================================
# PHYSICS ENGINE WITH TRACKING
# =============================================================================

class CircuitPhysics:
    """Real physics with full evaluation tracking"""
    
    def __init__(self):
        self.evaluation_history = []
    
    def evaluate_led(self, V_supply: float, R: float, V_led: float, I_mA: float) -> Dict:
        """LED circuit evaluation with tracking"""
        try:
            I_A = I_mA / 1000
            V_resistor = V_supply - V_led
            I_actual = V_resistor / R if R > 0 else 0
            
            P_resistor = I_actual ** 2 * R
            P_led = V_led * I_actual
            P_total = V_supply * I_actual
            
            efficiency = (P_led / P_total * 100) if P_total > 0 else 0
            
            is_safe = (
                P_resistor < 0.25 and
                I_actual < 0.030 and
                V_led < 3.5 and
                R > 0
            )
            
            result = {
                'efficiency': efficiency,
                'power_mW': P_resistor * 1000,
                'current_actual': I_actual * 1000,
                'is_safe': is_safe,
                'type': 'LED Circuit',
                'R': R,
                'V_led': V_led,
                'I_mA': I_actual * 1000,
                'V_supply': V_supply
            }
            
            # Track this evaluation
            self.evaluation_history.append({
                'design': result.copy(),
                'timestamp': time.time()
            })
            
            return result
            
        except Exception as e:
            return {
                'efficiency': 0,
                'power_mW': 9999,
                'current_actual': 0,
                'is_safe': False,
                'type': 'LED Circuit',
                'error': str(e)
            }

# =============================================================================
# GRADIENT OPTIMIZER WITH VISUALIZATION
# =============================================================================

class VisualizedGradientOptimizer:
    """Gradient descent with step-by-step visualization"""
    
    def __init__(self, physics: CircuitPhysics):
        self.physics = physics
        self.optimization_path = []
    
    def optimize_led(self, V_supply: float, learning_rate: float = 0.5, 
                     max_iter: int = 100) -> Dict:
        """Optimize with full path tracking"""
        
        # Random starting point
        R = np.random.uniform(200, 800)
        V_led = np.random.uniform(2.0, 3.2)
        I_mA = np.random.uniform(12, 22)
        
        path = []
        gradients = []
        
        for i in range(max_iter):
            # Evaluate current position
            current = self.physics.evaluate_led(V_supply, R, V_led, I_mA)
            
            # Track this step
            path.append({
                'iteration': i,
                'R': R,
                'V_led': V_led,
                'I_mA': I_mA,
                'efficiency': current['efficiency'],
                'power': current['power_mW'],
                'is_safe': current['is_safe']
            })
            
            if not current['is_safe']:
                # Reset to safer region
                R = np.random.uniform(300, 600)
                V_led = np.random.uniform(2.0, 2.5)
                I_mA = np.random.uniform(15, 20)
                continue
            
            # Compute gradient (direction of improvement)
            delta = 0.1
            base_eff = current['efficiency']
            
            eff_R_plus = self.physics.evaluate_led(V_supply, R + delta, V_led, I_mA)['efficiency']
            eff_V_plus = self.physics.evaluate_led(V_supply, R, V_led + 0.01, I_mA)['efficiency']
            eff_I_plus = self.physics.evaluate_led(V_supply, R, V_led, I_mA + delta)['efficiency']
            
            grad_R = (eff_R_plus - base_eff) / delta
            grad_V = (eff_V_plus - base_eff) / 0.01
            grad_I = (eff_I_plus - base_eff) / delta
            
            # Track gradient
            grad_norm = np.sqrt(grad_R**2 + grad_V**2 + grad_I**2)
            gradients.append({
                'iteration': i,
                'grad_R': grad_R,
                'grad_V': grad_V,
                'grad_I': grad_I,
                'grad_norm': grad_norm
            })
            
            # Update parameters (gradient ascent for maximization)
            R += learning_rate * grad_R
            V_led += learning_rate * 0.01 * grad_V
            I_mA += learning_rate * 0.1 * grad_I
            
            # Clamp to valid ranges
            R = np.clip(R, 50, 2000)
            V_led = np.clip(V_led, 1.8, 3.3)
            I_mA = np.clip(I_mA, 8, 30)
            
            # Stop if converged
            if grad_norm < 0.01:
                break
        
        final = self.physics.evaluate_led(V_supply, R, V_led, I_mA)
        
        return {
            **final,
            'optimization_path': path,
            'gradients': gradients
        }

# =============================================================================
# DIVERSITY CALCULATOR
# =============================================================================

class DiversityAnalyzer:
    """Analyze design diversity in embedding space"""
    
    @staticmethod
    def calculate_diversity(designs: List[Dict]) -> Dict:
        """Calculate multiple diversity metrics"""
        if len(designs) < 2:
            return {'diversity_score': 0.0, 'explanation': 'Need at least 2 designs'}
        
        # Encode to vectors
        encoder = CircuitEncoder()
        vectors = []
        for d in designs:
            if 'R' in d:
                vec = encoder.encode(d['R'], d['V_led'], d['I_mA'])
                vectors.append(vec)
        
        vectors = np.array(vectors)
        
        # Calculate pairwise distances
        distances = []
        n = len(vectors)
        for i in range(n):
            for j in range(i+1, n):
                # Euclidean distance
                dist = np.linalg.norm(vectors[i] - vectors[j])
                distances.append(dist)
        
        avg_distance = np.mean(distances)
        std_distance = np.std(distances)
        
        # Normalize to 0-1 range
        diversity_score = min(1.0, avg_distance / 10.0)
        
        # Efficiency variance
        efficiencies = [d['efficiency'] for d in designs if 'efficiency' in d]
        eff_variance = np.var(efficiencies)
        
        return {
            'diversity_score': diversity_score,
            'avg_distance': avg_distance,
            'std_distance': std_distance,
            'efficiency_variance': eff_variance,
            'explanation': f"Designs are {'diverse' if diversity_score > 0.5 else 'similar'}"
        }

# =============================================================================
# STREAMLIT APP
# =============================================================================

def main():
    st.set_page_config(page_title="Circuit Optimizer", page_icon="⚡", layout="wide")
    
    # Initialize session state
    if 'optimization_complete' not in st.session_state:
        st.session_state.optimization_complete = False
        st.session_state.designs = []
        st.session_state.physics = CircuitPhysics()
    
    # Header
    st.title("⚡ AI Circuit Optimizer - Real Visualization")
    st.markdown("**See the actual optimization process: gradients, embeddings, and search paths**")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    V_supply = st.sidebar.slider("Supply Voltage (V)", 3.0, 24.0, 5.0, 0.5)
    num_designs = st.sidebar.slider("Number of Designs", 3, 10, 5)
    learning_rate = st.sidebar.slider("Learning Rate", 0.1, 2.0, 0.5, 0.1)
    
    if st.sidebar.button("🚀 Run Optimization", type="primary"):
        run_optimization(V_supply, num_designs, learning_rate)
    
    # Display results if available
    if st.session_state.optimization_complete:
        display_visualizations(st.session_state.designs)

def run_optimization(V_supply: float, num_designs: int, learning_rate: float):
    """Run the actual optimization with visualization"""
    
    # Reset physics tracker
    st.session_state.physics = CircuitPhysics()
    optimizer = VisualizedGradientOptimizer(st.session_state.physics)
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    designs = []
    
    # Phase 1: Generate diverse starting points
    status_text.info("🔍 Phase 1: Exploring design space...")
    progress_bar.progress(20)
    time.sleep(0.5)
    
    # Phase 2: Run optimization from each starting point
    status_text.info("📈 Phase 2: Running gradient descent...")
    
    for i in range(num_designs):
        result = optimizer.optimize_led(V_supply, learning_rate, max_iter=100)
        designs.append(result)
        progress_bar.progress(20 + int((i + 1) / num_designs * 60))
        time.sleep(0.2)
    
    # Phase 3: Analyze diversity
    status_text.info("✅ Phase 3: Analyzing diversity...")
    progress_bar.progress(90)
    time.sleep(0.3)
    
    # Sort by efficiency
    designs.sort(key=lambda x: x['efficiency'], reverse=True)
    
    progress_bar.progress(100)
    status_text.success("✅ Optimization complete!")
    
    # Store in session state
    st.session_state.designs = designs
    st.session_state.optimization_complete = True
    
    # Force rerun to show results
    st.rerun()

def display_visualizations(designs: List[Dict]):
    """Display all visualizations"""
    
    st.markdown("---")
    st.header("📊 Optimization Results & Analysis")
    
    # Tab layout for different visualizations
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Vector Embeddings", 
        "📈 Convergence Paths", 
        "🧭 Gradient Flow",
        "🏆 Final Designs"
    ])
    
    with tab1:
        st.subheader("Circuit Design Space (Vector Embeddings)")
        st.markdown("**This shows WHERE each design lives in the 5D parameter space (reduced to 3D)**")
        
        fig = CircuitEncoder.visualize_embedding_space(designs)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
            
            st.info("""
            **What you're seeing:**
            - Each point is a circuit design in vector space
            - Color = Efficiency (darker = better)
            - Green border = Safe, Red border = Unsafe
            - Distance between points = How different the designs are
            - PCA percentages show how much variance each axis captures
            """)
    
    with tab2:
        st.subheader("Optimization Convergence Paths")
        st.markdown("**Each line shows one optimization run converging to optimal design**")
        
        fig = plot_convergence_paths(designs)
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            avg_iterations = np.mean([len(d['optimization_path']) for d in designs if 'optimization_path' in d])
            st.metric("Avg Iterations", f"{avg_iterations:.0f}")
        with col2:
            best_efficiency = designs[0]['efficiency']
            st.metric("Best Efficiency", f"{best_efficiency:.1f}%")
        with col3:
            safe_count = sum(1 for d in designs if d['is_safe'])
            st.metric("Safe Designs", f"{safe_count}/{len(designs)}")
    
    with tab3:
        st.subheader("Gradient Vector Field")
        st.markdown("**Shows the direction and magnitude of improvement at each step**")
        
        fig = plot_gradient_vectors(designs[0])  # Show best design's gradients
        st.plotly_chart(fig, use_container_width=True)
        
        st.info("""
        **What you're seeing:**
        - X-axis = Optimization iterations
        - Each line shows gradient for one parameter (R, V, I)
        - Magnitude = How much that parameter should change
        - Gradient → 0 means we found the optimum
        """)
    
    with tab4:
        st.subheader("🏆 Top Optimized Designs")
        
        # Diversity analysis
        diversity = DiversityAnalyzer.calculate_diversity(designs)
        
        col1, col2 = st.columns([1, 3])
        with col1:
            st.metric("Diversity Score", f"{diversity['diversity_score']*100:.0f}%")
            st.metric("Avg Distance", f"{diversity['avg_distance']:.2f}")
            if diversity['diversity_score'] > 0.5:
                st.success("✅ Good diversity")
            else:
                st.warning("⚠️ Low diversity - designs are similar")
        
        with col2:
            # Display top 3 designs as cards
            cols = st.columns(3)
            for i, design in enumerate(designs[:3]):
                with cols[i]:
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                                padding: 15px; border-radius: 10px; color: white;">
                        <h4>Design #{i+1}</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.metric("Resistor", f"{design['R']:.1f} Ω")
                    st.metric("LED Voltage", f"{design['V_led']:.2f} V")
                    st.metric("Current", f"{design['I_mA']:.1f} mA")
                    st.metric("Efficiency", f"{design['efficiency']:.1f}%")
                    st.metric("Power Loss", f"{design['power_mW']:.1f} mW")
                    
                    if design['is_safe']:
                        st.success("✓ SAFE")
                    else:
                        st.error("✗ UNSAFE")
        
        # Detailed table
        st.markdown("### 📋 Detailed Comparison")
        table_data = []
        for i, d in enumerate(designs):
            table_data.append({
                'Design': f'#{i+1}',
                'R (Ω)': f"{d['R']:.1f}",
                'V_led (V)': f"{d['V_led']:.2f}",
                'I (mA)': f"{d['I_mA']:.1f}",
                'Efficiency (%)': f"{d['efficiency']:.1f}",
                'Power (mW)': f"{d['power_mW']:.1f}",
                'Safe': '✓' if d['is_safe'] else '✗'
            })
        st.dataframe(pd.DataFrame(table_data), use_container_width=True)

def plot_convergence_paths(designs: List[Dict]) -> go.Figure:
    """Plot optimization convergence for all designs"""
    fig = go.Figure()
    
    for i, design in enumerate(designs[:5]):  # Show top 5
        if 'optimization_path' in design:
            path = design['optimization_path']
            fig.add_trace(go.Scatter(
                x=[p['iteration'] for p in path],
                y=[p['efficiency'] for p in path],
                mode='lines+markers',
                name=f'Design #{i+1}',
                line=dict(width=2),
                marker=dict(size=4)
            ))
    
    fig.update_layout(
        xaxis_title="Iteration",
        yaxis_title="Efficiency (%)",
        hovermode='x unified',
        height=500
    )
    
    return fig

def plot_gradient_vectors(design: Dict) -> go.Figure:
    """Plot gradient magnitudes over time"""
    if 'gradients' not in design:
        return go.Figure()
    
    gradients = design['gradients']
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=[g['iteration'] for g in gradients],
        y=[g['grad_R'] for g in gradients],
        mode='lines',
        name='∂Efficiency/∂R',
        line=dict(color='red')
    ))
    
    fig.add_trace(go.Scatter(
        x=[g['iteration'] for g in gradients],
        y=[g['grad_V'] for g in gradients],
        mode='lines',
        name='∂Efficiency/∂V',
        line=dict(color='blue')
    ))
    
    fig.add_trace(go.Scatter(
        x=[g['iteration'] for g in gradients],
        y=[g['grad_I'] for g in gradients],
        mode='lines',
        name='∂Efficiency/∂I',
        line=dict(color='green')
    ))
    
    fig.add_trace(go.Scatter(
        x=[g['iteration'] for g in gradients],
        y=[g['grad_norm'] for g in gradients],
        mode='lines',
        name='Gradient Magnitude',
        line=dict(color='purple', width=3, dash='dash')
    ))
    
    fig.update_layout(
        xaxis_title="Iteration",
        yaxis_title="Gradient Value",
        hovermode='x unified',
        height=500
    )
    
    return fig

if __name__ == "__main__":
    main()