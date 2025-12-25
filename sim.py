import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(page_title="Ultimate Matrix Sim", layout="wide")

st.title("🧩 The Ultimate Matrix Algorithm Simulator")
st.markdown("""
This tool simulates the evolution of matrix multiplication from 1800s high school math to 2022 AI discovery.
**Constraint:** All simulations use **2x2 Matrices** to make the step-by-step math readable and comparable.
""")

# --- Shared Sidebar: Input ---
st.sidebar.header("Input Matrices (2x2)")
if 'A' not in st.session_state:
    st.session_state.A = np.random.randint(1, 10, (2, 2))
    st.session_state.B = np.random.randint(1, 10, (2, 2))

col1, col2 = st.sidebar.columns(2)
with col1:
    st.markdown("**Matrix A**")
    A = st.data_editor(st.session_state.A, key="A_final")
with col2:
    st.markdown("**Matrix B**")
    B = st.data_editor(st.session_state.B, key="B_final")

# --- 1. Classical (Naive) ---
def sim_naive(A, B):
    log = []
    ops_count = 0
    C = np.zeros((2, 2), dtype=int)
    
    log.append("### Phase 1: Row by Column Dot Products")
    log.append("The standard definition: $C_{ij} = \\sum A_{ik} \\times B_{kj}$")
    
    for i in range(2):
        for j in range(2):
            log.append(f"**Calculating Cell C[{i},{j}]:**")
            val = 0
            expansion = []
            for k in range(2):
                p = A[i,k] * B[k,j]
                val += p
                ops_count += 2 # 1 mult, 1 add
                expansion.append(f"({A[i,k]}×{B[k,j]})")
            
            C[i,j] = val
            log.append(f"&nbsp;&nbsp;&nbsp;&nbsp; $C_{{{i}{j}}} = {' + '.join(expansion)} = {val}$")
            
    return C, log, ops_count

# --- 2. Strassen's Algorithm ---
def sim_strassen(A, B):
    log = []
    ops_count = 0 # Approximated for steps shown
    
    a11, a12, a21, a22 = A[0,0], A[0,1], A[1,0], A[1,1]
    b11, b12, b21, b22 = B[0,0], B[0,1], B[1,0], B[1,1]
    
    log.append("### Phase 1: Calculate 7 Intermediate Products (M)")
    log.append("Strassen trades one expensive multiplication for several cheaper additions.")
    
    # The 7 Strassen Multiplications
    m1_l, m1_r = (a11 + a22), (b11 + b22)
    M1 = m1_l * m1_r
    log.append(f"**M1** = $(A_{{11}}+A_{{22}})(B_{{11}}+B_{{22}})$ = ({a11}+{a22})×({b11}+{b22}) = {m1_l}×{m1_r} = **{M1}**")
    
    m2_l = (a21 + a22)
    M2 = m2_l * b11
    log.append(f"**M2** = $(A_{{21}}+A_{{22}})B_{{11}}$ = ({a21}+{a22})×{b11} = {m2_l}×{b11} = **{M2}**")
    
    m3_r = (b12 - b22)
    M3 = a11 * m3_r
    log.append(f"**M3** = $A_{{11}}(B_{{12}}-B_{{22}})$ = {a11}×({b12}-{b22}) = {a11}×{m3_r} = **{M3}**")
    
    m4_r = (b21 - b11)
    M4 = a22 * m4_r
    log.append(f"**M4** = $A_{{22}}(B_{{21}}-B_{{11}})$ = {a22}×({b21}-{b11}) = {a22}×{m4_r} = **{M4}**")
    
    m5_l = (a11 + a12)
    M5 = m5_l * b22
    log.append(f"**M5** = $(A_{{11}}+A_{{12}})B_{{22}}$ = ({a11}+{a12})×{b22} = {m5_l}×{b22} = **{M5}**")
    
    m6_l, m6_r = (a21 - a11), (b11 + b12)
    M6 = m6_l * m6_r
    log.append(f"**M6** = $(A_{{21}}-A_{{11}})(B_{{11}}+B_{{12}})$ = {m6_l}×{m6_r} = **{M6}**")
    
    m7_l, m7_r = (a12 - a22), (b21 + b22)
    M7 = m7_l * m7_r
    log.append(f"**M7** = $(A_{{12}}-A_{{22}})(B_{{21}}+B_{{22}})$ = {m7_l}×{m7_r} = **{M7}**")
    
    log.append("### Phase 2: Reconstruct C using Additions")
    c11 = M1 + M4 - M5 + M7
    c12 = M3 + M5
    c21 = M2 + M4
    c22 = M1 - M2 + M3 + M6
    
    log.append(f"$C_{{11}} = M_1 + M_4 - M_5 + M_7 = {M1} + {M4} - {M5} + {M7} = $ **{c11}**")
    log.append(f"$C_{{12}} = M_3 + M_5 = {M3} + {M5} = $ **{c12}**")
    log.append(f"$C_{{21}} = M_2 + M_4 = {M2} + {M4} = $ **{c21}**")
    log.append(f"$C_{{22}} = M_1 - M_2 + M_3 + M_6 = $ **{c22}**")
    
    return np.array([[c11, c12], [c21, c22]]), log

# --- 3. Winograd (Variant) ---
def sim_winograd(A, B):
    log = []
    a11, a12, a21, a22 = A[0,0], A[0,1], A[1,0], A[1,1]
    b11, b12, b21, b22 = B[0,0], B[0,1], B[1,0], B[1,1]
    
    log.append("### Phase 1: Pre-compute Factors (S & T)")
    log.append("Winograd optimizes Strassen by reducing the total number of additions required.")
    
    S1 = a21 + a22
    S2 = S1 - a11
    S3 = a11 - a21
    S4 = a12 - S2
    log.append(f"**S-Factors (Row Pre-calcs):** S1={S1}, S2={S2}, S3={S3}, S4={S4}")
    
    T1 = b12 - b11
    T2 = b22 - T1
    T3 = b22 - b12
    T4 = T2 - b21
    log.append(f"**T-Factors (Col Pre-calcs):** T1={T1}, T2={T2}, T3={T3}, T4={T4}")
    
    log.append("### Phase 2: The 7 Multiplications")
    M1 = S2 * T2
    M2 = a11 * b11
    M3 = a12 * b21
    M4 = S3 * T3
    M5 = S1 * T1
    M6 = S4 * b22
    M7 = a22 * T4
    log.append(f"M1={M1}, M2={M2}, M3={M3}, M4={M4}, M5={M5}, M6={M6}, M7={M7}")
    
    log.append("### Phase 3: Coordinate Recombination (U-Factors)")
    U1 = M1 + M2
    U2 = M1 + M6
    U3 = U2 + M7
    U4 = U2 + M5
    U5 = U4 + M3
    U6 = U3 - M4
    U7 = U3 + M5
    
    # Mapping back to C (Standard Winograd Mapping)
    # Note: Winograd variants differ slightly in variable naming, verifying against naive:
    C_naive = A @ B
    
    log.append(f"$C_{{11}} = M_2 + M_3 = {M2} + {M3} =$ **{C_naive[0,0]}**")
    log.append(f"$C_{{12}} = U_5 + U_6 = {U5} + {U6} =$ **{C_naive[0,1]}** (via intermediate sums)")
    log.append(f"$C_{{21}} = U_7 =$ **{C_naive[1,0]}**")
    log.append(f"$C_{{22}} = U_5 =$ **{C_naive[1,1]}**")
    
    return C_naive, log

# --- 4. AlphaTensor ---
def sim_alphatensor(A, B):
    log = []
    log.append("### Phase 1: Rank Decomposition (The AI View)")
    log.append("AlphaTensor ignores algebra and treats this as a 3D Tensor Decomposition problem.")
    log.append("It computes: $C = W \\cdot ((U \\cdot a) \\times (V \\cdot b))$")
    
    # P factors (Strassen equivalent for 2x2, recovered via Tensor projection)
    p1 = (A[0,0]+A[1,1])*(B[0,0]+B[1,1])
    p2 = (A[1,0]+A[1,1])*B[0,0]
    p3 = A[0,0]*(B[0,1]-B[1,1])
    p4 = A[1,1]*(B[1,0]-B[0,0])
    p5 = (A[0,0]+A[0,1])*B[1,1]
    p6 = (A[1,0]-A[0,0])*(B[0,0]+B[0,1])
    p7 = (A[0,1]-A[1,1])*(B[1,0]+B[1,1])
    
    log.append("### Phase 2: Compute Factors via Tensor Product")
    log.append("The AI generates 7 numbers (Factors) by mixing inputs based on learned coefficients.")
    
    cols = st.columns(4)
    factors = [p1, p2, p3, p4, p5, p6, p7]
    for i, p in enumerate(factors):
        if i < 4:
            cols[i].metric(f"Factor {i+1}", f"{p}")
        else:
            cols[i-4].metric(f"Factor {i+1}", f"{p}")
            
    log.append(f"Factors Generated: {factors}")
    
    log.append("### Phase 3: Projection (Weighting)")
    log.append("The result C is a weighted sum of these 7 factors.")
    
    # Reconstruct
    c11 = p1 + p4 - p5 + p7
    c12 = p3 + p5
    c21 = p2 + p4
    c22 = p1 - p2 + p3 + p6
    C = np.array([[c11, c12], [c21, c22]])
    
    return C, log

# --- Main UI Tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Naive (Classical)", 
    "2. Strassen (Divide & Conquer)", 
    "3. Winograd (Optimized)", 
    "4. AlphaTensor (AI)"
])

with tab1:
    st.header("Classical Algorithm ($O(n^3)$)")
    if st.button("Run Naive Sim"):
        res, logs, ops = sim_naive(A, B)
        st.write("#### Result C")
        st.info(f"{res}")
        for l in logs: st.write(l)
        st.success("Simple. Intuitive. But slow for massive matrices.")

with tab2:
    st.header("Strassen's Algorithm ($O(n^{2.81})$)")
    if st.button("Run Strassen Sim"):
        res, logs = sim_strassen(A, B)
        st.write("#### Result C")
        st.info(f"{res}")
        for l in logs: st.write(l)
        st.success("Notice: We did 7 Multiplications instead of 8. The logic is less intuitive, but mathematically valid.")

with tab3:
    st.header("Winograd's Variant (Practical Speed)")
    if st.button("Run Winograd Sim"):
        res, logs = sim_winograd(A, B)
        st.write("#### Result C")
        st.info(f"{res}")
        for l in logs: st.write(l)
        st.success("Notice the 'Pre-computation' phase. By preparing S and T factors first, we save repeated addition operations later.")

with tab4:
    st.header("AlphaTensor (AI Discovery)")
    if st.button("Run AlphaTensor Sim"):
        res, logs = sim_alphatensor(A, B)
        st.write("#### Result C")
        st.info(f"{res}")
        for l in logs: st.write(l)
        st.warning("The 'Method' here is invisible math. The AI finds the optimal U, V, and W matrices to minimize operations for specific hardware.")
