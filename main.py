import streamlit as st
import numpy as np
import pandas as pd
from scipy.integrate import odeint
import matplotlib.pyplot as plt


# --- MATHEMATICAL MODEL ---
def sir_model(y, t, N, beta, gamma):
    S, I, R = y
    # Change in Susceptible
    dsdt = -beta * S * I / N
    # Change in Infectious
    didt = beta * S * I / N - gamma * I
    # Change in Recovered
    drdt = gamma * I
    return dsdt, didt, drdt


# --- STREAMLIT UI ---
def main():
    st.set_page_config(page_title="Epidemic Simulator (SIR)", layout="wide")
    st.title("SIR Model: Epidemic Simulation")

    # Sidebar for parameters
    st.sidebar.header("Simulation Parameters")
    total_pop = st.sidebar.number_input("Total Population (N)", value=10000, step=1000)
    i0 = st.sidebar.number_input("Initial Infected (I0)", value=1, step=1)
    r0_val = st.sidebar.slider("Basic Reproduction Number (R0)", 0.5, 15.0, 3.0)
    recovery_days = st.sidebar.slider("Recovery Period (Days)", 1, 30, 14)
    days = st.sidebar.slider("Simulation Duration (Days)", 30, 365, 160)

    # Calculating beta and gamma based on input
    # R0 = beta / gamma -> beta = R0 * gamma
    gamma = 1.0 / recovery_days
    beta = r0_val * gamma

    # Initial conditions: S0, I0, R0
    s0 = total_pop - i0
    initial_conditions = (s0, i0, 0.0)

    # Time vector
    t = np.linspace(0, days, days)

    # Solve the ODE system
    solution = odeint(sir_model, initial_conditions, t, args=(total_pop, beta, gamma))
    S, I, R = solution.T

    # Prepare data for plotting
    df = pd.DataFrame({
        "Day": t,
        "Susceptible": S,
        "Infected": I,
        "Recovered": R
    })

    # Display metrics
    c1, c2, c3 = st.columns(3)
    c1.metric("Max Infected", int(np.max(I)))
    c2.metric("Day of Peak", int(t[np.argmax(I)]))
    c3.metric("Final Recovered", int(R[-1]))

    # Plotting
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, S, 'b', alpha=0.7, lw=2, label='Susceptible')
    ax.plot(t, I, 'r', alpha=0.7, lw=2, label='Infected')
    ax.plot(t, R, 'g', alpha=0.7, lw=2, label='Recovered')
    ax.set_xlabel('Days')
    ax.set_ylabel('Population')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)

    st.pyplot(fig)

    # Show data table
    if st.checkbox("Show raw data"):
        st.write(df)


if __name__ == "__main__":
    main()