import numpy as np
import matplotlib.pyplot as plt
import time
import argparse


# random tie-breaking
def random_maxval(values: np.ndarray, rng: np.random.Generator) -> int:
    max_val = np.max(values)
    candidates = np.flatnonzero(values == max_val)
    return int(rng.choice(candidates))


# MPE calculation theta_MPE = (r + alpha) / (n + alpha + beta)
def mpe_calculation(r: np.ndarray, n: np.ndarray, alpha: float = 1.0, beta: float = 1.0) -> np.ndarray:
    return (r + alpha) / (n + alpha + beta)


# Algorithms
def algorithm_random(r: np.ndarray, n: np.ndarray, K: int, rng: np.random.Generator, alpha: float = 1.0, beta: float = 1.0) -> int:
    return int(rng.integers(0, K))


def algorithm_greedy(r: np.ndarray, n: np.ndarray, K: int, rng: np.random.Generator, alpha: float = 1.0, beta: float = 1.0) -> int:
    mpe = mpe_calculation(r, n, alpha=alpha, beta=beta)
    return random_maxval(mpe, rng)


def algorithm_thompson(r: np.ndarray, n: np.ndarray, K: int, rng: np.random.Generator, alpha: float = 1.0, beta: float = 1.0) -> int:
    # Sample theta_k ~ Beta(r_k + alpha, (n_k - r_k) + beta) for each arm,
    a = r + alpha
    b = (n - r) + beta
    samples = rng.beta(a, b)
    return random_maxval(samples, rng)


# Simulation
def run_algorithm(
    theta_true: np.ndarray,
    N: int,
    M: int,
    policy_fn,
    rng: np.random.Generator,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    K = len(theta_true)
    n_hist = np.zeros((M, N, K), dtype=np.int32)
    r_hist = np.zeros((M, N, K), dtype=np.int32)

    for m in range(M):
        n = np.zeros(K, dtype=np.int32)
        r = np.zeros(K, dtype=np.int32)

        for i in range(N):
            arm = policy_fn(K=K, r=r, n=n, rng=rng, alpha=alpha, beta=beta)

            # pull arm -> Bernoulli reward
            y = 1 if rng.random() < theta_true[arm] else 0

            # update counts
            n[arm] += 1
            r[arm] += y

            # record AFTER trial i
            n_hist[m, i, :] = n
            r_hist[m, i, :] = r

    return n_hist, r_hist


# Evaluations
def evaluate_success_rate(
    theta_true: np.ndarray,
    n_hist: np.ndarray,
    r_hist: np.ndarray,
    rng: np.random.Generator,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> tuple[np.ndarray, int]:
    M, N, K = n_hist.shape

    # true best arm (tie-broken randomly just in case)
    k_star = random_maxval(theta_true, rng)

    success = np.zeros(N, dtype=np.float64)

    for i in range(N):
        correct = 0
        for m in range(M):
            mpe = mpe_calculation(r_hist[m, i, :], n_hist[m, i, :], alpha=alpha, beta=beta)
            k_hat = random_maxval(mpe, rng)
            if k_hat == k_star:
                correct += 1
        # average success rate over M trials at trial i
        success[i] = correct / M

    return success, k_star


# Main
def main():
    parser = argparse.ArgumentParser(description="Run bandit algorithms")
    parser.add_argument("--problem-set", type=int, default=0, help="Problem set index (default: 0)")
    args = parser.parse_args()
    # Parmas
    M = 500
    problem_set_index = args.problem_set  # change this index to try different problem setups
    # Problem setup
    problem_set = [
        {"theta_true": np.array([0.8, 0.7, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]), "N": 1000},
        {"theta_true": np.array([0.8, 0.78, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]), "N": 3000},
        {"theta_true": np.array([0.8, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75]), "N": 3000}
    ]

    theta_true = problem_set[problem_set_index]["theta_true"]
    N = problem_set[problem_set_index]["N"]
    K = theta_true.size

    print("Running problem set =", problem_set_index)
    print("N =", N, ", M =", M, ", K =", K)
    print("theta_true =", np.round(theta_true, 3))

    alpha = 1.0
    beta = 1.0

    # Fixed random seed for debugging
    # rng = np.random.default_rng(12345)
    rng = np.random.default_rng()

    # Experiments all algorithms for N x M trials
    algos = {
        "Random": algorithm_random,
        "Greedy": algorithm_greedy,
        "Thompson": algorithm_thompson,
    }

    results = {}
    for name, policy in algos.items():
        print("Running algorithm:", name)
        t0 = time.perf_counter()
        n_hist, r_hist = run_algorithm(
            theta_true=theta_true,
            N=N,
            M=M,
            policy_fn=policy,
            rng=rng,
            alpha=alpha,
            beta=beta,
        )
        t1 = time.perf_counter()
        print(f"{name} simulation time: {t1 - t0:.3f} s")
        
        results[name] = (n_hist, r_hist)
        
    # Evaluations
    print("Evaluating algorithms...")
    success_curves = {}
    k_star_ref = None
    for name, (n_hist, r_hist) in results.items():
        success, k_star = evaluate_success_rate(
            theta_true=theta_true,
            n_hist=n_hist,
            r_hist=r_hist,
            rng=rng,
            alpha=alpha,
            beta=beta,
        )
        success_curves[name] = success
        k_star_ref = k_star  # same across algos

    print("best arm index k* =", k_star_ref)

    # Plot
    x = np.arange(1, N + 1)

    plt.figure()
    for name, curve in success_curves.items():
        plt.plot(x, curve, label=name)

    plt.ylim(0.0, 1.0)
    plt.xlim(1, N)
    plt.xlabel("Trial i")
    plt.ylabel("Average success rate")
    plt.title(f"Problem set={problem_set_index+1},K={K}, N={N}, M={M}")
    plt.legend()
    plt.savefig(f"output/Q7_part{problem_set_index+1}_success_rate.png", dpi=300)
    plt.grid(True, alpha=0.3)
    plt.show()


if __name__ == "__main__":
    main()
