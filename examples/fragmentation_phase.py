"""The same state time can imply radically different horizon support."""

from p6tpt import gaussian_overlap_covariance_ratio, support_budget


def main() -> None:
    profiles = {
        "one_120_day_run": (120,),
        "six_20_day_runs": (20,) * 6,
        "twelve_10_day_runs": (10,) * 12,
    }
    horizons = (1, 5, 21, 63)
    print("profile,horizon,raw_windows,rho,effective_windows,supported_rank")
    for name, lengths in profiles.items():
        for horizon in horizons:
            dependence = gaussian_overlap_covariance_ratio(lengths, horizon)
            budget = support_budget(
                ambient_dimension=100,
                run_lengths=lengths,
                horizon=horizon,
                dependence_ratio=dependence.rho,
                alpha=0.50,
                spectral_rank=100,
            )
            print(
                f"{name},{horizon},{budget.raw_horizon_windows},"
                f"{dependence.rho:.6f},{budget.effective_horizon_windows:.3f},"
                f"{budget.supported_rank}"
            )


if __name__ == "__main__":
    main()

