import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
import os

from DGP import dgpK6_unb
from test_wrappers_mod import (
    test_MODboot, test_MOD_fuse_raw
)


def run_single_test(sets, n, p, ratio, param, null_type, kernel="gaussian"):
    np.random.seed(sets)
    X, Y = dgpK6_unb(n, p, ratio, param, null_type)
    results = {
        'modboot': test_MODboot(X, Y, sets, kernel),
        'mod_fuse_raw': test_MOD_fuse_raw(X, Y, sets, kernel=kernel),
    }
    return results


def compute_power(results_list):
    df = pd.DataFrame(results_list)
    df_numeric = df.replace('na', np.nan, inplace=False)
    power_dict = df_numeric.mean().to_dict()
    return power_dict




if __name__ == "__main__":
    kernels = ["gaussian"]

    output_dir = "case3"
    os.makedirs(output_dir, exist_ok=True)
    
    ns = [100, 150, 200, 250, 300]
    ps = [10]
    thetas = [0,0.35,0.35,0.25,3]
    types = ["mean", "mean", "cov", "loc", "dstr"]
    ratio = 0.5
    n_repeats = 200
    
    merge = pd.DataFrame(columns=["kernel", "n", "p", "param", "null_type", "ratio",
                                  "modboot", "mod_fuse_raw"])
    
    print("Starting experiment (simu3: varying sample size)...")
    
    for kernel in kernels:
        for k, null_type in enumerate(types):
            param = thetas[k]
            
            for i, n in enumerate(ns):
                print(f"Running: kernel={kernel}, n={n}, p={ps[0]}, type={null_type}")

                with Pool(processes=min(int(cpu_count() * 0.7), 60)) as pool:
                    results = pool.starmap(
                        run_single_test,
                        [
                            (sets, n, ps[0], 0.5, param, null_type, kernel)
                            for sets in range(1, n_repeats + 1)
                        ],
                    )

                power_dict = compute_power(results)

                merge.loc[len(merge)] = [
                    kernel,
                    n, ps[0], param, null_type, 0.5,
                    power_dict["modboot"], power_dict["mod_fuse_raw"],
                ]

                results_df = pd.DataFrame(results)
                results_df.to_csv(
                    f"{output_dir}/results_simu3_{n}_{ps[0]}_{param}_{null_type}_{0.5}_{kernel}(mod).csv",
                    index=False,
                )
    
    merge.to_csv(f"{output_dir}/merge_power_simu3(mod).csv", index=False)
    print(f"\nResults saved to {output_dir}/merge_power_simu3(mod).csv")