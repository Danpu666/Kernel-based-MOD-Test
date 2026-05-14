import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
import os

from DGP import dgpK6_unb
from test_wrappers_mmd import (
    test_MMD_median, test_mmd_split, test_mmd_fuse
)


def run_single_test(sets, n, p, ratio, param, null_type, kernel="gaussian"):
    np.random.seed(sets)
    X, Y = dgpK6_unb(n, p, ratio, param, null_type)
    results = {
        'mmd_median': test_MMD_median(X, Y, sets, kernel),
        'mmd_split': test_mmd_split(X, Y, sets, kernel),
        'mmd_fuse': test_mmd_fuse(X, Y, sets, kernel=kernel),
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
                                  "mmd_median", "mmd_split", "mmd_fuse"])
    
    print("Starting experiment (mmd_simu3: varying sample size)...")
    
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
                    power_dict["mmd_median"], power_dict["mmd_split"], power_dict["mmd_fuse"],
                ]

                results_df = pd.DataFrame(results)
                results_df.to_csv(
                    f"{output_dir}/results_simu3_{n}_{ps[0]}_{param}_{null_type}_{0.5}_{kernel}(mmd).csv",
                    index=False,
                )
    
    merge.to_csv(f"{output_dir}/merge_power_simu3(mmd).csv", index=False)
    print(f"\nResults saved to {output_dir}/merge_power_simu3(mmd).csv")
