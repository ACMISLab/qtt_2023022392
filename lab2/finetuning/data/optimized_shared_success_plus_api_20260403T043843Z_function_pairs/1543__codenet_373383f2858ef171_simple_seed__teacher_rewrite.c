/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1543
 * Dataset record id: teacher::codenet_373383f2858ef171_simple_seed::grounded_direct_v1
 * sample_id: codenet_373383f2858ef171_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int prepare_tetra_dp(int max_n, int inf, int *restrict dp, int *restrict dp_odd) {
    int nth = 1;
    int tetra = 0;

    for (int i = 1; i <= max_n; ++i) {
        dp[i] = inf;
        dp_odd[i] = inf;
    }

    while (tetra <= max_n) {
        tetra = (nth * (nth + 1) * (nth + 2)) / 6;
        ++nth;
    }

    return tetra;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prepare_tetra_dp(int max_n, int inf, int *restrict dp, int *restrict dp_odd) {
    int nth = 1;
    int tetra = 0;

    int i = 1;
    while (i <= max_n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(max_n - i + 1));
        vint32m4_t vinf = __riscv_vmv_v_x_i32m4((int32_t)inf, vl);
        __riscv_vse32_v_i32m4((int32_t *)(dp + i), vinf, vl);
        __riscv_vse32_v_i32m4((int32_t *)(dp_odd + i), vinf, vl);
        i += (int)vl;
    }

    while (tetra <= max_n) {
        tetra = (nth * (nth + 1) * (nth + 2)) / 6;
        ++nth;
    }

    return tetra;
}
