/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0967
 * Dataset record id: teacher::codenet_1fdcbc772cb26999_simple_seed::grounded_direct_v1
 * sample_id: codenet_1fdcbc772cb26999_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void relax_dp_once(int n, int N, int *dp, int *dp1) {
    int p = n * (n + 1) * (n + 2) / 6;
    int use_dp1 = p & 1;
    for (int i = p; i < N; ++i) {
        int cand = dp[i - p] + 1;
        int old = dp[i];
        dp[i] = cand < old ? cand : old;
        int cand1 = dp1[i - p] + 1;
        int old1 = dp1[i];
        dp1[i] = (use_dp1 && cand1 < old1) ? cand1 : old1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_dp_once(int n, int N, int *dp, int *dp1)
{
    int p = n * (n + 1) * (n + 2) / 6;
    int use_dp1 = p & 1;

    if (p <= 0 || p >= N) return;

    int32_t *dp32 = (int32_t *)dp;
    int32_t *dp132 = (int32_t *)dp1;

    for (int base = p; base < N; base += p) {
        int block = N - base;
        if (block > p) block = p;

        for (int off = 0; off < block; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block - off));

            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(dp32 + (base - p + off)), vl);
            vint32m1_t vold = __riscv_vle32_v_i32m1((const int32_t *)(dp32 + (base + off)), vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
            vint32m1_t vnew = __riscv_vmin_vv_i32m1(vcand, vold, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp32 + (base + off)), vnew, vl);

            if (use_dp1) {
                vint32m1_t vprev1 = __riscv_vle32_v_i32m1((const int32_t *)(dp132 + (base - p + off)), vl);
                vint32m1_t vold1 = __riscv_vle32_v_i32m1((const int32_t *)(dp132 + (base + off)), vl);
                vint32m1_t vcand1 = __riscv_vadd_vx_i32m1(vprev1, 1, vl);
                vint32m1_t vnew1 = __riscv_vmin_vv_i32m1(vcand1, vold1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dp132 + (base + off)), vnew1, vl);
            }

            off += (int)vl;
        }
    }
}
