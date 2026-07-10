/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1149
 * Dataset record id: teacher::codenet_28b443c921212929_simple_seed::grounded_direct_v1
 * sample_id: codenet_28b443c921212929_simple_seed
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
void relax_min_step(int c, int step, const long long *prev, long long *dp, long long inf) {
    int i = 0;
    while (i + step <= c) {
        long long base = prev[i];
        long long cand = base < inf ? base + 1 : inf;
        int idx = i + step;
        dp[idx] = cand < dp[idx] ? cand : dp[idx];
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_min_step(int c, int step, const long long *prev, long long *dp, long long inf)
{
    int i = 0;
    if (step < 0) {
        while (i + step <= c) {
            long long base = prev[i];
            long long cand = base < inf ? base + 1 : inf;
            int idx = i + step;
            dp[idx] = cand < dp[idx] ? cand : dp[idx];
            ++i;
        }
        return;
    }

    if (step > c) {
        return;
    }

    const int n = c - step + 1;
    const long long *p = prev;
    long long *d = dp + step;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t vbase = __riscv_vle64_v_i64m1((const int64_t *)(p + i), vl);
        vint64m1_t vdp = __riscv_vle64_v_i64m1((const int64_t *)(d + i), vl);

        vbool64_t m = __riscv_vmslt_vx_i64m1_b64(vbase, (int64_t)inf, vl);
        vint64m1_t vplus1 = __riscv_vadd_vx_i64m1(vbase, (int64_t)1, vl);
        vint64m1_t vinf = __riscv_vmv_v_x_i64m1((int64_t)inf, vl);
        vint64m1_t vcand = __riscv_vmerge_vvm_i64m1(vinf, vplus1, m, vl);

        vint64m1_t vout = __riscv_vmin_vv_i64m1(vdp, vcand, vl);
        __riscv_vse64_v_i64m1((int64_t *)(d + i), vout, vl);

        i += (int)vl;
    }
}
