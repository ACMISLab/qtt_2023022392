/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0613
 * Dataset record id: teacher::codenet_00a365bbcc12f851_simple_seed::grounded_direct_v1
 * sample_id: codenet_00a365bbcc12f851_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
long long count_simple_dp(const int *a, int n, long long result[][21]) {
    if (n < 2) return 0;
    result[1][a[1]] = 1;
    for (int i = 2; i < n; i++) {
        for (int j = 0; j <= 20; j++) {
            if (j + a[i] <= 20) result[i][j + a[i]] += result[i - 1][j];
            if (j - a[i] >= 0) result[i][j - a[i]] += result[i - 1][j];
        }
    }
    return result[n - 1][a[n]];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_simple_dp(const int *a, int n, long long result[][21])
{
    if (n < 2) return 0;

    result[1][a[1]] = 1;

    for (int i = 2; i < n; i++) {
        int ai = a[i];
        if (ai < 0 || ai > 20) continue;

        int64_t *cur = (int64_t *)(void *)&result[i][0];
        const int64_t *prev = (const int64_t *)(const void *)&result[i - 1][0];

        if (ai == 0) {
            size_t left = 21;
            int64_t *c = cur;
            const int64_t *p = prev;
            while (left) {
                size_t vl = __riscv_vsetvl_e64m4(left);
                vint64m4_t vp = __riscv_vle64_v_i64m4((const int64_t *)p, vl);
                vint64m4_t vaddp = __riscv_vadd_vv_i64m4(vp, vp, vl);
                vint64m4_t vc = __riscv_vle64_v_i64m4((const int64_t *)c, vl);
                vint64m4_t vout = __riscv_vadd_vv_i64m4(vc, vaddp, vl);
                __riscv_vse64_v_i64m4((int64_t *)c, vout, vl);
                c += vl;
                p += vl;
                left -= vl;
            }
            continue;
        }

        {
            size_t left = (size_t)ai;
            int64_t *c = cur;
            const int64_t *p = prev + ai;
            while (left) {
                size_t vl = __riscv_vsetvl_e64m4(left);
                vint64m4_t vshift = __riscv_vle64_v_i64m4((const int64_t *)p, vl);
                vint64m4_t vc = __riscv_vle64_v_i64m4((const int64_t *)c, vl);
                vint64m4_t vout = __riscv_vadd_vv_i64m4(vc, vshift, vl);
                __riscv_vse64_v_i64m4((int64_t *)c, vout, vl);
                c += vl;
                p += vl;
                left -= vl;
            }
        }

        {
            int mid_len = 21 - 2 * ai;
            if (mid_len > 0) {
                size_t left = (size_t)mid_len;
                int64_t *c = cur + ai;
                const int64_t *pl = prev;
                const int64_t *ph = prev + 2 * ai;
                while (left) {
                    size_t vl = __riscv_vsetvl_e64m4(left);
                    vint64m4_t vlhs = __riscv_vle64_v_i64m4((const int64_t *)pl, vl);
                    vint64m4_t vrhs = __riscv_vle64_v_i64m4((const int64_t *)ph, vl);
                    vint64m4_t vtmp = __riscv_vadd_vv_i64m4(vlhs, vrhs, vl);
                    vint64m4_t vc = __riscv_vle64_v_i64m4((const int64_t *)c, vl);
                    vint64m4_t vout = __riscv_vadd_vv_i64m4(vc, vtmp, vl);
                    __riscv_vse64_v_i64m4((int64_t *)c, vout, vl);
                    c += vl;
                    pl += vl;
                    ph += vl;
                    left -= vl;
                }
            }
        }

        {
            size_t left = (size_t)ai;
            int64_t *c = cur + (21 - ai);
            const int64_t *p = prev + (21 - 2 * ai);
            while (left) {
                size_t vl = __riscv_vsetvl_e64m4(left);
                vint64m4_t vshift = __riscv_vle64_v_i64m4((const int64_t *)p, vl);
                vint64m4_t vc = __riscv_vle64_v_i64m4((const int64_t *)c, vl);
                vint64m4_t vout = __riscv_vadd_vv_i64m4(vc, vshift, vl);
                __riscv_vse64_v_i64m4((int64_t *)c, vout, vl);
                c += vl;
                p += vl;
                left -= vl;
            }
        }
    }

    return result[n - 1][a[n]];
}
