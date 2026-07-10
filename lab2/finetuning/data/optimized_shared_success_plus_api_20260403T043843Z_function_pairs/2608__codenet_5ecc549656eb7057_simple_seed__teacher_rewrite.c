/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2608
 * Dataset record id: teacher::codenet_5ecc549656eb7057_simple_seed::grounded_direct_v1
 * sample_id: codenet_5ecc549656eb7057_simple_seed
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
int simple_seed(const int *restrict a, int w) {
    int res = 0;
    for (int j = 0; j < w; ++j) {
        int k = 0;
        while (j + k < w && a[j + k] == a[j]) {
            ++k;
        }
        res += (k >= 3) ? (k * a[j]) : 0;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict a, int w)
{
    if (w <= 0) return 0;

    int res = 0;
    int j = 0;
    while (j < w) {
        const int32_t aj = (int32_t)a[j];
        int run = 0;

        int idx = j;
        while (idx < w) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(w - idx));
            const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + idx), vl);
            const vbool32_t mneq = __riscv_vmsne_vx_i32m1_b32(v, aj, vl);
            const long first_mismatch = __riscv_vfirst_m_b32(mneq, vl);
            if (first_mismatch < 0) {
                idx += (int)vl;
                run += (int)vl;
            } else {
                idx += (int)first_mismatch;
                run += (int)first_mismatch;
                break;
            }
        }

        if (run >= 3) {
            const long long L = (long long)run;
            const long long tri = (L * (L + 1)) / 2 - 3;
            res += (int)(tri * (long long)aj);
        }

        j += run;
    }

    return res;
}
