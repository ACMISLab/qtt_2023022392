/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0709
 * Dataset record id: teacher::codenet_0aa5b8c5f6c3d8e6_simple_seed::grounded_direct_v1
 * sample_id: codenet_0aa5b8c5f6c3d8e6_simple_seed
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
void simple_seed(int n, int *restrict m1, int *restrict m2) {
    if (n <= 0) return;

    for (int i = 0; i < n; ++i) {
        m1[i] = n;
        m2[i] = n;
    }

    m1[0] = 0;
    m2[0] = 0;

    for (int i = 1; i < n; ++i) {
        for (int j = 0;; ++j) {
            int vol = (j * (j + 1) * (j + 2)) / 6;
            if (i < vol) break;

            int cand1 = m1[i - vol] + 1;
            m1[i] = cand1 < m1[i] ? cand1 : m1[i];

            if ((vol & 1) != 0) {
                int cand2 = m2[i - vol] + 1;
                m2[i] = cand2 < m2[i] ? cand2 : m2[i];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int n, int *restrict m1, int *restrict m2)
{
    if (n <= 0) return;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vn = __riscv_vmv_v_x_i32m8(n, vl);
        __riscv_vse32_v_i32m8(m1 + i, vn, vl);
        __riscv_vse32_v_i32m8(m2 + i, vn, vl);
        i += (int)vl;
    }

    m1[0] = 0;
    m2[0] = 0;

    for (int i = 1; i < n; ++i) {
        int best1 = m1[i];
        int best2 = m2[i];

        for (int j = 0;; ++j) {
            long long jj = (long long)j;
            long long vol_ll = (jj * (jj + 1) * (jj + 2)) / 6;
            int vol = (int)vol_ll;
            if (i < vol) break;

            int cand1 = m1[i - vol] + 1;
            if (cand1 < best1) best1 = cand1;

            if ((vol & 1) != 0) {
                int cand2 = m2[i - vol] + 1;
                if (cand2 < best2) best2 = cand2;
            }
        }

        m1[i] = best1;
        m2[i] = best2;
    }
}
