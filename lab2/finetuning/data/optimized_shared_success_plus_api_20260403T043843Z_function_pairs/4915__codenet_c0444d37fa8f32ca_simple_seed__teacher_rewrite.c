/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4915
 * Dataset record id: teacher::codenet_c0444d37fa8f32ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_c0444d37fa8f32ca_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int shift_down_if_zero_at_row(int i, int (*restrict m)[5]) {
    int updated = 0;

    if (i > 0) {
        for (int j = 0; j < 5; ++j) {
            if (m[i][j] == 0 && m[i - 1][j] != 0) {
                updated = 1;
                for (int k = i; k > 0; --k) {
                    m[k][j] = m[k - 1][j];
                }
                m[0][j] = 0;
            }
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shift_down_if_zero_at_row(int i, int (*restrict m)[5])
{
    if (i <= 0) {
        return 0;
    }

    int updated = 0;
    const ptrdiff_t stride_bytes = (ptrdiff_t)sizeof(m[0]);

    for (int j = 0; j < 5; ++j) {
        if (m[i][j] != 0 || m[i - 1][j] == 0) {
            continue;
        }
        updated = 1;

        int k = i;
        while (k > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)k);
            int dest_base = k - (int)vl + 1;
            int src_base = dest_base - 1;

            const int *srcp = &m[src_base][j];
            int *dstp = &m[dest_base][j];

            vint32m1_t v = __riscv_vlse32_v_i32m1(srcp, stride_bytes, vl);
            __riscv_vsse32_v_i32m1(dstp, stride_bytes, v, vl);
            k -= (int)vl;
        }
        m[0][j] = 0;
    }

    return updated;
}
