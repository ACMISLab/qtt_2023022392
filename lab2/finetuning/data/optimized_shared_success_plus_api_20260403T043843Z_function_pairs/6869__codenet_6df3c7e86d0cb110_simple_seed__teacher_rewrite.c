/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6869
 * Dataset record id: teacher::codenet_6df3c7e86d0cb110_simple_seed::grounded_direct_v1
 * sample_id: codenet_6df3c7e86d0cb110_simple_seed
 * split: val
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
void relax_tetrahedral_step(const int *dp_in, int *dp_out, int n, int m) {
    for (int j = 0; j < n; ++j) {
        int best = dp_in[j];
        if (j >= m && dp_in[j - m] + 1 < best) {
            best = dp_in[j - m] + 1;
        }
        dp_out[j] = best;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_tetrahedral_step(const int *dp_in, int *dp_out, int n, int m)
{
    if (n <= 0) return;

    if (m < 0) {
        for (int j = 0; j < n; ++j) {
            int best = dp_in[j];
            if (j >= m && dp_in[j - m] + 1 < best) best = dp_in[j - m] + 1;
            dp_out[j] = best;
        }
        return;
    }

    if (dp_in == dp_out || (dp_out < dp_in + n && dp_in < dp_out + n)) {
        for (int j = 0; j < n; ++j) {
            int best = dp_in[j];
            if (j >= m && dp_in[j - m] + 1 < best) best = dp_in[j - m] + 1;
            dp_out[j] = best;
        }
        return;
    }

    if (m == 0 || m >= n) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(dp_in + i, vl);
            __riscv_vse32_v_i32m1(dp_out + i, v, vl);
            i += (int)vl;
        }
        return;
    }

    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(dp_in + i, vl);
        __riscv_vse32_v_i32m1(dp_out + i, v, vl);
        i += (int)vl;
    }

    for (int i = m; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vcur = __riscv_vle32_v_i32m1(dp_in + i, vl);
        vint32m1_t vprev = __riscv_vle32_v_i32m1(dp_in + (i - m), vl);
        vint32m1_t vprev1 = __riscv_vadd_vx_i32m1(vprev, 1, vl);
        vint32m1_t vbest = __riscv_vmin_vv_i32m1(vcur, vprev1, vl);
        __riscv_vse32_v_i32m1(dp_out + i, vbest, vl);
        i += (int)vl;
    }
}
