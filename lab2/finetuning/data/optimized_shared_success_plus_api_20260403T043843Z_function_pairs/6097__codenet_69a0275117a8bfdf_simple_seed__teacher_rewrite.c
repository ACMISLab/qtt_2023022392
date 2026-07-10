/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6097
 * Dataset record id: teacher::codenet_69a0275117a8bfdf_simple_seed::whitelist_strict_v1
 * sample_id: codenet_69a0275117a8bfdf_simple_seed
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
int simple_seed(const int *a, int n, int m) {
    int sum = 0;
    for (int i = 0; i < m; i++) {
        int count = 0;
        for (int j = 0; j < n; j++) {
            if (a[j * m + i] == 1) {
                count++;
            }
        }
        sum += (count > n - count) ? count : (n - count);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *a, int n, int m)
{
    if (m <= 0) return 0;
    if (n <= 0) return 0;

    const long long row_stride = (long long)m;
    int sum = 0;

    for (int c = 0; c < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - c));

        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);
        const int *base = a + c;

        for (int r = 0; r < n; r++) {
            const int *row = base + (long long)r * row_stride;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row, vl);
            vbool32_t m_is_one = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vcount = __riscv_vadd_vx_i32m1_m(m_is_one, vcount, 1, vl);
        }

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vn, vcount, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcount, vother, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);
        sum += __riscv_vmv_x_s_i32m1_i32(vred);

        c += (int)vl;
    }

    return sum;
}
