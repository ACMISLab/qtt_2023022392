/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5981
 * Dataset record id: teacher::codenet_0fd884dea487daf4_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0fd884dea487daf4_simple_seed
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
int max_pair_value_with_sum(const int *x, const int *y, int s) {
    int i = 1, j = s - 1, max = 0;
    for (; i <= j; ++i) {
        while (i <= j && *(x + i) + *(x + j) > s) {
            --j;
        }
        if (i <= j && *(x + i) + *(x + j) == s) {
            int tmp = *(y + i) + *(y + j);
            if (tmp > max) {
                max = tmp;
            }
        }
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_pair_value_with_sum(const int *x, const int *y, int s)
{
    int i = 1;
    int j = s - 1;
    int max = 0;

    for (; i <= j; ++i) {
        int xi = x[i];

        while (i <= j && xi + x[j] > s) {
            size_t remaining = (size_t)(j - i + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            ptrdiff_t stride = -(ptrdiff_t)sizeof(int32_t);
            vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(x + j), stride, vl);
            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vx, (int32_t)xi, vl);
            vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vsum, (int32_t)s, vl);

            long off = __riscv_vfirst_m_b32(m_le, vl);
            if (off >= 0) {
                j -= (int)off;
                break;
            }
            j -= (int)vl;
        }

        if (i <= j && xi + x[j] == s) {
            int tmp = y[i] + y[j];
            if (tmp > max) {
                max = tmp;
            }
        }
    }

    return max;
}
