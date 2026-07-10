/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1252
 * Dataset record id: teacher::codenet_2c89470666ba62c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_2c89470666ba62c5_simple_seed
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
int bubble_sort_encode(int *restrict num, int m) {
    int ret = 0;
    int scale = 1;
    for (int i = 0; i < m - 1; ++i) {
        for (int j = m - 1; j > i; --j) {
            int left = num[j - 1];
            int right = num[j];
            int swap = right < left;
            num[j - 1] = swap ? right : left;
            num[j] = swap ? left : right;
        }
        ret += num[i] * scale;
        scale *= 10;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bubble_sort_encode(int *restrict num, int m)
{
    int ret = 0;
    int scale = 1;

    for (int i = 0; i < m - 1; ++i) {
        int min_idx = i;
        int min_val = num[i];

        for (int j = i + 1; j < m;) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(m - j));
            vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(num + j), vl);

            vint32m1_t v_init = __riscv_vmv_v_x_i32m1(min_val, vl);
            vint32m1_t v_red = __riscv_vredmin_vs_i32m4_i32m1(v, v_init, vl);
            int32_t chunk_min = __riscv_vmv_x_s_i32m1_i32(v_red);

            if (chunk_min < min_val) {
                min_val = (int)chunk_min;
                vint32m4_t vmin_b = __riscv_vmv_v_x_i32m4(chunk_min, vl);
                vbool8_t meq = __riscv_vmseq_vv_i32m4_b8(v, vmin_b, vl);
                long idx = __riscv_vfirst_m_b8(meq, vl);
                min_idx = j + (int)idx;
            }

            j += (int)vl;
        }

        if (min_idx != i) {
            int t = num[i];
            num[i] = min_val;
            num[min_idx] = t;
        }

        ret += num[i] * scale;
        scale *= 10;
    }

    return ret;
}
