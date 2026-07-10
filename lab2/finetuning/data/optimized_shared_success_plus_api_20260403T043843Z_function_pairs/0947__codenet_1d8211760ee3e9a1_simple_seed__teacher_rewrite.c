/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0947
 * Dataset record id: teacher::codenet_1d8211760ee3e9a1_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d8211760ee3e9a1_simple_seed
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
void CheckList(int *tf, int n) {
    for (int i = 2; i <= n; ++i) {
        int mark = (tf[i] == 0);
        for (int j = i * 2; j <= n; j += i) {
            tf[j] = tf[j] | mark;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void CheckList(int *tf, int n)
{
    int32_t *dst = (int32_t *)tf;
    for (int i = 2; i <= n; ++i) {
        if (dst[i] != 0) {
            continue;
        }

        int j = i + i;
        if (j > n) {
            continue;
        }

        ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
        for (; j <= n; ) {
            size_t remaining = ((size_t)(n - j) / (size_t)i) + 1;
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vlse32_v_i32m1(dst + j, stride, vl);
            vint32m1_t vor = __riscv_vor_vx_i32m1(v, 1, vl);
            __riscv_vsse32_v_i32m1(dst + j, stride, vor, vl);
            j += (int)(vl * (size_t)i);
        }
    }
}
