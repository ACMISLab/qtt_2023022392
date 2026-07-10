/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7142
 * Dataset record id: teacher::codenet_e776971e19f0f59a_simple_seed::grounded_direct_v1
 * sample_id: codenet_e776971e19f0f59a_simple_seed
 * split: val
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
void rotate_segment(int *dat, int *tmp, int n, int c, int p) {
    int i;
    int limit = c + p - 1;
    for (i = 0; i < n; ++i) {
        if (i < c) {
            tmp[i] = dat[i + p - 1];
        } else if (i < limit) {
            tmp[i] = dat[i - c];
        } else {
            tmp[i] = dat[i];
        }
    }
    for (i = 0; i < n; ++i) {
        dat[i] = tmp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_segment(int *dat, int *tmp, int n, int c, int p)
{
    if (n <= 0) return;

    int limit = c + p - 1;

    int endA = c;
    if (endA < 0) endA = 0;
    if (endA > n) endA = n;

    int endB = limit;
    if (endB < 0) endB = 0;
    if (endB > n) endB = n;
    if (endB < endA) endB = endA;

    int i = 0;
    int offA = p - 1;

    for (i = 0; i < endA; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(endA - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(dat + offA + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(tmp + i), v, vl);
        i += (int)vl;
    }

    for (i = endA; i < endB; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(endB - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(dat + (i - c)), vl);
        __riscv_vse32_v_i32m8((int32_t *)(tmp + i), v, vl);
        i += (int)vl;
    }

    for (i = endB; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(dat + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(tmp + i), v, vl);
        i += (int)vl;
    }

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(tmp + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(dat + i), v, vl);
        i += (int)vl;
    }
}
