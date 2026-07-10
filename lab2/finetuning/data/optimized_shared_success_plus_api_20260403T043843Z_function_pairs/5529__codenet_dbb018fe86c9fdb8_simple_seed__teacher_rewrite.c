/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5529
 * Dataset record id: teacher::codenet_dbb018fe86c9fdb8_simple_seed::grounded_direct_v1
 * sample_id: codenet_dbb018fe86c9fdb8_simple_seed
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
int erase(int h, const int *restrict len5, int *restrict c, int ld) {
    int ct = 1;
    int n = 0;
    int old_n = 0;
    int max_ct = 1;
    int i2 = 0;
    int n2 = 0;

    for (int i = 0; i < 5; ++i) {
        old_n = n;
        n = (len5[i] > h) ? c[i * ld + h] : 0;
        ct = (old_n == n) ? (ct + 1) : 1;

        int better = (ct > max_ct);
        max_ct = better ? ct : max_ct;
        i2 = better ? i : i2;
        n2 = better ? n : n2;
    }

    if (max_ct >= 3 && n2 != 0) {
        for (int i = i2 - max_ct + 1; i <= i2; ++i) {
            c[i * ld + h] = 0;
        }
        return 1;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int erase(int h, const int *restrict len5, int *restrict c, int ld)
{
    int ct = 1;
    int n = 0;
    int old_n = 0;
    int max_ct = 1;
    int i2 = 0;
    int n2 = 0;

    int nvals[5];
    for (int i = 0; i < 5; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(nvals + i), vz, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)ld * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < 5; ) {
        if (len5[i] <= h) {
            i += 1;
            continue;
        }

        int j = i + 1;
        while (j < 5 && len5[j] > h) {
            j += 1;
        }

        int seg_len = j - i;
        for (int k = 0; k < seg_len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(seg_len - k));
            const int32_t *base = (const int32_t *)(c + (i + k) * ld + h);
            vint32m1_t vc = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            __riscv_vse32_v_i32m1((int32_t *)(nvals + i + k), vc, vl);
            k += (int)vl;
        }

        i = j;
    }

    for (int i = 0; i < 5; ++i) {
        old_n = n;
        n = nvals[i];
        ct = (old_n == n) ? (ct + 1) : 1;

        int better = (ct > max_ct);
        max_ct = better ? ct : max_ct;
        i2 = better ? i : i2;
        n2 = better ? n : n2;
    }

    if (max_ct >= 3 && n2 != 0) {
        int start = i2 - max_ct + 1;
        for (int i = start; i <= i2; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i2 - i + 1));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(c + i * ld + h), byte_stride, vz, vl);
            i += (int)vl;
        }
        return 1;
    }

    return 0;
}
