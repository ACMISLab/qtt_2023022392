/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5574
 * Dataset record id: teacher::codenet_def6c3ae9027f40f_simple_seed::grounded_direct_v1
 * sample_id: codenet_def6c3ae9027f40f_simple_seed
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
int delsl(int *restrict s) {
    int len = 0;
    int l = 0;
    int active = 1;

    for (int r = 1; r < 5; ++r) {
        int same = (s[l] == s[r]);
        int span = r - l + 1;
        int update = active && same && (span >= 3) && (span > len);
        len = update ? span : len;

        int stop = active && !same && (len >= 3);
        int move_l = active && !same && !stop;
        l = move_l ? r : l;
        active = stop ? 0 : active;
    }

    int ret = s[l] * len;
    for (int i = l; i < l + len; ++i) {
        s[i] = 0;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int delsl(int *restrict s)
{
    int len = 0;
    int l = 0;
    int active = 1;

    for (int r = 1; r < 5; ++r) {
        int same = (s[l] == s[r]);
        int span = r - l + 1;
        int update = active && same && (span >= 3) && (span > len);
        len = update ? span : len;

        int stop = active && !same && (len >= 3);
        int move_l = active && !same && !stop;
        l = move_l ? r : l;
        active = stop ? 0 : active;
    }

    int ret = s[l] * len;

    if (len) {
        int32_t *dst = (int32_t *)s + l;
        int remaining = len;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst, vz, vl);
            dst += vl;
            remaining -= (int)vl;
        }
    }

    return ret;
}
