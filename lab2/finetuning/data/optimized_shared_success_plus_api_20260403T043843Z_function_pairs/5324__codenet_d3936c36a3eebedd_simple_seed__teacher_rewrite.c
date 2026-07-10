/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5324
 * Dataset record id: teacher::codenet_d3936c36a3eebedd_simple_seed::grounded_direct_v1
 * sample_id: codenet_d3936c36a3eebedd_simple_seed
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
void strToArray(const char *restrict str, int str_len, int l, int *restrict num, int *restrict rnum) {
    int shift = l - str_len;
    for (int i = 0; i < l; ++i) {
        int si = i - shift;
        int v = (si >= 0) ? (str[si] - '0') : 0;
        num[i] = v;
        rnum[i] = v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void strToArray(const char *restrict str, int str_len, int l, int *restrict num, int *restrict rnum)
{
    if (l <= 0) {
        return;
    }

    int shift = l - str_len;
    int i = 0;

    if (shift > 0) {
        int lead = shift;
        if (lead > l) lead = l;
        while (i < lead) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lead - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)num + i, vz, vl);
            __riscv_vse32_v_i32m1((int32_t *)rnum + i, vz, vl);
            i += (int)vl;
        }
        if (i >= l) return;
    }

    const int8_t *sp = (const int8_t *)(str + (i - shift));
    while (i < l) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(l - i));
        vint8m1_t vb = __riscv_vle8_v_i8m1(sp, vl);
        vint16m2_t v16 = __riscv_vwadd_vx_i16m2(vb, 0, vl);
        vint32m4_t v32 = __riscv_vwadd_vx_i32m4(v16, 0, vl);
        v32 = __riscv_vsub_vx_i32m4(v32, (int32_t)'0', vl);

        __riscv_vse32_v_i32m4((int32_t *)num + i, v32, vl);
        __riscv_vse32_v_i32m4((int32_t *)rnum + i, v32, vl);

        sp += vl;
        i += (int)vl;
    }
}
