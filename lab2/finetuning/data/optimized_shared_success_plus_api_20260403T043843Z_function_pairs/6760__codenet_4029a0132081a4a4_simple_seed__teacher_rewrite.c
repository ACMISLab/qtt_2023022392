/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6760
 * Dataset record id: teacher::codenet_4029a0132081a4a4_simple_seed::grounded_direct_v1
 * sample_id: codenet_4029a0132081a4a4_simple_seed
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
void split(int A, int L, int *restrict t) {
    for (int i = 0; i < 6; ++i) {
        t[i] = 0;
    }
    for (int i = L - 1; i >= 0; --i) {
        t[i] = A % 10;
        A /= 10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split(int A, int L, int *restrict t)
{
    for (int i = 0; i < 6; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(6 - i));
        __riscv_vse32_v_i32m1((int32_t *)(t + i),
                              __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    if (L <= 0) return;

    static const int32_t pow10[10] = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000,
        1000000000
    };

    int prefix = (L > 10) ? (L - 10) : 0;
    for (int i = 0; i < prefix; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(prefix - i));
        __riscv_vse32_v_i32m1((int32_t *)(t + i),
                              __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    for (int i = prefix; i < L; ) {
        size_t remaining = (size_t)(L - i);
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        int exp0 = L - 1 - i;

        vint32m1_t vpow = __riscv_vlse32_v_i32m1(&pow10[exp0], -4, vl);
        vint32m1_t vA = __riscv_vmv_v_x_i32m1((int32_t)A, vl);
        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vA, vpow, vl);
        vint32m1_t vdig = __riscv_vrem_vx_i32m1(vq, 10, vl);
        __riscv_vse32_v_i32m1((int32_t *)(t + i), vdig, vl);
        i += (int)vl;
    }
}
