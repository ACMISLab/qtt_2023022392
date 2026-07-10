/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6759
 * Dataset record id: teacher::codenet_3ff653889b7cf12c_simple_seed::grounded_direct_v1
 * sample_id: codenet_3ff653889b7cf12c_simple_seed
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
void Convert(int t, int *restrict d, int L) {
    for (int i = 0; i < L; ++i) {
        d[i] = t % 10;
        t /= 10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Convert(int t, int *restrict d, int L)
{
    if (L <= 0) return;

    static const int32_t pow10[10] = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000,
        1000000000
    };

    int upto = (L < 10) ? L : 10;
    for (int i = 0; i < upto; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(upto - i));
        vint32m1_t vpow = __riscv_vle32_v_i32m1(&pow10[i], vl);
        vint32m1_t vt = __riscv_vmv_v_x_i32m1((int32_t)t, vl);
        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vt, vpow, vl);
        vint32m1_t vdig = __riscv_vrem_vx_i32m1(vq, 10, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + i), vdig, vl);
        i += (int)vl;
    }

    for (int i = upto; i < L; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(L - i));
        __riscv_vse32_v_i32m1((int32_t *)(d + i),
                              __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }
}
