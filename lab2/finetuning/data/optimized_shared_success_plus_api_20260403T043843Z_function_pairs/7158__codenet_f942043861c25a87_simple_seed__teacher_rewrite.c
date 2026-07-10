/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7158
 * Dataset record id: teacher::codenet_f942043861c25a87_simple_seed::grounded_direct_v1
 * sample_id: codenet_f942043861c25a87_simple_seed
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
int simple_seed(const int *restrict ar, int l) {
    int min = 0;
    int max = 0;

    for (int i = 0; i < l; i++) {
        min *= 10;
        min += ar[i];
    }
    for (int i = l - 1; i > -1; i--) {
        max *= 10;
        max += ar[i];
    }

    return max - min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict ar, int l)
{
    if (l <= 0) return 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const ptrdiff_t stride = -(ptrdiff_t)sizeof(int32_t);

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int64_t pbuf[vlmax];
    size_t i = 0;
    int64_t pow_base = 1;

    while (i + vlmax <= (size_t)l) {
        const size_t vl = vlmax;

        const int32_t *p_fwd = (const int32_t *)(ar + (int)i);
        const int32_t *p_rev = (const int32_t *)(ar + (l - 1 - (int)i));

        const vint32m1_t vf = __riscv_vle32_v_i32m1(p_fwd, vl);
        const vint32m1_t vr = __riscv_vlse32_v_i32m1(p_rev, stride, vl);
        const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vf, vr, vl);

        int64_t p = pow_base;
        for (size_t j = 0; j < vlmax; j++) {
            pbuf[j] = p;
            p *= 10;
        }
        pow_base = p;

        const vint64m2_t vp = __riscv_vle64_v_i64m2((const int64_t *)pbuf, vl);
        const vint64m2_t vdiff64 = __riscv_vsext_vf2_i64m2(vdiff, vl);
        const vint64m2_t vterm = __riscv_vmul_vv_i64m2(vdiff64, vp, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vterm, vl);

        i += vlmax;
    }

    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t sum = __riscv_vmv_x_s_i64m1_i64(vsum);

    for (; i < (size_t)l; i++) {
        const int diff = ar[(int)i] - ar[l - 1 - (int)i];
        sum += (int64_t)diff * pow_base;
        pow_base *= 10;
    }

    return (int)sum;
}
