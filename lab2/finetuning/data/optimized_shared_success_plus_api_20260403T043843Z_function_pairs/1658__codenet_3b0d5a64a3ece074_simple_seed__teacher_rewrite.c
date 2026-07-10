/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1658
 * Dataset record id: teacher::codenet_3b0d5a64a3ece074_simple_seed::grounded_direct_v1
 * sample_id: codenet_3b0d5a64a3ece074_simple_seed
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
void calc_day_batch(const int *m, const int *d, int *day_out, int n) {
    for (int i = 0; i < n; ++i) {
        int mi = m[i];
        int base = (mi % 2 == 1) ? (mi - 1) * 20 : (mi / 2) * 20 + ((mi - 2) / 2) * 19;
        day_out[i] = base + d[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc_day_batch(const int *m, const int *d, int *day_out, int n)
{
    for (int i = 0; i < n; ) {
        __SIZE_TYPE__ vl = (__SIZE_TYPE__)__riscv_vsetvl_e32m1((__SIZE_TYPE__)(n - i));

        vint32m1_t vm = __riscv_vle32_v_i32m1(m + i, vl);
        vint32m1_t va = __riscv_vdiv_vx_i32m1(vm, 2, vl);
        vint32m1_t vr = __riscv_vsub_vv_i32m1(vm, __riscv_vmul_vx_i32m1(va, 2, vl), vl);

        vbool32_t moddpos = __riscv_vmseq_vx_i32m1_b32(vr, 1, vl);

        vint32m1_t base_even = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(va, 39, vl), -19, vl);
        vint32m1_t base_odd = __riscv_vmul_vx_i32m1(__riscv_vsub_vx_i32m1(vm, 1, vl), 20, vl);
        vint32m1_t vbase = __riscv_vmerge_vvm_i32m1(base_even, base_odd, moddpos, vl);

        vint32m1_t vd = __riscv_vle32_v_i32m1(d + i, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vbase, vd, vl);
        __riscv_vse32_v_i32m1(day_out + i, vout, vl);

        i += (int)vl;
    }
}
