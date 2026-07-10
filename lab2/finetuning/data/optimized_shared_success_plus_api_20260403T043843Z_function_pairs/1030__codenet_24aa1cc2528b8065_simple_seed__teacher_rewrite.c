/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1030
 * Dataset record id: teacher::codenet_24aa1cc2528b8065_simple_seed::grounded_direct_v1
 * sample_id: codenet_24aa1cc2528b8065_simple_seed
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
void mark_power_gt_n(const int *arr, int *out, int len, int pow, int n) {
    for (int i = 0; i < len; ++i) {
        int base = arr[i];
        int val = base;
        for (int p = 1; p < pow; ++p) {
            val *= base;
        }
        out[i] = (val > n);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_power_gt_n(const int *arr, int *out, int len, int pow, int n)
{
    if (len <= 0) return;

    const int32_t *in = (const int32_t *)arr;
    int32_t *out32 = (int32_t *)out;
    const int32_t thr = (int32_t)n;

    if (pow <= 1) {
        for (int i = 0; i < len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(in + i, vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, thr, vl);

            vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vone, m, vl);
            __riscv_vse32_v_i32m1(out32 + i, vout, vl);
            i += (int)vl;
        }
        return;
    }

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vbase = __riscv_vle32_v_i32m1(in + i, vl);

        vint32m1_t vval = vbase;
        for (int p = 1; p < pow; ++p) {
            vval = __riscv_vmul_vv_i32m1(vval, vbase, vl);
        }

        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vval, thr, vl);
        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vone, m, vl);
        __riscv_vse32_v_i32m1(out32 + i, vout, vl);
        i += (int)vl;
    }
}
