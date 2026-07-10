/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7037
 * Dataset record id: teacher::codenet_b5a37808c372f391_variant_a::grounded_direct_v1
 * sample_id: codenet_b5a37808c372f391_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int mark_stride_and_reduce(const int *input, int n, const int *periods, int period_count, unsigned char *mask)
{
    int total = 0;

    for (int i = 0; i < n; ++i) {
        mask[i] = 0;
    }

    for (int p = 0; p < period_count; ++p) {
        int step = periods[p];
        if (step < 2 || step > n) {
            continue;
        }

        for (int idx = step - 1; idx < n; idx += step) {
            mask[idx] = 1;
        }
    }

    for (int i = 0; i < n; ++i) {
        const int *v = input + i;
        if (mask[i] == 0) {
            total += *v;
        } else if (*v < 0) {
            total -= *v;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_stride_and_reduce(const int *input, int n, const int *periods, int period_count, unsigned char *mask)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        __riscv_vse8_v_u8m8(mask + i, __riscv_vmv_v_x_u8m8(0, vl), vl);
        i += (int)vl;
    }

    for (int p = 0; p < period_count; ++p) {
        int step = periods[p];
        if (step < 2 || step > n) {
            continue;
        }

        for (int idx = step - 1; idx < n; idx += step) {
            mask[idx] = 1;
        }
    }

    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));

        vint32m4_t vin = __riscv_vle32_v_i32m4((const int32_t *)(input + i), vl);
        vuint8m1_t m8 = __riscv_vle8_v_u8m1(mask + i, vl);

        vbool8_t munmarked = __riscv_vmseq_vx_u8m1_b8(m8, 0, vl);
        vbool8_t mmarked = __riscv_vmsne_vx_u8m1_b8(m8, 0, vl);
        vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(vin, 0, vl);
        vbool8_t mmarkedneg = __riscv_vmand_mm_b8(mmarked, mneg, vl);

        const vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vl);
        vint32m4_t vneg = __riscv_vrsub_vx_i32m4(vin, 0, vl);
        vint32m4_t vcontrib = __riscv_vmerge_vvm_i32m4(vzero32, vneg, mmarkedneg, vl);
        vcontrib = __riscv_vmerge_vvm_i32m4(vcontrib, vin, munmarked, vl);

        vacc = __riscv_vadd_vv_i32m4_tu(vacc, vacc, vcontrib, vl);
        i += (int)vl;
    }

    const size_t vl1 = __riscv_vsetvl_e32m1(1);
    const vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vl1);
    const vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero1, vlmax);
    int out = 0;
    __riscv_vse32_v_i32m1(&out, red, vl1);
    return out;
}
