/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3562
 * Dataset record id: teacher::codenet_888943769292fc16_simple_seed::grounded_direct_v1
 * sample_id: codenet_888943769292fc16_simple_seed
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
int max_min_diff_from_digits(int *restrict tbl, int keta) {
    int Max = 0, Min = 0;
    for (int i = 0; i < keta - 1; ++i) {
        for (int j = i + 1; j < keta; ++j) {
            int a = tbl[i];
            int b = tbl[j];
            if (b < a) {
                tbl[i] = b;
                tbl[j] = a;
            }
        }
    }

    int pow10 = 1;
    for (int i = 0; i < keta; ++i) {
        Max += pow10 * tbl[i];
        Min += pow10 * tbl[keta - 1 - i];
        pow10 *= 10;
    }
    return Max - Min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_min_diff_from_digits(int *restrict tbl, int keta)
{
    if (keta <= 0) {
        return 0;
    }

    for (int i = 0; i < keta - 1; ++i) {
        for (int j = i + 1; j < keta; ++j) {
            int a = tbl[i];
            int b = tbl[j];
            if (b < a) {
                tbl[i] = b;
                tbl[j] = a;
            }
        }
    }

    int weights[keta];
    weights[0] = 1;
    for (int i = 1; i < keta; ++i) {
        weights[i] = weights[i - 1] * 10;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)keta);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < keta;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(keta - i));
        vint32m1_t va = __riscv_vle32_v_i32m1(tbl + i, vl);
        ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);
        const int *base = tbl + (keta - 1 - i);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(base, neg_stride, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        vint32m1_t vw = __riscv_vle32_v_i32m1(weights + i, vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdiff, vw, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(v_sum);
}
