/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1020
 * Dataset record id: teacher::codenet_23f14dfe1a999153_variant_a::grounded_direct_v1
 * sample_id: codenet_23f14dfe1a999153_variant_a
 * split: train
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
int sieve_inspired_stride_reduce(const int *input, int *buffer, int n, int gate) {
    if (input == 0 || buffer == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = input[i];
        buffer[i] = (v >= 0) ? v : -v;
    }

    for (int step = 2; step < n; ++step) {
        int pivot = buffer[step];
        if (pivot > gate) {
            int penalty = pivot / 3 + 1;
            for (int j = step * 2; j < n; j += step) {
                int *cell = buffer + j;
                if (*cell > penalty) {
                    *cell -= penalty;
                } else {
                    *cell = 0;
                }
            }
        }
    }

    int sum = 0;
    for (int i = 1; i < n; i += 2) {
        sum += buffer[i];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_inspired_stride_reduce(const int *input, int *buffer, int n, int gate)
{
    if (input == 0 || buffer == 0 || n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(input + i, vl);
        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, neg, vl);
        __riscv_vse32_v_i32m1(buffer + i, vabs, vl);
        i += (int)vl;
    }

    for (int step = 2; step < n; ++step) {
        int pivot = buffer[step];
        if (pivot > gate) {
            int penalty = pivot / 3 + 1;
            int count = (n - 1) / step - 1;
            if (count > 0) {
                ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
                for (int idx = 0; idx < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
                    int *base = buffer + (idx + 2) * step;
                    vint32m1_t vcur = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                    vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vcur, penalty, vl);
                    vint32m1_t decayed = __riscv_vsub_vx_i32m1(vcur, penalty, vl);
                    vint32m1_t merged = __riscv_vmerge_vvm_i32m1(vzero, decayed, gt, vl);
                    __riscv_vsse32_v_i32m1(base, byte_stride, merged, vl);
                    idx += (int)vl;
                }
            }
        }
    }

    int odd_count = n >> 1;
    ptrdiff_t byte_stride = (ptrdiff_t)(2 * (int)sizeof(int));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int idx = 0; idx < odd_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(odd_count - idx));
        vint32m1_t v = __riscv_vlse32_v_i32m1(buffer + 1 + (idx * 2), byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        idx += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
