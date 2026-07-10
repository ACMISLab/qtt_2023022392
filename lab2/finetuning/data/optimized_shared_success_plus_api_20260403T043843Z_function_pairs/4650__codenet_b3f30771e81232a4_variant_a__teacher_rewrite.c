/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4650
 * Dataset record id: teacher::codenet_b3f30771e81232a4_variant_a::grounded_direct_v1
 * sample_id: codenet_b3f30771e81232a4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int reduce_strided_divisible(const int *input, int n, int stride, const int *divisors, int divisor_count, int *marks, int *sum_out)
{
    int selected = 0;
    int sum = 0;

    if (!input || !divisors || n <= 0 || stride <= 0 || divisor_count <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        const int *p = input + i;
        int value = p[0];
        int ok = 1;

        for (int j = 0; j < divisor_count; ++j) {
            int d = divisors[j];
            if (d == 0 || value % d != 0) {
                ok = 0;
                break;
            }
        }

        if (marks) {
            marks[i] = ok;
        }

        if (ok) {
            sum += value;
            ++selected;
        } else {
            sum -= value / 2;
        }
    }

    if (sum_out) {
        *sum_out = sum;
    }

    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_divisible(const int *input, int n, int stride, const int *divisors, int divisor_count, int *marks, int *sum_out)
{
    int selected = 0;
    int sum = 0;

    if (!input || !divisors || n <= 0 || stride <= 0 || divisor_count <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int has_zero = 0;
    for (int j = 0; j < divisor_count; ++j) {
        if (divisors[j] == 0) {
            has_zero = 1;
            break;
        }
    }

    const int count = 1 + (n - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    int remaining = count;
    while (remaining > 0) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        const vint32m1_t vvals = __riscv_vlse32_v_i32m1((const int32_t *)(input + idx), byte_stride, vl);

        vbool32_t mok;
        if (has_zero) {
            mok = __riscv_vmclr_m_b32(vl);
        } else {
            mok = __riscv_vmset_m_b32(vl);
            for (int j = 0; j < divisor_count; ++j) {
                const int d = divisors[j];
                const vint32m1_t vrem = __riscv_vrem_vx_i32m1(vvals, (int32_t)d, vl);
                const vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                mok = __riscv_vmand_mm_b32(mok, mdiv, vl);
            }
        }

        if (marks) {
            vint32m1_t vmark = __riscv_vmv_v_x_i32m1(0, vl);
            vmark = __riscv_vadd_vx_i32m1_m(mok, vmark, 1, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(marks + idx), byte_stride, vmark, vl);
        }

        const vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vvals, 2, vl);
        const vint32m1_t vneghalf = __riscv_vneg_v_i32m1(vhalf, vl);
        const vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneghalf, vvals, mok, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);
        vcnt = __riscv_vadd_vx_i32m1_m(mok, vcnt, 1, vl);

        idx += (int)vl * stride;
        remaining -= (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred_sum = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    const vint32m1_t vred_cnt = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);

    sum = __riscv_vmv_x_s_i32m1_i32(vred_sum);
    selected = __riscv_vmv_x_s_i32m1_i32(vred_cnt);

    if (sum_out) {
        *sum_out = sum;
    }

    return selected;
}
