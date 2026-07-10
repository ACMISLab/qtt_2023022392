/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4639
 * Dataset record id: teacher::codenet_b357aad07583ba9f_variant_a::grounded_direct_v1
 * sample_id: codenet_b357aad07583ba9f_variant_a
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
int update_stride_gcd_accumulator(const int *input, int *acc, int n, int stride, int threshold)
{
    if (input == 0 || acc == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int reduced = 0;

    while (i + stride < n) {
        const int *base = input + i;
        int a = base[0];
        int b = base[stride];

        if (a < 0) {
            a = -a;
        }
        if (b < 0) {
            b = -b;
        }

        int g;
        if (a == 0) {
            g = b;
        } else if (b == 0) {
            g = a;
        } else {
            int r = a % b;
            while (r != 0) {
                a = b;
                b = r;
                r = a % b;
            }
            g = b;
        }

        if (g >= threshold) {
            acc[i] += g;
        } else if (acc[i] > g) {
            acc[i] -= g;
        } else {
            acc[i] = 0;
        }

        reduced += acc[i];
        i += 1;
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_stride_gcd_accumulator(const int *input, int *acc, int n, int stride, int threshold)
{
    if (input == 0 || acc == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = n - stride;
    if (count <= 0) {
        return 0;
    }

    int reduced = 0;

    {
        const uintptr_t in_begin = (uintptr_t)input;
        const uintptr_t in_end = in_begin + (uintptr_t)n * (uintptr_t)sizeof(int);
        const uintptr_t acc_begin = (uintptr_t)acc;
        const uintptr_t acc_end = acc_begin + (uintptr_t)count * (uintptr_t)sizeof(int);
        if ((in_begin < acc_end) && (acc_begin < in_end)) {
            for (int i = 0; i < count; ++i) {
                int a = input[i];
                int b = input[i + stride];

                if (a < 0) {
                    a = -a;
                }
                if (b < 0) {
                    b = -b;
                }

                int g;
                if (a == 0) {
                    g = b;
                } else if (b == 0) {
                    g = a;
                } else {
                    int r = a % b;
                    while (r != 0) {
                        a = b;
                        b = r;
                        r = a % b;
                    }
                    g = b;
                }

                if (g >= threshold) {
                    acc[i] += g;
                } else if (acc[i] > g) {
                    acc[i] -= g;
                } else {
                    acc[i] = 0;
                }

                reduced += acc[i];
            }
            return reduced;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(input + i + stride), vl);

        vbool32_t aneg = __riscv_vmslt_vx_i32m1_b32(va, 0, vl);
        vbool32_t bneg = __riscv_vmslt_vx_i32m1_b32(vb, 0, vl);
        vint32m1_t va_abs = __riscv_vmerge_vvm_i32m1(va, __riscv_vneg_v_i32m1(va, vl), aneg, vl);
        vint32m1_t vb_abs = __riscv_vmerge_vvm_i32m1(vb, __riscv_vneg_v_i32m1(vb, vl), bneg, vl);

        vint32m1_t a = va_abs;
        vint32m1_t b = vb_abs;
        for (;;) {
            vbool32_t bnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            if (__riscv_vcpop_m_b32(bnz, vl) == 0) {
                break;
            }
            vbool32_t bz = __riscv_vmnot_m_b32(bnz, vl);
            vint32m1_t b_safe = __riscv_vmerge_vxm_i32m1(b, 1, bz, vl);
            vint32m1_t r = __riscv_vrem_vv_i32m1(a, b_safe, vl);
            a = __riscv_vmerge_vvm_i32m1(a, b, bnz, vl);
            b = __riscv_vmerge_vvm_i32m1(b, r, bnz, vl);
        }
        vint32m1_t g = a;

        vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(acc + i), vl);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(g, threshold, vl);
        vbool32_t m_lt = __riscv_vmnot_m_b32(m_ge, vl);
        vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vacc, g, vl);
        vbool32_t m_sub = __riscv_vmand_mm_b32(m_lt, m_gt, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vadd = __riscv_vadd_vv_i32m1(vacc, g, vl);
        vint32m1_t vsub = __riscv_vsub_vv_i32m1(vacc, g, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, vsub, m_sub, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vadd, m_ge, vl);

        __riscv_vse32_v_i32m1((int32_t *)(acc + i), vout, vl);

        vint64m2_t vout64 = __riscv_vwadd_vx_i64m2(vout, 0, vl);
        vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vout64, vl);

        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
    reduced = (int)__riscv_vmv_x_s_i64m1_i64(vred);
    return reduced;
}
