/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1159
 * Dataset record id: teacher::codenet_292656a414a2f247_variant_a::grounded_direct_v1
 * sample_id: codenet_292656a414a2f247_variant_a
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
int count_strided_triples_with_budget(const int *x, int len, int budget, int stride) {
    if (x == 0 || len <= 0 || stride <= 0 || budget < 0) {
        return 0;
    }

    int hits = 0;
    int reduction = 0;

    for (int i = 0; i < len; i += stride) {
        int va = x[i] % 10;
        if (va < 0) va = -va;
        if (va > budget) continue;

        int rem_a = budget - va;
        if (rem_a > 27) continue;

        for (int j = i + stride; j < len; j += stride) {
            int vb = x[j] % 10;
            if (vb < 0) vb = -vb;
            if (vb > rem_a) continue;

            int rem_b = rem_a - vb;
            if (rem_b > 18) continue;

            for (int k = j + stride; k < len; k += stride) {
                int vc = x[k] % 10;
                if (vc < 0) vc = -vc;
                if (vc > rem_b) continue;

                int rem_c = rem_b - vc;
                if (rem_c > 9) continue;

                hits++;
                if ((rem_c & 1) == 0) {
                    reduction += va + vb + vc;
                } else {
                    reduction -= vc;
                }
            }
        }
    }

    return hits + (reduction & 3);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_triples_with_budget(const int *x, int len, int budget, int stride)
{
    if (x == 0 || len <= 0 || stride <= 0 || budget < 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vhits = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vmv_v_x_i32m1(0, vlmax);

    int hits_scalar = 0;
    int reduction_scalar = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < len; i += stride) {
        int va = x[i] % 10;
        if (va < 0) va = -va;
        if (va > budget) continue;

        int rem_a = budget - va;
        if (rem_a > 27) continue;

        for (int j = i + stride; j < len; j += stride) {
            int vb = x[j] % 10;
            if (vb < 0) vb = -vb;
            if (vb > rem_a) continue;

            int rem_b = rem_a - vb;
            if (rem_b > 18) continue;

            int vab = va + vb;
            int rem_b_parity = rem_b & 1;
            int lower = rem_b - 9;

            int k = j + stride;
            while (k < len) {
                int count = (len - k + stride - 1) / stride;
                if ((size_t)count >= vlmax) {
                    size_t vl = vlmax;
                    vint32m1_t vvals = __riscv_vlse32_v_i32m1(x + k, byte_stride, vl);
                    vint32m1_t vrem = __riscv_vrem_vx_i32m1(vvals, 10, vl);
                    vint32m1_t vneg = __riscv_vneg_v_i32m1(vrem, vl);
                    vint32m1_t vabs = __riscv_vmax_vv_i32m1(vrem, vneg, vl);

                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vabs, rem_b, vl);
                    vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vabs, lower, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_le, m_ge, vl);

                    vhits = __riscv_vadd_vx_i32m1_m(m_valid, vhits, 1, vl);

                    vint32m1_t vpar = __riscv_vand_vx_i32m1(vabs, 1, vl);
                    vbool32_t m_same = __riscv_vmseq_vx_i32m1_b32(vpar, rem_b_parity, vl);
                    vbool32_t m_even = __riscv_vmand_mm_b32(m_valid, m_same, vl);
                    vbool32_t m_odd = __riscv_vmand_mm_b32(m_valid, __riscv_vmnot_m_b32(m_same, vl), vl);

                    vred = __riscv_vadd_vx_i32m1_m(m_even, vred, vab, vl);
                    vred = __riscv_vadd_vv_i32m1_m(m_even, vred, vabs, vl);
                    vred = __riscv_vsub_vv_i32m1_m(m_odd, vred, vabs, vl);

                    k += (int)vl * stride;
                } else {
                    for (; k < len; k += stride) {
                        int vc = x[k] % 10;
                        if (vc < 0) vc = -vc;
                        if (vc > rem_b) continue;

                        int rem_c = rem_b - vc;
                        if (rem_c > 9) continue;

                        hits_scalar++;
                        if ((rem_c & 1) == 0) {
                            reduction_scalar += vab + vc;
                        } else {
                            reduction_scalar -= vc;
                        }
                    }
                    break;
                }
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t hits_red = __riscv_vredsum_vs_i32m1_i32m1(vhits, vzero, vlmax);
    vint32m1_t reduction_red = __riscv_vredsum_vs_i32m1_i32m1(vred, vzero, vlmax);

    int hits = hits_scalar + __riscv_vmv_x_s_i32m1_i32(hits_red);
    int reduction = reduction_scalar + __riscv_vmv_x_s_i32m1_i32(reduction_red);
    return hits + (reduction & 3);
}
