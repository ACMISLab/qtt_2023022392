/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4209
 * Dataset record id: teacher::codenet_a1877895108489c6_variant_a::grounded_direct_v1
 * sample_id: codenet_a1877895108489c6_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int mark_and_reduce_primes_stride(const int *values, int n, int stride, int *marks) {
    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int reduced = 0;
    for (int i = 0; i < n; ++i) {
        marks[i] = 0;
    }

    for (int idx = 0; idx < n; idx += stride) {
        int x = values[idx];
        int is_prime = (x > 1);

        for (int d = 2; is_prime && d <= x / d; ++d) {
            if (x % d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            marks[idx] = 1;
            reduced += x;
        } else if (x > 1) {
            marks[idx] = -1;
            reduced -= (x % 7);
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_and_reduce_primes_stride(const int *values, int n, int stride, int *marks)
{
    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(marks + i), vz, vl);
        i += (int)vl;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int vec_count = (int)((count / (int)vlmax) * (int)vlmax);
    for (int i = 0; i < vec_count; i += (int)vlmax) {
        const size_t vl = vlmax;
        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(values + i * stride), byte_stride, vl);

        vbool32_t mask_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        vbool32_t mask_prime = mask_gt1;

        for (int d = 2; d * (int64_t)d > 0; ++d) {
            vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vx, d, vl);
            vbool32_t mask_bound = __riscv_vmsge_vx_i32m1_b32(vdiv, d, vl);
            vbool32_t mask_need = __riscv_vmand_mm_b32(mask_prime, mask_bound, vl);
            if (__riscv_vcpop_m_b32(mask_need, vl) == 0) {
                break;
            }

            vint32m1_t vmod = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t mask_div0 = __riscv_vmseq_vx_i32m1_b32(vmod, 0, vl);
            vbool32_t mask_div = __riscv_vmand_mm_b32(mask_need, mask_div0, vl);
            mask_prime = __riscv_vmand_mm_b32(mask_prime, __riscv_vmnot_m_b32(mask_div, vl), vl);
        }

        vbool32_t mask_comp = __riscv_vmand_mm_b32(mask_gt1, __riscv_vmnot_m_b32(mask_prime, vl), vl);

        vint32m1_t vmark = __riscv_vmv_v_x_i32m1(0, vl);
        vmark = __riscv_vmerge_vxm_i32m1(vmark, -1, mask_comp, vl);
        vmark = __riscv_vmerge_vxm_i32m1(vmark, 1, mask_prime, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(marks + i * stride), byte_stride, vmark, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcontrib = vzero;
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vx, mask_prime, vl);
        vint32m1_t vmod7 = __riscv_vrem_vx_i32m1(vx, 7, vl);
        vint32m1_t vnegmod7 = __riscv_vsub_vv_i32m1(vzero, vmod7, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vnegmod7, mask_comp, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
    }

    int reduced = 0;
    if (vec_count > 0) {
        (void)__riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vred, 1);
        reduced = (int)tmp;
    }

    for (int i = vec_count; i < count; ++i) {
        int x = values[i * stride];
        int is_prime = (x > 1);

        for (int d = 2; is_prime && d <= x / d; ++d) {
            if (x % d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            marks[i * stride] = 1;
            reduced += x;
        } else if (x > 1) {
            marks[i * stride] = -1;
            reduced -= (x % 7);
        }
    }

    return reduced;
}
