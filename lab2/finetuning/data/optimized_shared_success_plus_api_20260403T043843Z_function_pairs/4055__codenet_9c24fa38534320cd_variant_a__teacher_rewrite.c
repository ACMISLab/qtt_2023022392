/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4055
 * Dataset record id: teacher::codenet_9c24fa38534320cd_variant_a::grounded_direct_v1
 * sample_id: codenet_9c24fa38534320cd_variant_a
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
int reduce_prime_stride(const int *data, int length, int stride, int *marks) {
    int total = 0;
    if (length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        int x = data[i * stride];
        int prime = (x >= 2) ? 1 : 0;

        for (int d = 2; prime && d <= x / d; ++d) {
            if (x % d == 0) {
                prime = 0;
            }
        }

        marks[i] = prime;
        if (prime) {
            total += x;
        } else if (x > 0) {
            total -= (x & 1);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_prime_stride(const int *data, int length, int stride, int *marks)
{
    if (length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vx =
            __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t mprime = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);
        for (int d = 2;; ++d) {
            vint32m1_t vq = __riscv_vdiv_vx_i32m1(vx, d, vl);
            vbool32_t mbound = __riscv_vmsge_vx_i32m1_b32(vq, d, vl);
            vbool32_t mactive = __riscv_vmand_mm_b32(mprime, mbound, vl);
            if (__riscv_vcpop_m_b32(mactive, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t mdiv0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t mdiv = __riscv_vmand_mm_b32(mdiv0, mactive, vl);
            mprime = __riscv_vmand_mm_b32(mprime, __riscv_vmnot_m_b32(mdiv, vl), vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vmarks = __riscv_vmerge_vxm_i32m1(vzero, 1, mprime, vl);
        __riscv_vse32_v_i32m1(marks + i, vmarks, vl);

        vsum = __riscv_vadd_vv_i32m1_m(mprime, vsum, vx, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vl);
        vbool32_t msub = __riscv_vmand_mm_b32(mpos, __riscv_vmnot_m_b32(mprime, vl), vl);
        vint32m1_t vodd = __riscv_vand_vx_i32m1(vx, 1, vl);
        vsum = __riscv_vsub_vv_i32m1_m(msub, vsum, vodd, vl);

        i += (int)vl;
    }

    size_t vlred = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlred);
    vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit, vlred);
    return __riscv_vmv_x_s_i32m1_i32(vtotal);
}
