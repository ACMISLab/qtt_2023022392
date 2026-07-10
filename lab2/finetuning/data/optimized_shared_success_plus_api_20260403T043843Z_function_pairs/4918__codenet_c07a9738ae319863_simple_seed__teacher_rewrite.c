/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4918
 * Dataset record id: teacher::codenet_c07a9738ae319863_simple_seed::grounded_direct_v1
 * sample_id: codenet_c07a9738ae319863_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void is_prime_mask_f32(const float *restrict in, float *restrict out, int n)
{
    extern double sqrt(double);

    for (int idx = 0; idx < n; ++idx) {
        int m = (int)in[idx];
        int is_prime = (m >= 2);
        int limit = (m >= 2) ? (int)sqrt((double)m) : 1;

        for (int d = 2; d <= limit; ++d) {
            is_prime &= (m % d) != 0;
        }

        out[idx] = is_prime ? 1.0f : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void is_prime_mask_f32(const float *restrict in, float *restrict out, int n)
{
double sqrt(double);

    const size_t kMax = 256;

    for (int i = 0; i < n; ) {
        size_t avl = (size_t)(n - i);
        if (avl > kMax) avl = kMax;
        size_t vl = __riscv_vsetvl_e32m1(avl);

        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
        vint32m1_t vm = __riscv_vfcvt_rtz_x_f_v_i32m1(vin, vl);

        int32_t m_buf[256];
        __riscv_vse32_v_i32m1(m_buf, vm, vl);

        int32_t maxm = 0;
        for (size_t j = 0; j < vl; ++j) {
            int32_t mj = m_buf[j];
            if (mj > maxm) maxm = mj;
        }

        vbool32_t is_prime = __riscv_vmsge_vx_i32m1_b32(vm, 2, vl);
        if (maxm >= 4) {
            int limit_max = (int)sqrt((double)maxm);
            for (int d = 2; d <= limit_max; ++d) {
                int32_t dd = (int32_t)((int64_t)d * (int64_t)d);
                vbool32_t active = __riscv_vmand_mm_b32(
                    is_prime, __riscv_vmsge_vx_i32m1_b32(vm, dd, vl), vl);

                vint32m1_t rem = __riscv_vrem_vx_i32m1(vm, d, vl);
                vbool32_t div0 = __riscv_vmand_mm_b32(
                    active, __riscv_vmseq_vx_i32m1_b32(rem, 0, vl), vl);
                is_prime = __riscv_vmandn_mm_b32(is_prime, div0, vl);
            }
        }

        vint32m1_t vout_i = __riscv_vmv_v_x_i32m1(0, vl);
        vout_i = __riscv_vmerge_vxm_i32m1(vout_i, 1, is_prime, vl);
        vfloat32m1_t vout = __riscv_vfcvt_f_x_v_f32m1(vout_i, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);

        i += (int)vl;
    }
}
