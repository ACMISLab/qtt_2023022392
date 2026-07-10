/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6019
 * Dataset record id: teacher::codenet_306f7d9b9ffde2ea_simple_seed::whitelist_strict_v1
 * sample_id: codenet_306f7d9b9ffde2ea_simple_seed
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
void is_prime_flags_f64_to_f32(const double *restrict x, float *restrict out, int n) {
    extern double sqrt(double);

    for (int idx = 0; idx < n; ++idx) {
        double xi = x[idx];
        int y = (int)xi;
        int k = (int)(sqrt(xi));

        int is_p = 1;
        for (int d = 2; d <= k; ++d) {
            is_p &= (y % d) != 0;
        }

        out[idx] = (float)is_p;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void is_prime_flags_f64_to_f32(const double *restrict x, float *restrict out, int n)
{
    extern double sqrt(double);

    enum { CHUNK_N = 256 };

    for (int base = 0; base < n; ) {
        int chunk = n - base;
        if (chunk > CHUNK_N) {
            chunk = CHUNK_N;
        }

        int32_t ybuf[CHUNK_N];
        int32_t kbuf[CHUNK_N];
        int32_t pbuf[CHUNK_N];

        int maxk = 0;
        for (int j = 0; j < chunk; ++j) {
            double xi = x[base + j];
            int y = (int)xi;
            int k = (int)(sqrt(xi));
            ybuf[j] = (int32_t)y;
            kbuf[j] = (int32_t)k;
            pbuf[j] = 1;
            if (k > maxk) {
                maxk = k;
            }
        }

        for (int d = 2; d <= maxk; ++d) {
            for (int j = 0; j < chunk; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(chunk - j));

                vint32m1_t vy = __riscv_vle32_v_i32m1(ybuf + j, vl);
                vint32m1_t vk = __riscv_vle32_v_i32m1(kbuf + j, vl);
                vint32m1_t vp = __riscv_vle32_v_i32m1(pbuf + j, vl);

                vbool32_t m_active = __riscv_vmsge_vx_i32m1_b32(vk, d, vl);
                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vy, d, vl);
                vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vok = __riscv_vmerge_vvm_i32m1(vzero, vones, m_nz, vl);

                vint32m1_t vp_and = __riscv_vand_vv_i32m1(vp, vok, vl);
                vp = __riscv_vmerge_vvm_i32m1(vp, vp_and, m_active, vl);

                __riscv_vse32_v_i32m1(pbuf + j, vp, vl);
                j += (int)vl;
            }
        }

        for (int j = 0; j < chunk; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(chunk - j));
            vint32m1_t vp = __riscv_vle32_v_i32m1(pbuf + j, vl);
            vfloat32m1_t vout = __riscv_vfcvt_f_x_v_f32m1(vp, vl);
            __riscv_vse32_v_f32m1(out + base + j, vout, vl);
            j += (int)vl;
        }

        base += chunk;
    }
}
