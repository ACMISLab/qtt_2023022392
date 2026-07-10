/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4758
 * Dataset record id: teacher::codenet_b925d256361d035a_simple_seed::grounded_direct_v1
 * sample_id: codenet_b925d256361d035a_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const int *restrict a, float *restrict out, int n, int boundaly, float prime_value)
{
    int step = (boundaly > 0) ? boundaly : 2;

    for (int idx = 0; idx < n; ++idx) {
        int ai = a[idx];

        int is_prime = (ai % 2 != 0);
        double sqNum = __builtin_sqrt((double)ai);

        for (int i = 3; (double)i <= sqNum; i += step) {
            is_prime = is_prime && (ai % i != 0);
        }

        out[idx] = is_prime ? prime_value : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const int *restrict a, float *restrict out, int n, int boundaly, float prime_value)
{
    int step = (boundaly > 0) ? boundaly : 2;

    for (int idx = 0; idx < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        const int *abase = a + idx;
        vint32m1_t vai = __riscv_vle32_v_i32m1((const int32_t *)abase, vl);

        vint32m1_t vodd = __riscv_vand_vx_i32m1(vai, 1, vl);
        vbool32_t prime_mask = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);

        int max_ai = abase[0];
        for (size_t j = 1; j < vl; ++j) {
            int aj = abase[j];
            if (aj > max_ai) max_ai = aj;
        }

        if (max_ai >= 9) {
            for (int i = 3; (int64_t)i * (int64_t)i <= (int64_t)max_ai; i += step) {
                int32_t i2 = (int32_t)(i * i);

                vbool32_t range_mask = __riscv_vmsge_vx_i32m1_b32(vai, i2, vl);
                vbool32_t active_mask = __riscv_vmand_mm_b32(prime_mask, range_mask, vl);
                if (__riscv_vcpop_m_b32(active_mask, vl) == 0) break;

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vai, i, vl);
                vbool32_t div_mask = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t kill_mask = __riscv_vmand_mm_b32(active_mask, div_mask, vl);

                prime_mask = __riscv_vmand_mm_b32(prime_mask, __riscv_vmnot_m_b32(kill_mask, vl), vl);
            }
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(out + idx, vzero, vl);

        vfloat32m1_t vprime = __riscv_vfmv_v_f_f32m1(prime_value, vl);
        __riscv_vse32_v_f32m1_m(prime_mask, out + idx, vprime, vl);

        idx += (int)vl;
    }
}
