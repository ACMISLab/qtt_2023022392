/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1589
 * Dataset record id: teacher::codenet_38b37825fa9b7a2c_simple_seed::grounded_direct_v1
 * sample_id: codenet_38b37825fa9b7a2c_simple_seed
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
void simple_seed_core(int digit,
                      long long num,
                      int checkTable1[restrict static 10],
                      int checkTable2[restrict static 10],
                      double *restrict S_out,
                      long long *restrict tmp_out)
{
    double pow(double, double);
    double S = 0.0;
    long long tmp = 0;

    for (int i = 1; i <= 21; ++i) {
        for (int k = 0; k < 10; ++k) {
            checkTable1[k] = 0;
            checkTable2[k] = 0;
        }
        S = pow(10.0, (double)(digit - 1));
        tmp = num;
    }

    *S_out = S;
    *tmp_out = tmp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_core(int digit,
                      long long num,
                      int checkTable1[restrict static 10],
                      int checkTable2[restrict static 10],
                      double *restrict S_out,
                      long long *restrict tmp_out)
{
    double pow(double, double);
    double S = 0.0;
    long long tmp = 0;

    for (int i = 1; i <= 21; ++i) {
        int k = 0;
        while (k < 10) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(10 - k));
            vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
            __riscv_vse32_v_i32m4((int32_t *)(checkTable1 + k), vz, vl);
            __riscv_vse32_v_i32m4((int32_t *)(checkTable2 + k), vz, vl);
            k += (int)vl;
        }
        S = pow(10.0, (double)(digit - 1));
        tmp = num;
    }

    *S_out = S;
    *tmp_out = tmp;
}
