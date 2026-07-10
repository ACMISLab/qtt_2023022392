/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6353
 * Dataset record id: teacher::codenet_71e5a12ae42be538_simple_seed::skeleton_first_v1
 * sample_id: codenet_71e5a12ae42be538_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void pn(int n, unsigned char *restrict pri) {
    for (int i = 0; i < n; ++i) {
        pri[i] = 0;
    }
    if (n > 0) pri[0] = 1;
    if (n > 1) pri[1] = 1;

    for (int i = 2; i * i < n; ++i) {
        if (!pri[i]) {
            for (int j = 2 * i; j < n; j += i) {
                pri[j] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pn(int n, unsigned char *restrict pri)
{
    if (n <= 0) return;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(pri + i, vz, vl);
        i += (int)vl;
    }

    pri[0] = 1;
    if (n > 1) pri[1] = 1;

    for (int i = 2; i * i < n; ++i) {
        if (!pri[i]) {
            for (int j = 2 * i; j < n; j += i) {
                pri[j] = 1;
            }
        }
    }
}
