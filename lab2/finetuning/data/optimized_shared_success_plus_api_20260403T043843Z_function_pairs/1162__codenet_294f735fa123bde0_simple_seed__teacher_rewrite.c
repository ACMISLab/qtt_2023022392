/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1162
 * Dataset record id: teacher::codenet_294f735fa123bde0_simple_seed::grounded_direct_v1
 * sample_id: codenet_294f735fa123bde0_simple_seed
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
void mark_composites(unsigned char *restrict pri, int n) {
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
void mark_composites(unsigned char *restrict pri, int n)
{
    if (n <= 0) {
        return;
    }

    for (int idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - idx));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(pri + idx, vz, vl);
        idx += (int)vl;
    }

    pri[0] = 1;
    if (n > 1) {
        pri[1] = 1;
    }

    for (int i = 2; (long long)i * (long long)i < (long long)n; ++i) {
        if (!pri[i]) {
            int j = i + i;
            int count = (n - j + i - 1) / i;
            unsigned char *base = pri + j;

            for (int k = 0; k < count; ) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(count - k));
                vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
                __riscv_vsse8_v_u8m8(base + (size_t)k * (size_t)i, i, vone, vl);
                k += (int)vl;
            }
        }
    }
}
