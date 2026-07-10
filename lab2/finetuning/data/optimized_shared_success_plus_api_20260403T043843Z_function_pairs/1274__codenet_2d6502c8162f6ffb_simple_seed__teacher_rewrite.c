/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1274
 * Dataset record id: teacher::codenet_2d6502c8162f6ffb_simple_seed::grounded_direct_v1
 * sample_id: codenet_2d6502c8162f6ffb_simple_seed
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
void sieve_mark_composites(_Bool *restrict isp, int M) {
    if (M > 0) isp[0] = 0;
    if (M > 1) isp[1] = 0;
    for (int i = 2; i * i < M; ++i) {
        if (isp[i]) {
            for (int j = i * i; j < M; j += i) {
                isp[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(_Bool *restrict isp, int M)
{
    if (M > 0) isp[0] = 0;
    if (M > 1) isp[1] = 0;

    for (int i = 2; (long long)i * (long long)i < (long long)M; ++i) {
        if (isp[i]) {
            long long j = (long long)i * (long long)i;
            uint8_t *base = (uint8_t *)isp;
            ptrdiff_t stride_bytes = (ptrdiff_t)i;
            while (j < (long long)M) {
                long long remaining = ((long long)M - j + (long long)i - 1LL) / (long long)i;
                size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
                vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
                __riscv_vsse8_v_u8m8(base + (ptrdiff_t)j, stride_bytes, vz, vl);
                j += (long long)vl * (long long)i;
            }
        }
    }
}
