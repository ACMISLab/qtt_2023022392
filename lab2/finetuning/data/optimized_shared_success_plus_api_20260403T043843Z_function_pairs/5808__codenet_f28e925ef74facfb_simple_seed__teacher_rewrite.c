/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5808
 * Dataset record id: teacher::codenet_f28e925ef74facfb_simple_seed::grounded_direct_v1
 * sample_id: codenet_f28e925ef74facfb_simple_seed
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
void mark_non_primes(unsigned char *restrict prime, int ccc) {
    prime[1] = 0;
    for (int iii = 2; iii * iii <= ccc; ++iii) {
        if (prime[iii]) {
            for (int jjj = 2 * iii; jjj <= ccc; jjj += iii) {
                prime[jjj] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_primes(unsigned char *restrict prime, int ccc)
{
    prime[1] = 0;

    for (int iii = 2; iii * iii <= ccc; ++iii) {
        if (prime[iii]) {
            int start = iii + iii;
            int remaining = ccc - start;
            if (remaining < 0) {
                continue;
            }

            unsigned char *base = prime + start;
            long stride = (long)iii;
            int count = remaining / iii + 1;

            int done = 0;
            while (done < count) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(count - done));
                vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
                __riscv_vsse8_v_u8m8(base + (size_t)done * (size_t)iii, stride, vz, vl);
                done += (int)vl;
            }
        }
    }
}
