/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5964
 * Dataset record id: teacher::codenet_ffd8c3bf8ec69b6d_simple_seed::grounded_direct_v1
 * sample_id: codenet_ffd8c3bf8ec69b6d_simple_seed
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
void mark_composites(_Bool *restrict prime, int num) {
    prime[0] = 0;
    prime[1] = 0;
    for (int i = 2; i * i <= num * 2; ++i) {
        if (prime[i]) {
            for (int j = 2; i * j <= num * 2; ++j) {
                prime[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(_Bool *restrict prime, int num)
{
    prime[0] = 0;
    prime[1] = 0;

    int limit = num * 2;

    for (int i = 2; (long long)i * (long long)i <= (long long)limit; ++i) {
        if (prime[i]) {
            int maxj = limit / i;
            int count = maxj - 1;
            if (count <= 0) {
                continue;
            }

            unsigned char *p = (unsigned char *)prime + (ptrdiff_t)(i + i);
            ptrdiff_t stride = (ptrdiff_t)i;

            int t = 0;
            while (t < count) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(count - t));
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(p, stride, vzero, vl);
                p += (ptrdiff_t)vl * (ptrdiff_t)i;
                t += (int)vl;
            }
        }
    }
}
