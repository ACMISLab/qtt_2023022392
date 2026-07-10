/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7164
 * Dataset record id: teacher::codenet_fdd58dc09395c02d_simple_seed::grounded_direct_v1
 * sample_id: codenet_fdd58dc09395c02d_simple_seed
 * split: val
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
void simple_seed(int MAXNUM, _Bool *restrict prime) {
    if (prime == 0 || MAXNUM <= 0) return;

    prime[0] = 0;
    if (MAXNUM > 1) {
        prime[1] = 0;
    }

    for (int i = 2; i < MAXNUM; ++i) {
        prime[i] = 1;
    }

    for (int i = 2; i * i < MAXNUM; ++i) {
        if (prime[i]) {
            for (int j = i * i; j < MAXNUM; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int MAXNUM, _Bool *restrict prime)
{
    if (prime == 0 || MAXNUM <= 0) return;

    prime[0] = 0;
    if (MAXNUM > 1) {
        prime[1] = 0;
    }

    if (MAXNUM > 2) {
        int i = 2;
        uint8_t *p = (uint8_t *)prime;
        while (i < MAXNUM) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(MAXNUM - i));
            vuint8m1_t v = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
            __riscv_vse8_v_u8m1(p + i, v, vl);
            i += (int)vl;
        }
    }

    for (int i = 2; i * i < MAXNUM; ++i) {
        if (prime[i]) {
            for (int j = i * i; j < MAXNUM; j += i) {
                prime[j] = 0;
            }
        }
    }
}
