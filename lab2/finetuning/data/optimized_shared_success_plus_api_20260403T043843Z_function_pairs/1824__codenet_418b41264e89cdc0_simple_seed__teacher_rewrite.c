/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1824
 * Dataset record id: teacher::codenet_418b41264e89cdc0_simple_seed::grounded_direct_v1
 * sample_id: codenet_418b41264e89cdc0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void mark_base_multiples(unsigned char *isPrime, int n, int base) {
    for (int i = 0; i < n; ++i) {
        unsigned char v = isPrime[i];
        int hit = (base > 1) && (i >= base + base) && ((i % base) == 0);
        isPrime[i] = (unsigned char)(v & (unsigned char)(!hit));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_base_multiples(unsigned char *isPrime, int n, int base)
{
    if (n <= 0) {
        return;
    }

    uint8_t *p = (uint8_t *)isPrime;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
        v = __riscv_vand_vx_u8m1(v, 1, vl);
        __riscv_vse8_v_u8m1(p + i, v, vl);
        i += (int)vl;
    }

    if (base > 1) {
        int start = base + base;
        for (int j = start; j < n; j += base) {
            p[j] = 0;
        }
    }
}
