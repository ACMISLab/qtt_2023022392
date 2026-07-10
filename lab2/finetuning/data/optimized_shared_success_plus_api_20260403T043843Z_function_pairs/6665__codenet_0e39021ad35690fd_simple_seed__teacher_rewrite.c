/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6665
 * Dataset record id: teacher::codenet_0e39021ad35690fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_0e39021ad35690fd_simple_seed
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
void compute_m_M_from_string(const char *restrict a, int L, char *restrict tmp, int *restrict m, int *restrict M) {
    extern int atoi(const char *);
    *m = atoi(a);
    for (int i = 0; i < L; ++i) {
        tmp[L - i - 1] = a[i];
    }
    tmp[L] = '\0';
    *M = atoi(tmp);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_m_M_from_string(const char *restrict a, int L, char *restrict tmp, int *restrict m, int *restrict M)
{
    int atoi(const char *);
    *m = atoi(a);

    const uint8_t *src = (const uint8_t *)(a + (ptrdiff_t)L - 1);
    uint8_t *dst = (uint8_t *)tmp;
    int remaining = L;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
        vuint8m1_t v = __riscv_vlse8_v_u8m1(src, (ptrdiff_t)-1, vl);
        __riscv_vse8_v_u8m1(dst, v, vl);
        src -= (ptrdiff_t)vl;
        dst += (ptrdiff_t)vl;
        remaining -= (int)vl;
    }

    tmp[L] = '\0';
    *M = atoi(tmp);
}
