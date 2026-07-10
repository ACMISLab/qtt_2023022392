/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5749
 * Dataset record id: teacher::codenet_ec8f5d57e5892bd6_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec8f5d57e5892bd6_simple_seed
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
int simple_split_score(const char *s, int n) {
    int score = 0;
    for (int i = 0; i < n; ++i) {
        unsigned char left = (unsigned char)s[i];
        unsigned char right = (unsigned char)s[n - 1 - i];
        score += (left != right);
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_split_score(const char *s, int n)
{
    if (n <= 0) {
        return 0;
    }

    const uint8_t *p = (const uint8_t *)s;
    size_t vlmax = __riscv_vsetvl_e8m1((size_t)n);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vleft = __riscv_vle8_v_u8m1(p + i, vl);
        const uint8_t *rbase = p + (n - 1 - i);
        vuint8m1_t vright = __riscv_vlse8_v_u8m1(rbase, (ptrdiff_t)-1, vl);
        vbool8_t mm = __riscv_vmsne_vv_u8m1_b8(vleft, vright, vl);
        vacc = __riscv_vadd_vx_u32m4_m(mm, vacc, 1u, vl);
        i += (int)vl;
    }

    vuint32m1_t v0 = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, v0, vlmax);
    uint32_t sum = 0;
    __riscv_vse32_v_u32m1(&sum, vsum, 1);
    return (int)sum;
}
