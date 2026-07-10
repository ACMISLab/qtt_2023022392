/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7063
 * Dataset record id: teacher::codenet_bf177e4fcecffd04_simple_seed::grounded_direct_v1
 * sample_id: codenet_bf177e4fcecffd04_simple_seed
 * split: val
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
int count_split_like_variants(const char *s, int n) {
    int count = 1;
    for (int i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        count += (c != 0);
        count += (i > 0 && c != (unsigned char)s[i - 1]);
        count += (i + 1 < n && c != (unsigned char)s[i + 1]);
        count += (i > 0 && c == (unsigned char)s[i - 1]);
        count += (i + 1 < n && c == (unsigned char)s[i + 1]);
        count += ((c & 1u) == 0u);
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_split_like_variants(const char *s, int n)
{
    if (n <= 0) {
        return 1;
    }

    const unsigned char *p = (const unsigned char *)s;

    int count = 2 * n - 1;
    int remaining = n;

    size_t vlmax = __riscv_vsetvl_e8m2((size_t)-1);
    vuint16m4_t vacc = __riscv_vmv_v_x_u16m4(0, vlmax);

    while (remaining >= (int)vlmax) {
        vuint8m2_t v = __riscv_vle8_v_u8m2(p, vlmax);

        vbool4_t m_nonzero = __riscv_vmsne_vx_u8m2_b4(v, 0, vlmax);
        vuint8m2_t lsb = __riscv_vand_vx_u8m2(v, 1, vlmax);
        vbool4_t m_even = __riscv_vmseq_vx_u8m2_b4(lsb, 0, vlmax);

        vuint8m2_t vcnt = __riscv_vmv_v_x_u8m2(0, vlmax);
        vcnt = __riscv_vadd_vx_u8m2_m(m_nonzero, vcnt, 1, vlmax);
        vcnt = __riscv_vadd_vx_u8m2_m(m_even, vcnt, 1, vlmax);

        vacc = __riscv_vwaddu_wv_u16m4(vacc, vcnt, vlmax);

        p += vlmax;
        remaining -= (int)vlmax;
    }

    unsigned int vec_sum = 0;
    if (n >= (int)vlmax) {
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vl1);
        vuint32m1_t vred = __riscv_vwredsumu_vs_u16m4_u32m1(vacc, vzero32, vlmax);
        unsigned int tmp[1];
        __riscv_vse32_v_u32m1(tmp, vred, vl1);
        vec_sum = tmp[0];
    }

    int add = (int)vec_sum;
    for (int i = 0; i < remaining; ++i) {
        unsigned int c = (unsigned int)p[i];
        add += (c != 0u);
        add += ((c & 1u) == 0u);
    }

    return count + add;
}
