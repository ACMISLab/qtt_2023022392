/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2946
 * Dataset record id: teacher::codenet_6cc604ef0eadb7be_simple_seed::grounded_direct_v1
 * sample_id: codenet_6cc604ef0eadb7be_simple_seed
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
long long return_words(const char *s, int n){
    long long sm = 0;
    for (int i = 0; i < n; ++i) {
        int d = (int)(unsigned char)s[i] - '0';
        if (d >= 0 && d <= 9) {
            sm += d;
        }
    }
    return sm;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long return_words(const char *s, int n)
{
    if (n <= 0) return 0;

    const uint8_t *p = (const uint8_t *)s;
    size_t vlmax = __riscv_vsetvlmax_e8m1();
    vuint64m8_t vacc = __riscv_vmv_v_x_u64m8(0, vlmax);

    size_t i = 0;
    size_t remaining = (size_t)n;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e8m1(remaining);

        vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
        vuint8m1_t d = __riscv_vsub_vx_u8m1(v, 48, vl);

        vbool8_t m_invalid = __riscv_vmsgtu_vx_u8m1_b8(d, 9, vl);
        d = __riscv_vmerge_vxm_u8m1(d, 0, m_invalid, vl);

        vuint16m2_t d16 = __riscv_vwcvtu_x_x_v_u16m2(d, vl);
        vuint32m4_t d32 = __riscv_vwcvtu_x_x_v_u32m4(d16, vl);
        vuint64m8_t d64 = __riscv_vwcvtu_x_x_v_u64m8(d32, vl);

        vacc = __riscv_vadd_vv_u64m8_tu(vacc, vacc, d64, vl);

        i += vl;
        remaining -= vl;
    }

    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vsum = __riscv_vredsum_vs_u64m8_u64m1(vacc, vzero, vlmax);
    uint64_t sum = __riscv_vmv_x_s_u64m1_u64(vsum);
    return (long long)sum;
}
