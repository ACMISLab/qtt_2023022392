/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4514
 * Dataset record id: teacher::codenet_ae73bafc14d9fb5e_simple_seed::grounded_direct_v1
 * sample_id: codenet_ae73bafc14d9fb5e_simple_seed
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
int solve(const char *s, const unsigned char *st) {
    int count = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (st[c]) {
            count += 1;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const char *s, const unsigned char *st)
{
    int n = 0;
    while (s[n] != '\0') {
        ++n;
    }

    if (n <= 0) {
        return 0;
    }

    const uint8_t *p = (const uint8_t *)s;
    const uint8_t *tab = (const uint8_t *)st;

    size_t remaining = (size_t)n;
    size_t idx = 0;

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e8m1(remaining);

        vuint8m1_t vc = __riscv_vle8_v_u8m1(p + idx, vl);
        vuint8m1_t vf = __riscv_vluxei8_v_u8m1(tab, vc, vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(vf, (uint8_t)0, vl);

        vacc = __riscv_vadd_vx_u32m4_m(m, vacc, 1u, vl);

        idx += vl;
        remaining -= vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
