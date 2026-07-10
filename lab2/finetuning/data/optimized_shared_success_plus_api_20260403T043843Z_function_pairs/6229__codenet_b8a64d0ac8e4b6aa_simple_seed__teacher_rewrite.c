/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6229
 * Dataset record id: teacher::codenet_b8a64d0ac8e4b6aa_simple_seed::whitelist_strict_v1
 * sample_id: codenet_b8a64d0ac8e4b6aa_simple_seed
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
int clear_composites_for_base(char *prime, int n, int base) {
    int changed = 0;
    if (n <= 0) {
        return 0;
    }
    prime[0] = '0';
    if (n > 1) {
        prime[1] = '0';
    }
    if (base < 2 || base >= n || prime[base] != '1') {
        return 0;
    }
    for (int j = base + base; j < n; j += base) {
        char prev = prime[j];
        prime[j] = '0';
        changed += (prev != '0');
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_composites_for_base(char *prime, int n, int base)
{
    if (n <= 0) {
        return 0;
    }

    prime[0] = '0';
    if (n > 1) {
        prime[1] = '0';
    }

    if (base < 2 || base >= n || prime[base] != '1') {
        return 0;
    }

    long long j = (long long)base + (long long)base;
    ptrdiff_t stride = (ptrdiff_t)base;

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    while (j < (long long)n) {
        long long remaining_ll = ((long long)(n - 1) - j);
        if (remaining_ll < 0) {
            break;
        }
        size_t remaining = (size_t)(remaining_ll / (long long)base + 1);
        size_t vl = __riscv_vsetvl_e8m1(remaining);

        unsigned char *p = (unsigned char *)prime;
        vuint8m1_t vprev = __riscv_vlse8_v_u8m1(&p[j], stride, vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(vprev, (unsigned char)'0', vl);

        vuint8m1_t inc8 = __riscv_vmerge_vxm_u8m1(__riscv_vmv_v_x_u8m1(0, vl), 1, m, vl);
        vuint32m4_t inc32 = __riscv_vzext_vf4_u32m4(inc8, vl);
        vacc = __riscv_vadd_vv_u32m4(vacc, inc32, vl);

        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((unsigned char)'0', vl);
        __riscv_vsse8_v_u8m1(&p[j], stride, vzero, vl);

        j += (long long)vl * (long long)base;
    }

    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero32, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
