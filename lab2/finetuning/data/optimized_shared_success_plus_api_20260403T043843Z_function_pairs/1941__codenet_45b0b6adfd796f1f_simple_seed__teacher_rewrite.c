/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1941
 * Dataset record id: teacher::codenet_45b0b6adfd796f1f_simple_seed::grounded_direct_v1
 * sample_id: codenet_45b0b6adfd796f1f_simple_seed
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
int accumulate_scaled_digits(const char *s, int n, const char t[4], const int x[4]) {
    int ans = 0;
    for (int cur = 0; cur < n; ) {
        int a = s[cur] - '0';
        cur++;
        if (cur >= n) {
            ans += a;
            break;
        }
        for (int i = 0; i < 4; ++i) {
            if (t[i] == s[cur]) {
                a *= x[i];
            }
        }
        ans += a;
        cur++;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_scaled_digits(const char *s, int n, const char t[4], const int x[4])
{
    if (n <= 0) {
        return 0;
    }

    int ans = 0;
    const int pair_count = n >> 1;
    if (pair_count > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)pair_count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int processed = 0;
        while (processed < pair_count) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - processed));
            const unsigned char *p = (const unsigned char *)s + (size_t)processed * 2;

            (void)__riscv_vsetvl_e8mf4(vl);
            (void)__riscv_vsetvl_e32m1(vl);
            vint32m1_t va;
            vint32m1_t vtag;
#if defined(__CHAR_UNSIGNED__)
            const vuint8mf4_t vdig8 = __riscv_vlse8_v_u8mf4(p, (ptrdiff_t)2, vl);
            const vuint8mf4_t vtag8 = __riscv_vlse8_v_u8mf4(p + 1, (ptrdiff_t)2, vl);
            const vuint32m1_t vdig32 = __riscv_vzext_vf4_u32m1(vdig8, vl);
            const vuint32m1_t vtag32 = __riscv_vzext_vf4_u32m1(vtag8, vl);
            va = __riscv_vreinterpret_v_u32m1_i32m1(vdig32);
            vtag = __riscv_vreinterpret_v_u32m1_i32m1(vtag32);
#else
            const vint8mf4_t vdig8 = __riscv_vlse8_v_i8mf4((const int8_t *)p, (ptrdiff_t)2, vl);
            const vint8mf4_t vtag8 = __riscv_vlse8_v_i8mf4((const int8_t *)(p + 1), (ptrdiff_t)2, vl);
            va = __riscv_vsext_vf4_i32m1(vdig8, vl);
            vtag = __riscv_vsext_vf4_i32m1(vtag8, vl);
#endif
            va = __riscv_vsub_vx_i32m1(va, (int)'0', vl);

            for (int i = 0; i < 4; ++i) {
                const vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vtag, (int)t[i], vl);
                va = __riscv_vmul_vx_i32m1_m(m, va, x[i], vl);
            }

            vacc = __riscv_vadd_vv_i32m1(vacc, va, vl);
            processed += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1((size_t)pair_count);
        const vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, vred, 1);
        ans = (int)sum;
    }

    if (n & 1) {
        ans += (int)s[n - 1] - '0';
    }

    return ans;
}
