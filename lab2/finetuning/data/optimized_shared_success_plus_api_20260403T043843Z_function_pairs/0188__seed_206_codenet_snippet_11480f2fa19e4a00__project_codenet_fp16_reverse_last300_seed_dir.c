/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0188
 * Dataset record id: seed_206_codenet_snippet_11480f2fa19e4a00
 * sample_id: seed_206_codenet_snippet_11480f2fa19e4a00
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
void seed_fn_206_codenet_snip(unsigned char *restrict b, const _Float16 *restrict a, int n) {
    if (n < 1) {
        return;
    }
    b[0] = 0;
    for (int i = n; i > 0; i--) {
        int sum = (int)((float)a[i]);
        for (int j = i + i; j <= n; j += i) {
            sum += (int)b[j];
        }
        b[i] = (unsigned char)(sum & 1);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_206_codenet_snip(unsigned char *restrict b, const _Float16 *restrict a, int n) {
    if (n < 1) {
        return;
    }

    b[0] = 0;
    for (int i = n; i > 0; i--) {
        int parity = ((int)((float)a[i])) & 1;

        int cnt = (n / i) - 1;
        if (cnt > 0) {
            const unsigned char *p = b + (size_t)i * 2u;
            ptrdiff_t stride = (ptrdiff_t)i;

            size_t vlmax = __riscv_vsetvlmax_e8m1();
            vuint8m1_t vacc = __riscv_vmv_v_x_u8m1(0, vlmax);

            for (int rem = cnt; rem > 0;) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
                vuint8m1_t v = __riscv_vlse8_v_u8m1(p, stride, vl);
                vacc = __riscv_vxor_vv_u8m1_tu(vacc, vacc, v, vl);
                p += vl * (size_t)i;
                rem -= (int)vl;
            }

            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vlmax);
            vuint8m1_t vred = __riscv_vredxor_vs_u8m1_u8m1(vacc, vzero, vlmax);
            unsigned char x = __riscv_vmv_x_s_u8m1_u8(vred);
            parity ^= (int)(x & 1u);
        }

        b[i] = (unsigned char)(parity & 1);
    }
}
