/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0084
 * Dataset record id: seed_095_codenet_snippet_41a335323573f103
 * sample_id: seed_095_codenet_snippet_41a335323573f103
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
unsigned long long seed_fn_095_codenet_snip(const _Float16 *restrict cxs, int N, unsigned long long X) {
    unsigned long long ans = ~0ULL;

    for (int k = 1; k <= N; k++) {
        unsigned long long cAns = X * (unsigned long long)k;
        int rounds = (N + k - 1) / k;

        for (int i = 0; i < rounds; i++) {
            int b = N - k * i - 1;
            if (b < 0) {
                break;
            }

            float vb = (float)cxs[b];
            float vm = 0.0f;
            if (b - k >= 0) {
                vm = (float)cxs[b - k];
            }

            float clenf = (b - k >= 0) ? (vb - vm) : vb;
            if (clenf < 0.0f) {
                clenf = 0.0f;
            }
            unsigned long long clen = (unsigned long long)clenf;

            if (i == 0) {
                cAns += clen * 5ULL;
            } else {
                cAns += clen * (unsigned long long)(2 * (i + 1) + 1);
            }
        }

        if (cAns < ans) {
            ans = cAns;
        }
    }

    return ans + X * (unsigned long long)N;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long seed_fn_095_codenet_snip(const _Float16 *restrict cxs, int N, unsigned long long X) {
    unsigned long long ans = ~0ULL;

    size_t vl64 = __riscv_vsetvlmax_e64m1();

    for (int k = 1; k <= N; k++) {
        unsigned long long cAns = X * (unsigned long long)k;
        int rounds = (N + k - 1) / k;

        for (int i = 0; i < rounds; i++) {
            int b = N - k * i - 1;
            if (b < 0) {
                break;
            }

            float vb = (float)cxs[b];
            float vm = 0.0f;
            if (b - k >= 0) {
                vm = (float)cxs[b - k];
            }

            float clenf = (b - k >= 0) ? (vb - vm) : vb;
            if (clenf < 0.0f) {
                clenf = 0.0f;
            }
            unsigned long long clen = (unsigned long long)clenf;

            unsigned long long weight = (i == 0) ? 5ULL : (unsigned long long)(2 * (i + 1) + 1);
            vuint64m1_t vadd = __riscv_vmv_v_x_u64m1(clen, vl64);
            vadd = __riscv_vmul_vx_u64m1(vadd, weight, vl64);
            cAns += __riscv_vmv_x_s_u64m1_u64(vadd);
        }

        if (cAns < ans) {
            ans = cAns;
        }
    }

    return ans + X * (unsigned long long)N;
}
