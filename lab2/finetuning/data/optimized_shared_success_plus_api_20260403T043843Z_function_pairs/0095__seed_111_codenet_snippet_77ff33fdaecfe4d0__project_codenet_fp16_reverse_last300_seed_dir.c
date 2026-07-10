/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0095
 * Dataset record id: seed_111_codenet_snippet_77ff33fdaecfe4d0
 * sample_id: seed_111_codenet_snippet_77ff33fdaecfe4d0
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
void seed_fn_111_codenet_snip(const _Float16 *restrict in, int m, int n, float *restrict st, float *restrict dp, float *restrict out) {
    int i;
    int j;
    int k;
    for (i = 0; i < 4; ++i) {
        st[i] = 0.0f;
    }
    for (i = 0; i < m; ++i) {
        float xv = (float)in[i];
        int x = (int)xv;
        if (x >= 1 && x <= 3) {
            st[x] += 1.0f;
        }
    }
    for (i = 0; i <= n; ++i) {
        for (j = 0; j <= n; ++j) {
            for (k = 0; k <= n; ++k) {
                int idx = (i * (n + 1) + j) * (n + 1) + k;
                dp[idx] = -1.0f;
            }
        }
    }
    out[0] = st[1] + st[2] + st[3];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_111_codenet_snip(const _Float16 *restrict in, int m, int n, float *restrict st, float *restrict dp, float *restrict out) {
    st[0] = 0.0f;
    st[1] = 0.0f;
    st[2] = 0.0f;
    st[3] = 0.0f;

    for (int i = 0; i < m; ++i) {
        float xv = (float)in[i];
        int x = (int)xv;
        if ((unsigned)(x - 1) < 3u) {
            st[x] += 1.0f;
        }
    }

    const int N = n + 1;
    const size_t total = (size_t)N * (size_t)N * (size_t)N;
    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8(total - idx);
        vfloat32m8_t v = __riscv_vfmv_v_f_f32m8(-1.0f, vl);
        __riscv_vse32_v_f32m8(dp + idx, v, vl);
        idx += vl;
    }

    out[0] = st[1] + st[2] + st[3];
}
