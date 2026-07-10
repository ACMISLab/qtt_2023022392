/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0096
 * Dataset record id: seed_112_codenet_snippet_3e8af5ec76d84da8
 * sample_id: seed_112_codenet_snippet_3e8af5ec76d84da8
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
void seed_fn_112_codenet_snip(const _Float16 *restrict in, int n, float *restrict p, float *restrict v) {
    int N = n + 1;
    int total = N * N * N;
    int idx;
    int z;
    int y;
    int x;
    int c1 = (int)((float)in[0]);
    int c2 = (int)((float)in[1]);
    int c3 = (int)((float)in[2]);

    if (c1 < 0) c1 = 0;
    if (c2 < 0) c2 = 0;
    if (c3 < 0) c3 = 0;
    if (c1 > n) c1 = n;
    if (c2 > n) c2 = n;
    if (c3 > n) c3 = n;
    while (c1 + c2 + c3 > n) {
        if (c3 > 0) {
            --c3;
        } else if (c2 > 0) {
            --c2;
        } else {
            --c1;
        }
    }

    for (idx = 0; idx < total; ++idx) {
        p[idx] = 0.0f;
        v[idx] = 0.0f;
    }

    p[(c1 * N + c2) * N + c3] = 1.0f;

    for (z = n; z >= 0; --z) {
        for (y = n; y >= 0; --y) {
            for (x = n; x >= 0; --x) {
                int s = x + y + z;
                int cur = (x * N + y) * N + z;
                if (s == 0 || s > n) {
                    continue;
                }
                {
                    float p_zero = (float)(n - s) / (float)n;
                    float event_number = 1.0f / (1.0f - p_zero);
                    v[cur] += event_number * p[cur];
                }

                if (x > 0) {
                    int to = ((x - 1) * N + y) * N + z;
                    float p_this = (float)x / (float)s;
                    p[to] += p[cur] * p_this;
                    v[to] += v[cur] * p_this;
                }
                if (y > 0) {
                    int to = ((x + 1) * N + (y - 1)) * N + z;
                    float p_this = (float)y / (float)s;
                    p[to] += p[cur] * p_this;
                    v[to] += v[cur] * p_this;
                }
                if (z > 0) {
                    int to = (x * N + (y + 1)) * N + (z - 1);
                    float p_this = (float)z / (float)s;
                    p[to] += p[cur] * p_this;
                    v[to] += v[cur] * p_this;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_112_codenet_snip(const _Float16 *restrict in, int n, float *restrict p, float *restrict v) {
    int N = n + 1;
    int total = N * N * N;
    int z;
    int y;
    int x;
    int c1 = (int)((float)in[0]);
    int c2 = (int)((float)in[1]);
    int c3 = (int)((float)in[2]);

    if (c1 < 0) c1 = 0;
    if (c2 < 0) c2 = 0;
    if (c3 < 0) c3 = 0;
    if (c1 > n) c1 = n;
    if (c2 > n) c2 = n;
    if (c3 > n) c3 = n;
    while (c1 + c2 + c3 > n) {
        if (c3 > 0) {
            --c3;
        } else if (c2 > 0) {
            --c2;
        } else {
            --c1;
        }
    }

    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - idx));
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(p + idx, vz, vl);
        __riscv_vse32_v_f32m8(v + idx, vz, vl);
        idx += (int)vl;
    }

    p[(c1 * N + c2) * N + c3] = 1.0f;

    const int NN = N * N;
    for (z = n; z >= 0; --z) {
        for (y = n; y >= 0; --y) {
            const int yz = y * N + z;
            for (x = n; x >= 0; --x) {
                int s = x + y + z;
                int cur = x * NN + yz;
                if (s == 0 || s > n) {
                    continue;
                }
                {
                    float p_zero = (float)(n - s) / (float)n;
                    float event_number = 1.0f / (1.0f - p_zero);
                    v[cur] += event_number * p[cur];
                }

                if (x > 0) {
                    int to = (x - 1) * NN + yz;
                    float p_this = (float)x / (float)s;
                    p[to] += p[cur] * p_this;
                    v[to] += v[cur] * p_this;
                }
                if (y > 0) {
                    int to = (x + 1) * NN + (y - 1) * N + z;
                    float p_this = (float)y / (float)s;
                    p[to] += p[cur] * p_this;
                    v[to] += v[cur] * p_this;
                }
                if (z > 0) {
                    int to = x * NN + (y + 1) * N + (z - 1);
                    float p_this = (float)z / (float)s;
                    p[to] += p[cur] * p_this;
                    v[to] += v[cur] * p_this;
                }
            }
        }
    }
}
